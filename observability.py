"""
Cross-cutting observability for the ChatPDF RAG service.

Centralizes four optional concerns so they degrade gracefully when their
libraries are not yet installed, keeping existing behaviour intact:

- Structured JSON logging via structlog (falls back to stdlib logging).
- OpenTelemetry spans (no-op when opentelemetry is unavailable).
- Prometheus /metrics HTTP endpoint (no-op when prometheus_client is missing).
- pybreaker circuit breaker (always-allowed when pybreaker is missing).
"""

import logging
import os
import sys
import threading
import types
from contextlib import contextmanager, nullcontext

# ---------------------------------------------------------------------------
# Structured logging (structlog)
# ---------------------------------------------------------------------------
try:
    import structlog

    _HAS_STRUCTLOG = True
except Exception:  # pragma: no cover - dependency optional
    structlog = None
    _HAS_STRUCTLOG = False

def _resolve_log_level() -> int:
    """Accept numeric levels ("20") or standard names ("INFO"); default INFO."""
    raw = os.getenv("LOG_LEVEL")
    if not raw:
        return logging.INFO
    try:
        return int(raw)
    except ValueError:
        pass
    level = getattr(logging, raw.strip().upper(), None)
    if isinstance(level, int):
        return level
    logging.getLogger(__name__).warning(
        f"Invalid LOG_LEVEL {raw!r}; falling back to INFO"
    )
    return logging.INFO


_LOG_LEVEL = _resolve_log_level()


def setup_logging(level: int = _LOG_LEVEL) -> None:
    """Configure the app logger. Stdlib `logging` when structlog is absent."""
    if _HAS_STRUCTLOG:
        structlog.configure(
            processors=[
                # Merge per-request context vars (request_id/session_id/...)
                # into every event dict; must run first.
                structlog.contextvars.merge_contextvars,
                structlog.processors.add_log_level,
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                structlog.processors.JSONRenderer(),
            ],
            wrapper_class=structlog.make_filtering_bound_logger(level),
            logger_factory=structlog.PrintLoggerFactory(),
            cache_logger_on_first_use=True,
        )
    else:
        logging.basicConfig(
            level=level,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )


def bind_log_context(**bindings) -> None:
    """Bind per-request key/values carried into every structured log line."""
    if _HAS_STRUCTLOG:
        try:
            structlog.contextvars.bind_contextvars(**bindings)
        except Exception:  # pragma: no cover - logging must never break chat
            pass


def get_logger(name: str):
    if _HAS_STRUCTLOG:
        return structlog.get_logger(name)
    return logging.getLogger(name)


def install_quiet_unraisable_hook() -> None:
    """Route GC-finalizer noise from abandoned HTTP streams to debug logs.

    Long LLM streams cancelled mid-flight (Stop button, generation timeout)
    can orphan httpcore cleanup coroutines; the interpreter then reports them
    via ``sys.unraisablehook`` at collection time as "Exception ignored in:
    <coroutine ...>" / "async generator ignored GeneratorExit" plus anyio
    cancel-scope RuntimeErrors. They carry no user-visible impact - the
    connection is already gone - so demote exactly that family (RuntimeError
    raised while finalizing an async generator/coroutine) to logger.debug and
    hand every other unraisable to the previous hook untouched. Idempotent.
    """
    global _PREVIOUS_UNRAISABLE_HOOK
    if getattr(sys, "unraisablehook", None) is _quiet_unraisable_hook:
        return

    _PREVIOUS_UNRAISABLE_HOOK = sys.unraisablehook
    sys.unraisablehook = _quiet_unraisable_hook


_PREVIOUS_UNRAISABLE_HOOK = None
_QUIET_LOGGER = get_logger("observability")


def _quiet_unraisable_hook(unraisable) -> None:
    exc = unraisable.exc_value
    if (
        isinstance(exc, RuntimeError)
        and isinstance(
            unraisable.object, (types.AsyncGeneratorType, types.CoroutineType)
        )
    ):
        _QUIET_LOGGER.debug(
            f"Suppressed GC-finalizer noise from {type(unraisable.object).__name__}: {exc}"
        )
        return
    previous = _PREVIOUS_UNRAISABLE_HOOK
    if previous is not None:
        previous(unraisable)


# ---------------------------------------------------------------------------
# Circuit breaker (pybreaker)
# ---------------------------------------------------------------------------
try:
    import pybreaker
    from pybreaker import CircuitBreakerError as CircuitOpenError

    _HAS_PYBREAKER = True
except Exception:  # pragma: no cover - dependency optional
    pybreaker = None
    _HAS_PYBREAKER = False

    class CircuitOpenError(Exception):
        """Raised when a circuit breaker is open and rejects a call."""


class _AlwaysClosedBreaker:
    """Placeholder that never trips so the app behaves exactly as before."""

    def calling(self):
        return nullcontext()

    @property
    def state(self):
        return "closed"


_CIRCUIT_BREAKERS: dict = {}
_CIRCUIT_BREAKERS_LOCK = threading.Lock()


def get_circuit_breaker(name: str = "default"):
    """Return a process-wide circuit breaker (cached) for the given component.

    Separate names get independent breakers so one component's failures never
    short-circuit another. Each breaker honours ``<NAME>_FAIL_MAX`` /
    ``<NAME>_RESET_TIMEOUT`` overrides, falling back to the generic
    ``CIRCUIT_*`` variables.
    """
    global _CIRCUIT_BREAKERS
    with _CIRCUIT_BREAKERS_LOCK:
        if name in _CIRCUIT_BREAKERS:
            return _CIRCUIT_BREAKERS[name]
        prefix = name.upper() if name != "default" else "CIRCUIT"
        if _HAS_PYBREAKER:
            breaker = pybreaker.CircuitBreaker(
                fail_max=int(
                    os.getenv(f"{prefix}_FAIL_MAX", os.getenv("CIRCUIT_FAIL_MAX", "5"))
                ),
                reset_timeout=float(
                    os.getenv(f"{prefix}_RESET_TIMEOUT", os.getenv("CIRCUIT_RESET_TIMEOUT", "60"))
                ),
            )
        else:
            breaker = _AlwaysClosedBreaker()
        _CIRCUIT_BREAKERS[name] = breaker
        return breaker


# ---------------------------------------------------------------------------
# OpenTelemetry spans
# ---------------------------------------------------------------------------
try:
    from opentelemetry import trace

    _TRACER = trace.get_tracer("chatpdf")
except Exception:  # pragma: no cover - dependency optional
    _TRACER = None


def span(name: str, **attributes):
    """Context manager creating an explicit span (no-op when OTEL absent)."""
    tracer = _TRACER
    if tracer is None:
        return nullcontext()
    if not attributes:
        return tracer.start_as_current_span(name)

    @contextmanager
    def _cm():
        with tracer.start_as_current_span(name) as record:
            for key, value in attributes.items():
                record.set_attribute(key, value)
            yield

    return _cm()


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
from http.server import BaseHTTPRequestHandler, HTTPServer

try:
    from prometheus_client import Counter, Histogram, generate_latest
    from prometheus_client.exposition import CONTENT_TYPE_LATEST

    _HAS_PROM = True
except Exception:  # pragma: no cover - dependency optional
    Counter = Histogram = generate_latest = None
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"
    _HAS_PROM = False


class _NoopMetric:
    def __init__(self, *a, **k):
        pass

    def labels(self, *a, **k):
        return _NoopMetric()

    def inc(self, *a, **k):
        pass

    def observe(self, *a, **k):
        pass

    def time(self, *a, **k):
        return nullcontext()


if _HAS_PROM:
    queries_total = Counter(
        "rag_queries_total", "Total RAG queries processed"
    )
    retrieval_errors_total = Counter(
        "rag_retrieval_errors_total", "Retrieval failures", ["stage"]
    )
    llm_failures_total = Counter(
        "rag_llm_failures_total", "LLM call failures", ["stage"]
    )
    query_duration_seconds = Histogram(
        "rag_query_duration_seconds",
        "End-to-end query latency in seconds",
    )
    citations_invalid_total = Counter(
        "rag_citations_invalid_total",
        "Cited pages not backed by retrieved evidence",
    )
    abstentions_total = Counter(
        "rag_abstentions_total",
        "Answers withheld because retrieval confidence fell below the abstention gate",
    )
    action_advice_total = Counter(
        "rag_action_advice_total",
        "Answers flagged by the action-advice heuristic outside the dosage-caution flow",
    )
else:
    queries_total = _NoopMetric()
    retrieval_errors_total = _NoopMetric()
    llm_failures_total = _NoopMetric()
    query_duration_seconds = _NoopMetric()
    citations_invalid_total = _NoopMetric()
    abstentions_total = _NoopMetric()
    action_advice_total = _NoopMetric()


class _MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path != "/metrics":
            self.send_error(404)
            return
        data = generate_latest()
        self.send_response(200)
        self.send_header("Content-Type", CONTENT_TYPE_LATEST)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def start_metrics_server(host: str = "0.0.0.0", port: int = None) -> bool:
    """Start a background HTTP server exposing /metrics. Best-effort, non-blocking."""
    if not _HAS_PROM:
        return False
    port = int(port or os.getenv("METRICS_PORT", "9100"))
    try:
        server = HTTPServer((host, port), _MetricsHandler)
        threading.Thread(
            target=server.serve_forever,
            daemon=True,
            name="prometheus-metrics",
        ).start()
        get_logger("observability").info(
            f"Prometheus metrics server started on port {port} at /metrics"
        )
        return True
    except Exception as e:
        get_logger("observability").warning(
            f"Metrics server failed to start (continuing without metrics): {e}"
        )
        return False
