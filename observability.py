"""Small stdlib-only logging and resilience helpers for the chatMed RAG service.

Third-party telemetry (structlog, OpenTelemetry, Arize Phoenix, Prometheus,
pybreaker) was pruned to keep the service lean and dependency-light. What
remains is behaviour that matters locally:

- ``get_logger`` / ``setup_logging`` — plain ``logging`` honoring ``LOG_LEVEL``.
- ``install_quiet_unraisable_hook`` — demotes GC noise from cancelled streams.
- ``get_circuit_breaker`` — a minimal fail-fast guard around LLM calls.
- ``span`` / ``*_total`` metrics — kept as no-ops so call sites stay valid.
"""

import logging
import os
import sys
import threading
import time
import types
from contextlib import contextmanager, nullcontext

# ---------------------------------------------------------------------------
# Logging (stdlib)
# ---------------------------------------------------------------------------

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
    """Configure the app logger if it has no handlers yet (idempotent)."""
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_logger(name: str):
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
# Spans (explicit OTEL spans pruned; kept as no-ops)
# ---------------------------------------------------------------------------

def span(name: str, **attributes):
    """Context manager placeholder for an explicit tracing span (no-op)."""
    return nullcontext()


# ---------------------------------------------------------------------------
# Metrics (Prometheus endpoint pruned; kept as no-ops)
# ---------------------------------------------------------------------------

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


queries_total = _NoopMetric()
retrieval_errors_total = _NoopMetric()
llm_failures_total = _NoopMetric()
query_duration_seconds = _NoopMetric()
citations_invalid_total = _NoopMetric()
abstentions_total = _NoopMetric()
action_advice_total = _NoopMetric()


# ---------------------------------------------------------------------------
# Circuit breaker (pybreaker pruned; minimal stdlib replacement)
# ---------------------------------------------------------------------------

class CircuitOpenError(Exception):
    """Raised when a circuit breaker is open and rejects a call."""


class _CircuitBreaker:
    """Minimal closed→open→half-open breaker with a single half-open trial.

    Matches the pybreaker surface ``rag/generator`` relied on: ``calling()``
    enters a guarded call and raises ``CircuitOpenError`` while the circuit is
    open, records success on a clean exit and failure on an exception exit.
    Thread-safe via a single lock; timing uses ``time.monotonic``.
    """

    def __init__(self, fail_max: int = 5, reset_timeout: float = 60.0):
        self.fail_max = max(1, int(fail_max))
        self.reset_timeout = max(0.0, float(reset_timeout))
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at = None  # monotonic timestamp while the circuit is open
        self._trial = False  # True while the single half-open trial runs

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if time.monotonic() - self._opened_at >= self.reset_timeout:
                return "half_open"
            return "open"

    @contextmanager
    def calling(self):
        with self._lock:
            if self._opened_at is None:
                if self._trial:
                    raise CircuitOpenError("circuit open")
            elif time.monotonic() - self._opened_at < self.reset_timeout:
                raise CircuitOpenError("circuit open")
            else:
                self._opened_at = None  # grant the half-open trial
                self._trial = True
        try:
            yield
        except BaseException:
            self._record_failure()
            raise
        else:
            self._record_success()

    def _record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._trial = False

    def _record_failure(self) -> None:
        with self._lock:
            if self._trial:
                self._opened_at = time.monotonic()
                self._trial = False
                return
            self._failures += 1
            if self._failures >= self.fail_max:
                self._opened_at = time.monotonic()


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
        breaker = _CircuitBreaker(
            fail_max=int(
                os.getenv(f"{prefix}_FAIL_MAX", os.getenv("CIRCUIT_FAIL_MAX", "5"))
            ),
            reset_timeout=float(
                os.getenv(f"{prefix}_RESET_TIMEOUT", os.getenv("CIRCUIT_RESET_TIMEOUT", "60"))
            ),
        )
        _CIRCUIT_BREAKERS[name] = breaker
        return breaker
