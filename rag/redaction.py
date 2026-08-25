"""PHI redaction: deterministic regex pass plus optional Presidio NER.

Both backends are heuristics - neither is certified de-identification.
"""

import re

from observability import get_logger

logger = get_logger("rag.redaction")


_PHI_PATTERNS = [
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "PHONE",
        re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    ),
    (
        "MRN",
        re.compile(
            r"\b(?:MRN|medical record(?:s)? number)\s*[:#\-]?\s*"
            r"[A-Za-z0-9][A-Za-z0-9\-]{3,}",
            re.IGNORECASE,
        ),
    ),
    (
        "DOB",
        re.compile(
            r"\b(?:DOB|D\.O\.B\.?|date of birth)\s*[:\-]?\s*"
            r"(?:[A-Za-z]+ \d{1,2},? \d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
            re.IGNORECASE,
        ),
    ),
]


def redact_phi(text: str) -> str:
    """Redact common PHI patterns (SSN, phone, MRN, DOB) from text.

    Deterministic regex-based heuristic; intended as a configurable first pass
    rather than certified de-identification.
    """
    if not text:
        return text
    for label, pattern in _PHI_PATTERNS:
        text = pattern.sub(f"[REDACTED-{label}]", text)
    return text


# --- PHI redaction v2 (optional Presidio NER backend) -----------------------
#
# When presidio-analyzer is installed (`pip install chatpdf[phi]`) redaction
# upgrades from regex to NER-based detection; otherwise the deterministic
# regex pass above remains the backend. Both are heuristics - neither is
# certified de-identification.


_PRESIDIO_ANALYZER = None
_PRESIDIO_CHECKED = False


def get_phi_analyzer():
    """Lazily build the Presidio AnalyzerEngine once; None when unavailable."""
    global _PRESIDIO_ANALYZER, _PRESIDIO_CHECKED
    if not _PRESIDIO_CHECKED:
        _PRESIDIO_CHECKED = True
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore

            _PRESIDIO_ANALYZER = AnalyzerEngine()
            logger.info("PHI redaction backend: presidio-analyzer")
        except Exception:
            _PRESIDIO_ANALYZER = None
            logger.info(
                "PHI redaction backend: built-in regex "
                "(optional: install 'presidio-analyzer' for NER-based redaction)"
            )
    return _PRESIDIO_ANALYZER


def _merge_spans(spans):
    """Merge overlapping entity spans, keeping the earliest span's label."""
    merged = []
    for start, end, label in sorted(spans):
        if merged and start <= merged[-1][1]:
            prev_start, prev_end, prev_label = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end), prev_label)
        else:
            merged.append((start, end, label))
    return merged


def redact_with_presidio(text: str, analyzer) -> str:
    """NER-based PHI redaction replacing each detected entity span."""
    results = analyzer.analyze(text=text, language="en")
    spans = _merge_spans([(r.start, r.end, r.entity_type) for r in results])
    # Replace right-to-left so earlier offsets stay valid.
    for start, end, label in sorted(spans, reverse=True):
        text = text[:start] + f"[REDACTED-{label}]" + text[end:]
    return text
