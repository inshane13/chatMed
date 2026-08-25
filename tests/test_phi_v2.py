"""PHI redaction v2: Presidio NER backend with regex fallback."""

from types import SimpleNamespace

import pytest

from rag import redaction
from rag_engine import (
    Ingestor,
    _merge_spans,
    get_phi_analyzer,
    redact_phi,
    redact_with_presidio,
)


def _entity(start, end, label):
    return SimpleNamespace(start=start, end=end, entity_type=label)


class _FakeAnalyzer:
    def __init__(self, results):
        self.results = results
        self.calls = 0

    def analyze(self, text, language="en"):
        self.calls += 1
        assert language == "en"
        return list(self.results)


@pytest.fixture(autouse=True)
def reset_presidio_state(monkeypatch):
    """Never let a test trigger a real presidio import or leak state."""
    monkeypatch.setattr(redaction, "_PRESIDIO_ANALYZER", None)
    monkeypatch.setattr(redaction, "_PRESIDIO_CHECKED", False)
    yield
    redaction._PRESIDIO_ANALYZER = None
    redaction._PRESIDIO_CHECKED = False


# -- span merging --------------------------------------------------------------

def test_merge_spans_disjoint():
    spans = [(0, 5, "A"), (10, 15, "B")]
    assert _merge_spans(spans) == spans


def test_merge_spans_overlapping_keeps_first_label():
    merged = _merge_spans([(0, 6, "PERSON"), (4, 12, "PHONE_NUMBER")])
    assert merged == [(0, 12, "PERSON")]


def test_merge_spans_adjacent_touching():
    merged = _merge_spans([(0, 5, "A"), (5, 9, "B")])
    assert len(merged) == 1
    assert merged[0][:2] == (0, 9)


def test_merge_spans_unsorted_input():
    merged = _merge_spans([(8, 10, "B"), (0, 4, "A"), (3, 9, "C")])
    assert merged == [(0, 10, "A")]


# -- redaction -----------------------------------------------------------------

def test_presidio_redaction_replaces_entities():
    text = "Patient John Smith called 555-123-4567 today."
    analyzer = _FakeAnalyzer([_entity(8, 18, "PERSON"), _entity(26, 38, "PHONE_NUMBER")])
    out = redact_with_presidio(text, analyzer)
    assert out == "Patient [REDACTED-PERSON] called [REDACTED-PHONE_NUMBER] today."
    assert analyzer.calls == 1


def test_regex_fallback_still_works():
    assert "[REDACTED-SSN]" in redact_phi("SSN 123-45-6789")


def test_ingestor_redact_uses_presidio_when_available(config):
    ingestor = Ingestor.__new__(Ingestor)  # skip heavy __init__
    ingestor.config = config
    fake = _FakeAnalyzer([_entity(0, 8, "PERSON")])
    redaction._PRESIDIO_ANALYZER = fake
    redaction._PRESIDIO_CHECKED = True

    out = ingestor._redact_text("Jane Doe is stable")
    assert out == "[REDACTED-PERSON] is stable"


def test_ingestor_redact_falls_back_to_regex_without_analyzer(config, monkeypatch):
    monkeypatch.setattr(redaction, "_PRESIDIO_ANALYZER", None)
    monkeypatch.setattr(redaction, "_PRESIDIO_CHECKED", True)
    ingestor = Ingestor.__new__(Ingestor)
    ingestor.config = config

    out = ingestor._redact_text("MRN: A1234567 confirmed")
    assert "[REDACTED-MRN]" in out


def test_ingestor_redact_survives_analyzer_crash(config):
    class Boom:
        def analyze(self, **kwargs):
            raise RuntimeError("model exploded")

    redaction._PRESIDIO_ANALYZER = Boom()
    redaction._PRESIDIO_CHECKED = True
    ingestor = Ingestor.__new__(Ingestor)
    ingestor.config = config

    out = ingestor._redact_text("DOB: 01/02/1980 noted")
    assert "[REDACTED-DOB]" in out


def test_get_phi_analyzer_none_when_import_fails(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("presidio"):
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert get_phi_analyzer() is None
    # Second call short-circuits without re-attempting the import.
    assert get_phi_analyzer() is None
