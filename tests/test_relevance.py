"""Tests for the document relevance classifier (LLM-first, keyword fallback)."""

import asyncio

from rag.relevance import (
    RELEVANCE_MEDICAL,
    RELEVANCE_NON_MEDICAL,
    RELEVANCE_UNKNOWN,
    RelevanceClassifier,
)

_MEDICAL_SAMPLE = (
    "The patient presented with symptoms of diabetes and hypertension. The physician "
    "prescribed a course of antibiotics to treat the infection. A follow-up visit was "
    "scheduled to review the dosage and adjust the treatment if needed. The clinical "
    "team discussed surgery options for the tumor but recommended conservative therapy "
    "first. The hospital's pediatric ward monitored the child's glucose levels daily."
)

_NON_MEDICAL_SAMPLE = (
    "The quadratic formula solves second-degree polynomials by completing the square. "
    "The discriminant determines whether a quadratic equation has real or complex roots. "
    "Scientists use logarithms to convert multiplication into addition for faster "
    "calculations. Matrices organize linear transformations in higher-dimensional space."
)


def test_keyword_verdict_medical(config):
    classifier = RelevanceClassifier(config)
    assert classifier.keyword_verdict(_MEDICAL_SAMPLE) == RELEVANCE_MEDICAL


def test_keyword_verdict_non_medical(config):
    classifier = RelevanceClassifier(config)
    assert classifier.keyword_verdict(_NON_MEDICAL_SAMPLE) == RELEVANCE_NON_MEDICAL


def test_keyword_verdict_too_short_unknown(config):
    classifier = RelevanceClassifier(config)
    assert classifier.keyword_verdict("A short fragment.") == RELEVANCE_UNKNOWN


def test_keyword_verdict_ambiguous_unknown(config):
    classifier = RelevanceClassifier(config)
    text = (
        "This handbook covers both engineering practices and occasionally references "
        "hospital safety protocols. The author worked as a physician before moving into "
        "software and now writes about measurement systems and calibration."
    )
    assert classifier.keyword_verdict(text) == RELEVANCE_UNKNOWN


class _FakeResponse:
    def __init__(self, content):
        self._content = content
        self.ok = True

    def raise_for_status(self):
        return None

    def json(self):
        return {"message": {"content": self._content}}


class _FakeClient:
    def __init__(self, content):
        self._content = content

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json):
        return _FakeResponse(self._content)


def test_classify_uses_llm_verdict(monkeypatch, config):
    monkeypatch.setattr("rag.relevance.httpx.AsyncClient", lambda timeout: _FakeClient("medical"))
    classifier = RelevanceClassifier(config)
    assert asyncio.run(classifier.classify("Some sample text.")) == RELEVANCE_MEDICAL


def test_classify_llm_garbage_falls_back_to_keyword(monkeypatch, config):
    monkeypatch.setattr(
        "rag.relevance.httpx.AsyncClient", lambda timeout: _FakeClient("hmm not sure")
    )
    classifier = RelevanceClassifier(config)
    assert asyncio.run(classifier.classify(_NON_MEDICAL_SAMPLE)) == RELEVANCE_NON_MEDICAL


def test_classify_disabled_returns_unknown(monkeypatch, config):
    config.relevance_check = False
    classifier = RelevanceClassifier(config)
    assert asyncio.run(classifier.classify(_MEDICAL_SAMPLE)) == RELEVANCE_UNKNOWN
