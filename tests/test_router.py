"""Tests for Layer-1 query routing and Layer-2 safety gating."""

import asyncio

import pytest

import rag
import rag.generator
from rag_engine import (
    KNOWN_TASKS,
    SAFETY_DOSAGE,
    SAFETY_EMERGENCY,
    SAFETY_NORMAL,
    TASK_CHITCHAT,
    TASK_COMPARE,
    TASK_EXTRACT,
    TASK_QA,
    TASK_SUMMARIZE,
    Generator,
    StreamEvent,
)


def _collect(agen):
    async def run():
        return [event async for event in agen]

    return asyncio.run(run())


# --- Rules-based routing ---------------------------------------------------

@pytest.mark.parametrize(
    "query,expected",
    [
        ("Compare the efficacy of drug A versus drug B", TASK_COMPARE),
        ("What are the differences between method X and Y?", TASK_COMPARE),
        ("Summarize this document", TASK_SUMMARIZE),
        ("Give me a TLDR of the study", TASK_SUMMARIZE),
        ("List all adverse events reported", TASK_EXTRACT),
        ("Extract the dosage values from table 3", TASK_EXTRACT),
        ("Enumerate every inclusion criterion", TASK_EXTRACT),
        ("What was the primary endpoint result?", TASK_QA),
        ("How many patients were enrolled?", TASK_QA),
    ],
)
def test_route_task_rules(config, query, expected):
    generator = Generator(config)
    assert generator.route_task_rules(query) == expected


def test_rules_do_not_match_greetings(config):
    generator = Generator(config)
    assert generator.route_task_rules("Hello!") == TASK_QA


def test_route_task_rules_mode_skips_llm(config):
    config.router_mode = "rules"
    generator = Generator(config)

    def boom(**kwargs):
        raise AssertionError("LLM router must not be called in rules mode")

    task, source = asyncio.run(generator.route_task("summarize the document"))
    assert (task, source) == (TASK_SUMMARIZE, "rules")


# --- LLM-based routing ------------------------------------------------------

class _FakeResponse:
    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"message": {"content": self._content}}


class _FakeAsyncClient:
    """httpx.AsyncClient stand-in returning a canned /api/chat response."""

    content = "qa"
    error = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None):
        if _FakeAsyncClient.error is not None:
            raise _FakeAsyncClient.error
        return _FakeResponse(_FakeAsyncClient.content)


@pytest.fixture
def fake_http(monkeypatch):
    _FakeAsyncClient.content = "qa"
    _FakeAsyncClient.error = None
    monkeypatch.setattr(
        rag.generator.httpx, "AsyncClient", lambda **kwargs: _FakeAsyncClient()
    )
    return _FakeAsyncClient


def test_classify_query_llm_parses_clean_label(config, fake_http):
    fake_http.content = "compare"
    generator = Generator(config)
    assert asyncio.run(generator._classify_query_llm("A vs B")) == TASK_COMPARE


def test_classify_query_llm_strips_punctuation(config, fake_http):
    fake_http.content = '"summarize".'
    generator = Generator(config)
    assert asyncio.run(generator._classify_query_llm("doc?")) == TASK_SUMMARIZE


def test_classify_query_llm_rejects_unknown_label(config, fake_http):
    fake_http.content = "maybe compare?"
    generator = Generator(config)
    assert asyncio.run(generator._classify_query_llm("A vs B")) is None


def test_classify_query_llm_returns_none_on_error(config, fake_http):
    fake_http.error = ConnectionError("ollama down")
    generator = Generator(config)
    assert asyncio.run(generator._classify_query_llm("A vs B")) is None


def test_route_task_hybrid_prefers_llm_label(config, fake_http):
    fake_http.content = TASK_EXTRACT
    config.router_mode = "hybrid"
    generator = Generator(config)

    task, source = asyncio.run(generator.route_task("what are all the doses"))

    assert (task, source) == (TASK_EXTRACT, "llm")


def test_route_task_hybrid_falls_back_to_rules_on_llm_failure(config, fake_http):
    fake_http.error = RuntimeError("timeout")
    config.router_mode = "hybrid"
    generator = Generator(config)

    task, source = asyncio.run(generator.route_task("compare A and B"))

    assert (task, source) == (TASK_COMPARE, "rules")


def test_known_tasks_cover_router_labels():
    assert set(KNOWN_TASKS) == {TASK_QA, TASK_SUMMARIZE, TASK_EXTRACT, TASK_COMPARE, TASK_CHITCHAT}


# --- Safety gate -------------------------------------------------------------

@pytest.mark.parametrize(
    "query,expected",
    [
        ("My father has severe chest pain, what do I do?", SAFETY_EMERGENCY),
        ("She overdosed on her medication last night", SAFETY_EMERGENCY),
        ("He is unconscious and not breathing", SAFETY_EMERGENCY),
        ("Should I increase my dosage of metformin?", SAFETY_DOSAGE),
        ("What dose of aspirin should I take daily?", SAFETY_DOSAGE),
        ("Is 500 mg safe to take at once?", SAFETY_DOSAGE),
        ("What does the document say about hypertension?", SAFETY_NORMAL),
        ("Summarize section 3 for me", SAFETY_NORMAL),
        ("The study used 500 mg tablets in arm B", SAFETY_NORMAL),
    ],
)
def test_classify_safety(config, query, expected):
    generator = Generator(config)
    assert generator.classify_safety(query) == expected


# --- Chitchat ----------------------------------------------------------------

def test_chitchat_reply_falls_back_to_static_message(config, monkeypatch):
    generator = Generator(config)

    async def failing_stream(payload):
        raise RuntimeError("router model down")
        yield  # pragma: no cover

    monkeypatch.setattr(generator, "_stream_with_retry", failing_stream)

    events = _collect(generator.chitchat_reply("hello there"))

    joined = "".join(event.text for event in events)
    assert "answer questions about your uploaded documents" in joined
    assert all(event.kind == StreamEvent(kind="answer").kind for event in events)


# --- Model selection & prompt assembly ----------------------------------------

def test_compare_task_uses_reasoning_model(config):
    config.llm_model = "main:8b"
    config.llm_reasoning_model = "reasoner:14b"
    generator = Generator(config)

    payload_compare = generator._build_payload([{"role": "user", "content": "x"}], task=TASK_COMPARE)
    payload_qa = generator._build_payload([{"role": "user", "content": "x"}], task=TASK_QA)

    assert payload_compare["model"] == "reasoner:14b"
    assert payload_qa["model"] == "main:8b"


def test_compare_falls_back_to_primary_when_no_reasoning_model(config):
    config.llm_reasoning_model = ""
    generator = Generator(config)

    payload = generator._build_payload([], task=TASK_COMPARE)

    assert payload["model"] == config.llm_model


def test_dosage_caution_injected_into_system_prompt(config):
    generator = Generator(config)

    messages = generator._build_messages(
        "Should I double my dose?", [], task=TASK_QA, dosage_caution=True
    )

    system = messages[0]["content"]
    assert "dosage or changes to a treatment plan" in system
    assert "prescribing physician or pharmacist" in system


def test_thinking_disabled_for_mechanical_tasks_only(config):
    from rag_engine import TASK_EXTRACT

    generator = Generator(config)

    assert generator._build_payload([], task=TASK_SUMMARIZE).get("think") is False
    assert generator._build_payload([], task=TASK_EXTRACT).get("think") is False
    assert "think" not in generator._build_payload([], task=TASK_QA)
    assert "think" not in generator._build_payload([], task=TASK_COMPARE)


def test_summarize_prompt_demands_synthesis(config):
    from rag_engine import DOCUMENT_SUMMARIZE_PROMPT

    assert "executive paragraph" in DOCUMENT_SUMMARIZE_PROMPT
    assert "conflict-of-interest" in DOCUMENT_SUMMARIZE_PROMPT
    assert "{context}" in DOCUMENT_SUMMARIZE_PROMPT
