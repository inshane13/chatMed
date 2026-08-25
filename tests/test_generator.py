"""Tests for the Generator streaming path: circuit breaker short-circuits,
timeouts, fallback events, retries, and reasoning/answer event emission."""

import asyncio

import pytest

from tests.conftest import make_node, open_breaker, pass_breaker


def _collect(agen):
    async def gather():
        return [event async for event in agen]

    return asyncio.run(gather())


def test_generate_stream_circuit_open(generator):
    generator._breaker = open_breaker()

    events = _collect(generator.generate_stream("question", []))
    assert len(events) == 1
    assert events[0].kind == "error"
    assert "temporarily unavailable" in events[0].text


def test_generate_stream_yields_reasoning_then_answer(generator):
    generator._breaker = pass_breaker()

    async def fake_streamer(payload):
        yield {"message": {"reasoning_content": "think step 1"}, "done": False}
        yield {"message": {"content": "answer part"}, "done": False}
        yield {"message": {"content": ""}, "done": True}

    generator._streamer = fake_streamer

    events = _collect(generator.generate_stream("question", []))
    assert [e.kind for e in events] == ["reasoning", "answer"]
    assert events[0].text == "think step 1"
    assert events[1].text == "answer part"


def test_generate_stream_stops_on_done(generator):
    generator._breaker = pass_breaker()

    async def fake_streamer(payload):
        yield {"message": {"content": "a"}, "done": False}
        yield {"message": {"content": "b"}, "done": True}
        yield {"message": {"content": "should not appear"}, "done": False}

    generator._streamer = fake_streamer

    events = _collect(generator.generate_stream("question", []))
    assert [e.text for e in events] == ["a", "b"]


def test_generate_stream_yields_error_event_on_failure(generator):
    generator._breaker = pass_breaker()

    async def boom(payload):
        raise RuntimeError("stream died")

    generator._streamer = boom

    events = _collect(generator.generate_stream("question", []))
    assert len(events) == 1
    assert events[0].kind == "error"
    assert "error" in events[0].text.lower()


def test_generate_stream_stall_times_out(generator):
    generator._breaker = pass_breaker()
    generator.config = generator.config.model_copy(update={"generation_timeout": 0.1})

    async def stalled(payload):
        yield {"message": {"content": "x"}, "done": False}
        await asyncio.sleep(10)

    generator._streamer = stalled

    events = _collect(generator.generate_stream("question", []))
    assert any(e.kind == "answer" and e.text == "x" for e in events), "first token must be emitted"
    assert any(e.kind == "error" and "took too long" in e.text for e in events), "stalled stream must time out"


def test_generate_stream_retries_acquisition_failure(generator):
    generator._breaker = pass_breaker()
    generator.config = generator.config.model_copy(
        update={"ollama_max_retries": 1, "ollama_retry_backoff": 0.0}
    )
    attempts = {"n": 0}

    async def flaky(payload):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ConnectionError("flaky")
        yield {"message": {"content": "ok"}, "done": True}

    generator._streamer = flaky

    events = _collect(generator.generate_stream("question", []))
    assert [e.text for e in events] == ["ok"]
    assert attempts["n"] == 2


def test_generate_stream_does_not_retry_mid_stream(generator):
    generator._breaker = pass_breaker()
    generator.config = generator.config.model_copy(
        update={"ollama_max_retries": 3, "ollama_retry_backoff": 0.0}
    )
    attempts = {"n": 0}

    async def dies_mid_stream(payload):
        attempts["n"] += 1
        yield {"message": {"content": "partial"}, "done": False}
        raise ConnectionError("mid-stream drop")

    generator._streamer = dies_mid_stream

    events = _collect(generator.generate_stream("question", []))
    assert attempts["n"] == 1, "failures after the first event must not be retried"
    assert events[-1].kind == "error"


def test_build_messages_embeds_context_history_and_citation(generator):
    node = make_node("content text", page=3, chunk=1, doc="doc.pdf")
    messages = generator._build_messages(
        "q", [node], history=[{"role": "user", "content": "hi"}]
    )

    assert [m["role"] for m in messages] == ["system", "user", "user"]
    system = messages[0]["content"]
    assert "content text" in system
    assert "doc.pdf" in system
    assert "p. 3" in system, "context must carry page citations for the prompt"


def test_build_payload_sends_generation_options(generator):
    payload = generator._build_payload([{"role": "user", "content": "q"}])

    assert payload["model"] == generator.config.llm_model
    assert payload["stream"] is True
    options = payload["options"]
    assert options["num_ctx"] == generator.config.num_ctx
    assert options["num_predict"] == generator.config.num_predict
    # Default task is qa -> per-task sampling map applies, not llm_temperature.
    assert options["temperature"] == pytest.approx(0.3)
    assert options["top_p"] == generator.config.top_p


def test_generation_circuit_breaker_registered():
    from observability import get_circuit_breaker

    assert get_circuit_breaker("generation") is not None
