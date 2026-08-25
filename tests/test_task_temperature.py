"""Per-task sampling discipline: grounded tasks run colder than chitchat."""

import pytest

from rag_engine import (
    TASK_CHITCHAT,
    TASK_COMPARE,
    TASK_EXTRACT,
    TASK_QA,
    TASK_SUMMARIZE,
    Generator,
)
from tests.conftest import make_node


def _payload_for(generator, task):
    messages = generator._build_messages("q", [make_node("ctx")], task=task)
    return generator._build_payload(messages, task=task)


@pytest.mark.parametrize(
    "task,temp",
    [
        (TASK_QA, 0.3),
        (TASK_EXTRACT, 0.2),
        (TASK_SUMMARIZE, 0.4),
        (TASK_COMPARE, 0.2),
        (TASK_CHITCHAT, 0.7),
    ],
)
def test_grounded_tasks_run_cold(config, task, temp):
    gen = Generator(config)
    assert _payload_for(gen, task)["options"]["temperature"] == pytest.approx(temp)


def test_unknown_task_falls_back_to_configured_temperature(config):
    config = config.model_copy(update={"llm_temperature": 0.55})
    gen = Generator(config)
    payload = _payload_for(gen, "not-a-known-task")
    assert payload["options"]["temperature"] == pytest.approx(0.55)


def test_chitchat_payload_uses_map(config):
    """chitchat_reply builds its own payload - must stay aligned with the map."""
    import asyncio

    captured = {}

    async def fake_stream(payload):
        captured.update(payload)
        yield {"message": {"content": "hi"}, "done": True}

    gen = Generator(config)
    gen._streamer = fake_stream
    events = []

    async def collect():
        async for ev in gen.chitchat_reply("hello"):
            events.append(ev)

    asyncio.run(collect())
    assert any(e.kind == "answer" for e in events)
    # The chitchat branch must honour the shared per-task temperature map.
    assert captured["options"]["temperature"] == pytest.approx(
        Generator._TASK_TEMPERATURE[TASK_CHITCHAT]
    )


def test_compare_uses_reasoning_model_when_set(config):
    config = config.model_copy(update={
        "llm_model": "primary",
        "llm_reasoning_model": "reasoner",
    })
    gen = Generator(config)
    assert _payload_for(gen, TASK_COMPARE)["model"] == "reasoner"
    assert _payload_for(gen, TASK_EXTRACT)["model"] == "primary"
