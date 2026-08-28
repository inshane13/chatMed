"""Tests for the RAGEngine facade methods."""

import asyncio

from rag import (
    EMERGENCY_MESSAGE,
    SAFETY_EMERGENCY,
    SAFETY_NORMAL,
    TASK_CHITCHAT,
    TASK_QA,
    RAGEngine,
    StreamEvent,
)


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, session_id=None, task=TASK_QA, owner_id=None, extra_doc_ids=None, thread_id=None):
        self.calls.append((query, session_id, task, owner_id, extra_doc_ids))
        return [query]


class FakeGenerator:
    def __init__(self):
        self.calls = []
        self.task = None
        self.safety = None
        self.routed = (TASK_QA, "rules")

    async def route_task(self, query):
        return self.routed

    def route_task_rules(self, query):
        return self.routed[0]

    def classify_safety(self, query):
        return SAFETY_NORMAL

    async def generate_stream(self, query, nodes, history=None, task=TASK_QA, safety=SAFETY_NORMAL):
        self.calls.append((query, nodes, history))
        self.task = task
        self.safety = safety
        for text in ("a", "b"):
            yield StreamEvent(kind="answer", text=text)


def test_engine_retrieve_facade_delegates(config):
    retriever = FakeRetriever()
    engine = RAGEngine(config, retriever=retriever)

    result = engine.retrieve("question", session_id="s1")
    scoped = engine.retrieve("question", session_id="s1", owner_id="google:a@b.io")

    assert result == ["question"]
    assert retriever.calls == [
        ("question", "s1", TASK_QA, None, None),
        ("question", "s1", TASK_QA, "google:a@b.io", None),
    ]
    assert scoped == ["question"]


def test_engine_generate_stream_facade_delegates(config):
    generator = FakeGenerator()
    engine = RAGEngine(
        config.model_copy(update={"disclaimer_text": ""}), generator=generator
    )

    async def collect():
        return [
            chunk
            async for chunk in engine.generate_stream(
                "q", ["node"], history=[{"role": "user", "content": "hi"}]
            )
        ]

    chunks = asyncio.run(collect())

    assert [c.text for c in chunks] == ["a", "b"]
    assert generator.calls == [("q", ["node"], [{"role": "user", "content": "hi"}])]
    assert generator.task == TASK_QA
    assert generator.safety == SAFETY_NORMAL


def test_engine_generate_stream_appends_disclaimer(config):
    generator = FakeGenerator()
    engine = RAGEngine(config, generator=generator)

    async def collect():
        return [
            chunk
            async for chunk in engine.generate_stream("q", ["node"])
        ]

    chunks = asyncio.run(collect())

    assert chunks[-1].kind == "answer"
    assert "---" in chunks[-1].text and "not medical advice" in chunks[-1].text


def test_engine_chitchat_skips_retrieval(config):
    retriever = FakeRetriever()
    generator = FakeGenerator()
    generator.routed = (TASK_CHITCHAT, "rules")
    engine = RAGEngine(config, retriever=retriever, generator=generator)

    async def collect():
        return [
            c.text
            async for c in engine.generate_stream("hello there", history=None)
        ]

    texts = asyncio.run(collect())

    assert texts == ["a", "b"]
    assert retriever.calls == []  # no retrieval for chitchat
    assert generator.task == TASK_CHITCHAT


def test_engine_emergency_gate_short_circuits(config):
    retriever = FakeRetriever()

    class EmergencyGenerator(FakeGenerator):
        def classify_safety(self, query):
            return SAFETY_EMERGENCY

        async def generate_stream(self, query, nodes, history=None, task=TASK_QA, safety=SAFETY_NORMAL):
            self.calls.append((query, list(nodes), task, safety))
            if safety == SAFETY_EMERGENCY:
                yield StreamEvent(kind="answer", text=EMERGENCY_MESSAGE)
                return
            async for event in super().generate_stream(query, nodes, history=history):
                yield event

    generator = EmergencyGenerator()
    engine = RAGEngine(config, retriever=retriever, generator=generator)

    async def collect():
        return [
            c.text
            async for c in engine.generate_stream("I have severe chest pain right now")
        ]

    texts = asyncio.run(collect())

    joined = "".join(texts)
    assert "medical emergency" in joined
    assert "911" in joined
    assert retriever.calls == []  # never retrieved
    # Main generation was invoked once, directly with the emergency flag.
    assert generator.calls == [
        ("I have severe chest pain right now", [], TASK_QA, SAFETY_EMERGENCY)
    ]
