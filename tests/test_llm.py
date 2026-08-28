"""Tests for the provider LLM adapter (Ollama native + OpenAI-compatible)."""

import asyncio
import json

import rag.llm
from rag.generator import Generator
from rag.llm import OllamaClient, OpenAICompatClient, client_for
from rag.relevance import RelevanceClassifier


def _set_openai(config):
    config.llm_provider = "openai"
    config.llm_api_key = "test-token"
    config.llm_base_url = "https://test.openai.azure.com/openai/v1"


def _collect(agen):
    async def run():
        return [item async for item in agen]

    return asyncio.run(run())


# ---------------------------------------------------------------------------
# client_for selection
# ---------------------------------------------------------------------------

def test_client_for_defaults_to_ollama(config):
    assert isinstance(client_for(config), OllamaClient)


def test_client_for_returns_openai_when_configured(config):
    _set_openai(config)
    assert isinstance(client_for(config), OpenAICompatClient)


# ---------------------------------------------------------------------------
# OpenAI-compatible non-streaming completion
# ---------------------------------------------------------------------------

class _JsonResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


class _PostClient:
    def __init__(self, data):
        self._data = data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, headers=None, json=None):
        return _JsonResponse(self._data)


def test_openai_client_requires_explicit_base_url(config):
    config.llm_provider = "openai"
    config.llm_api_key = "test-token"
    try:
        OpenAICompatClient(config)
    except rag.llm.LLMError as e:
        assert "LLM_BASE_URL" in str(e)
    else:  # pragma: no cover - the client must fail fast, not use a dead default
        raise AssertionError("missing base URL did not raise LLMError")


def test_openai_complete_returns_canonical_message(config, monkeypatch):
    _set_openai(config)
    monkeypatch.setattr(
        rag.llm.httpx,
        "AsyncClient",
        lambda timeout: _PostClient({"choices": [{"message": {"content": "compare"}}]}),
    )
    client = OpenAICompatClient(config)
    result = asyncio.run(
        client.complete(
            {
                "model": "gpt-mini",
                "messages": [{"role": "user", "content": "x"}],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 8},
            }
        )
    )
    assert result == {"message": {"content": "compare"}}


def test_openai_complete_empty_choices_returns_empty(config, monkeypatch):
    _set_openai(config)
    monkeypatch.setattr(
        rag.llm.httpx,
        "AsyncClient",
        lambda timeout: _PostClient({"choices": []}),
    )
    client = OpenAICompatClient(config)
    result = asyncio.run(
        client.complete({"model": "m", "messages": [], "options": {}})
    )
    assert result == {"message": {"content": ""}}


# ---------------------------------------------------------------------------
# OpenAI-compatible SSE streaming
# ---------------------------------------------------------------------------

def _sse_client(*lines):
    class _LinesResponse:
        def raise_for_status(self):
            return None

        async def aiter_lines(self):
            for line in lines:
                yield line

    class _StreamCtx:
        def __init__(self, response):
            self._response = response

        async def __aenter__(self):
            return self._response

        async def __aexit__(self, *exc):
            return False

    class _StreamingClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, method, url, headers=None, json=None):
            return _StreamCtx(_LinesResponse())

    return lambda timeout: _StreamingClient()


def test_openai_stream_normalises_sse_frames(config, monkeypatch):
    _set_openai(config)
    frames = [
        f"data: {json.dumps({'choices': [{'delta': {'reasoning_content': 'hmm'}}]})}",
        f"data: {json.dumps({'choices': [{'delta': {'content': 'Hello'}}]})}",
        f"data: {json.dumps({'choices': [{'delta': {'content': ' world'}}]})}",
        "data: [DONE]",
        "",
    ]
    monkeypatch.setattr(rag.llm.httpx, "AsyncClient", _sse_client(*frames))
    client = OpenAICompatClient(config)
    events = _collect(
        client.stream_chat(
            {"model": "m", "messages": [], "stream": True, "options": {}}
        )
    )
    assert events == [
        {"message": {"reasoning_content": "hmm"}},
        {"message": {"content": "Hello"}},
        {"message": {"content": " world"}},
        {"done": True},
    ]


def test_openai_stream_surfaces_provider_error(config, monkeypatch):
    _set_openai(config)
    frames = [
        f"data: {json.dumps({'error': {'message': 'quota exceeded'}})}",
        "",
    ]
    monkeypatch.setattr(rag.llm.httpx, "AsyncClient", _sse_client(*frames))
    client = OpenAICompatClient(config)
    try:
        _collect(
            client.stream_chat({"model": "m", "messages": [], "stream": True, "options": {}})
        )
    except rag.llm.LLMError as e:
        assert "quota exceeded" in str(e)
    else:  # pragma: no cover - the error must not be swallowed
        raise AssertionError("provider stream error was not raised")


# ---------------------------------------------------------------------------
# Generator routes through the openai client when configured
# ---------------------------------------------------------------------------

def test_generator_raw_stream_uses_openai_client(config, monkeypatch):
    _set_openai(config)
    frames = [
        f"data: {json.dumps({'choices': [{'delta': {'content': 'answer'}}]})}",
        "data: [DONE]",
        "",
    ]
    monkeypatch.setattr(rag.llm.httpx, "AsyncClient", _sse_client(*frames))
    generator = Generator(config)
    events = _collect(
        generator._raw_stream({"model": "m", "messages": [], "stream": True, "options": {}})
    )
    assert events == [{"message": {"content": "answer"}}, {"done": True}]


def test_classify_query_llm_uses_openai_complete(config, monkeypatch):
    _set_openai(config)
    config.router_mode = "hybrid"
    monkeypatch.setattr(
        rag.llm.httpx,
        "AsyncClient",
        lambda timeout: _PostClient({"choices": [{"message": {"content": "compare"}}]}),
    )
    generator = Generator(config)
    assert asyncio.run(generator._classify_query_llm("A vs B")) == "compare"


def test_relevance_classify_uses_openai_complete(config, monkeypatch):
    _set_openai(config)
    monkeypatch.setattr(
        rag.llm.httpx,
        "AsyncClient",
        lambda timeout: _PostClient({"choices": [{"message": {"content": "medical"}}]}),
    )
    classifier = RelevanceClassifier(config)
    assert asyncio.run(classifier._classify_llm("sample")) == "medical"
