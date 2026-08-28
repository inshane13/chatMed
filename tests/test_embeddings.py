"""Tests for the provider-aware embedding factory and OpenAI-compatible client."""

import asyncio

import llama_index.embeddings.ollama as ollama_emb

import rag.embeddings
from rag.embeddings import EmbeddingConfigError, OpenAICompatEmbedding, embed_model_for
from rag.retriever import Retriever


def _set_openai_embeddings(config, base="https://test.openai.azure.com/openai/v1"):
    config.embedding_provider = "openai"
    config.llm_api_key = "test-token"
    config.llm_base_url = base
    config.embedding_openai_model = "text-embedding-3-small"


# ---------------------------------------------------------------------------
# embed_model_for selection
# ---------------------------------------------------------------------------

def test_embed_model_for_defaults_to_ollama(config):
    embed_model = embed_model_for(config)
    assert isinstance(embed_model, ollama_emb.OllamaEmbedding)


def test_embed_model_for_returns_openai_compat_when_configured(config):
    _set_openai_embeddings(config)
    assert isinstance(embed_model_for(config), OpenAICompatEmbedding)


def test_openai_embedding_requires_explicit_base_url(config):
    config.embedding_provider = "openai"
    config.llm_api_key = "test-token"
    try:
        OpenAICompatEmbedding(config)
    except EmbeddingConfigError as e:
        assert "LLM_BASE_URL" in str(e)
    else:  # pragma: no cover - must fail fast, not fall back to a dead default
        raise AssertionError("missing base URL did not raise EmbeddingConfigError")


# ---------------------------------------------------------------------------
# OpenAI-compatible /embeddings requests
# ---------------------------------------------------------------------------

def _sync_client(embeddings_list):
    class _JsonResponse:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, headers=None, json=None):
            rows = [
                {"embedding": emb}
                for emb in embeddings_list
            ]
            return _JsonResponse({"data": rows})

    return lambda timeout: _Ctx()


def test_get_text_embedding_single(config, monkeypatch):
    _set_openai_embeddings(config)
    monkeypatch.setattr(rag.embeddings.httpx, "Client", _sync_client([[0.1, 0.2, 0.3]]))
    embed_model = OpenAICompatEmbedding(config)
    assert embed_model.get_text_embedding("hello") == [0.1, 0.2, 0.3]


def test_get_text_embeddings_orders_results(config, monkeypatch):
    _set_openai_embeddings(config)
    monkeypatch.setattr(
        rag.embeddings.httpx,
        "Client",
        _sync_client([[1.0], [2.0], [3.0]]),
    )
    embed_model = OpenAICompatEmbedding(config)
    assert embed_model.get_text_embeddings(["a", "b", "c"]) == [[1.0], [2.0], [3.0]]
    assert embed_model.get_text_embeddings([]) == []


def test_get_query_embedding_aliases_text_embedding(config, monkeypatch):
    _set_openai_embeddings(config)
    monkeypatch.setattr(rag.embeddings.httpx, "Client", _sync_client([[0.7, 0.8]]))
    embed_model = OpenAICompatEmbedding(config)
    assert embed_model.get_query_embedding("q") == [0.7, 0.8]


def _async_sync_share(embeddings_list):
    rows = [{"embedding": emb} for emb in embeddings_list]

    class _JsonResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"data": rows}

    class _AsyncCtx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, headers=None, json=None):
            return _JsonResponse()

    return lambda timeout: _AsyncCtx()


def test_aget_text_embedding(config, monkeypatch):
    _set_openai_embeddings(config)
    monkeypatch.setattr(
        rag.embeddings.httpx,
        "AsyncClient",
        _async_sync_share([[0.4, 0.5]]),
    )
    embed_model = OpenAICompatEmbedding(config)
    assert asyncio.run(embed_model.aget_text_embedding("x")) == [0.4, 0.5]


def test_aget_text_embeddings(config, monkeypatch):
    _set_openai_embeddings(config)
    monkeypatch.setattr(
        rag.embeddings.httpx,
        "AsyncClient",
        _async_sync_share([[5.0], [6.0]]),
    )
    embed_model = OpenAICompatEmbedding(config)
    assert asyncio.run(embed_model.aget_text_embeddings(["x", "y"])) == [[5.0], [6.0]]
    assert asyncio.run(embed_model.aget_text_embeddings([])) == []


# ---------------------------------------------------------------------------
# Wiring: components resolve the configured embedding model
# ---------------------------------------------------------------------------

def test_retriever_resolves_openai_embedding(config):
    _set_openai_embeddings(config)
    retriever = Retriever(config)
    assert isinstance(retriever.embed_model, OpenAICompatEmbedding)


def test_config_effective_base_url_has_no_implicit_default(config):
    config.llm_provider = "openai"
    assert config.effective_llm_base_url == ""
    assert not config.openai_configured
