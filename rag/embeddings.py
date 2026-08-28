"""Provider-aware embedding models for the RAG pipeline.

``embed_model_for`` returns a model matching the configured
``embedding_provider``:

- ``ollama`` -> llama-index ``OllamaEmbedding`` (default, zero-config)
- ``local``  -> llama-index fastembed ``FastEmbedEmbedding`` (free offline ONNX)
- ``openai`` -> ``OpenAICompatEmbedding``: OpenAI-compatible ``/embeddings`` on
  Azure OpenAI / Foundry, talking straight to ``httpx`` (the ``openai`` SDK is
  not a dependency).

Duck-typed to the llama-index ``BaseEmbedding`` surface (the four
get/aget_text_embedding methods plus query aliases), so it can be dropped into
``Settings.embed_model`` or ``Retriever.embed_model`` unchanged. All llama_index
imports are lazy so this module imports with zero heavy dependencies (the test
suite stubs llama_index out entirely).
"""

from __future__ import annotations

from typing import Any, Dict, List

import httpx

from observability import get_logger

logger = get_logger("rag.embeddings")


class EmbeddingConfigError(Exception):
    """Raised when the embedding provider is misconfigured."""


class OpenAICompatEmbedding:
    """OpenAI-compatible ``/embeddings`` client (Azure OpenAI v1 / Foundry)."""

    provider = "openai"

    def __init__(self, config):
        self._base_url = config.effective_llm_base_url
        self._api_key = config.llm_api_key or ""
        self._model = config.embedding_openai_model
        self._timeout = httpx.Timeout(60.0, read=None)
        embed_dim = getattr(config, "embedding_dim", None)
        self.embed_dim = embed_dim
        if not self._base_url:
            raise EmbeddingConfigError(
                "embedding_provider='openai' requires an OpenAI-compatible base "
                "URL (set LLM_BASE_URL, e.g. "
                "https://<resource>.openai.azure.com/openai/v1/)"
            )
        if not self._api_key:
            raise EmbeddingConfigError(
                "embedding_provider='openai' requires an API key "
                "(set AZURE_AI_FOUNDRY_API_KEY / AZURE_OPENAI_API_KEY / LLM_API_KEY)"
            )

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _body(self, texts: List[str]) -> Dict[str, Any]:
        return {"model": self._model, "input": texts}

    @staticmethod
    def _extract_embeddings(data: Dict[str, Any]) -> List[List[float]]:
        rows = data.get("data") or []
        embeddings = [row.get("embedding") for row in rows if row.get("embedding")]
        return embeddings

    def _request(self, texts: List[str]) -> List[List[float]]:
        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(
                f"{self._base_url}/embeddings",
                headers=self._headers(),
                json=self._body(texts),
            )
            response.raise_for_status()
            return self._extract_embeddings(response.json())

    async def _arequest(self, texts: List[str]) -> List[List[float]]:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/embeddings",
                headers=self._headers(),
                json=self._body(texts),
            )
            response.raise_for_status()
            return self._extract_embeddings(response.json())

    def get_text_embedding(self, text: str) -> List[float]:
        embeddings = self._request([text])
        return embeddings[0] if embeddings else []

    def get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return self._request(texts)

    async def aget_text_embedding(self, text: str) -> List[float]:
        embeddings = await self._arequest([text])
        return embeddings[0] if embeddings else []

    async def aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return await self._arequest(texts)

    # llama-index still routes through the legacy query aliases on some paths.
    def get_query_embedding(self, query: str) -> List[float]:
        return self.get_text_embedding(query)

    def get_query_embeddings(self, queries: List[str]) -> List[List[float]]:
        return self.get_text_embeddings(queries)

    async def aget_query_embedding(self, query: str) -> List[float]:
        return await self.aget_text_embedding(query)

    async def aget_query_embeddings(self, queries: List[str]) -> List[List[float]]:
        return await self.aget_text_embeddings(queries)


def embed_model_for(config):
    """Return the embedding model matching ``config.embedding_provider``."""
    provider = config.embedding_provider
    if provider == "openai":
        return OpenAICompatEmbedding(config)
    if provider == "local":
        from llama_index.embeddings.fastembed import FastEmbedEmbedding

        return FastEmbedEmbedding(model_name=config.embedding_local_model)
    from llama_index.embeddings.ollama import OllamaEmbedding

    return OllamaEmbedding(
        model_name=config.embedding_model,
        base_url=config.ollama_base_url,
    )
