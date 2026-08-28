"""Provider-aware LLM client: native Ollama or OpenAI-compatible cloud endpoints.

The RAG pipeline speaks one canonical transport: a platform-agnostic request
payload dict (``model``, ``messages``, ``options``) plus a canonical response
shape. This module maps those onto real providers:

- ``OllamaClient``        -> POST /api/chat (NDJSON stream, Ollama-native)
- ``OpenAICompatClient``  -> POST /chat/completions (OpenAI/SSE) for Microsoft
                             Foundry / Azure OpenAI endpoints. ``RAGConfig``
                             supplies the full OpenAI-compatible base URL
                             (Azure OpenAI v1 or Foundry Models serverless).

Selection is driven by ``RAGConfig.llm_provider``. Callers that already have a
proven, tested Ollama path (generator streaming, relevance classification)
keep it untouched and only route through this module when ``openai_configured``
is true - so no code path changes behaviour on the local/default stack.

Canonical stream event dicts (yielded by ``stream_chat``):
    {"message": {"reasoning_content": str}}   # thinking (if provider emits it)
    {"message": {"content": str}}             # answer token
    {"done": True}                            # stream terminated cleanly

Canonical completion dict (returned by ``complete``):
    {"message": {"content": str}}
"""

from __future__ import annotations

import json
from typing import Any, Dict

import httpx

from observability import get_logger

logger = get_logger("rag.llm")


class LLMError(Exception):
    """Raised when a provider call fails without a retryable health signal."""


def _canonical_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Normalise a caller payload into the canonical request dict."""
    options = dict(payload.get("options") or {})
    return {
        "model": payload.get("model"),
        "messages": payload.get("messages") or [],
        "stream": bool(payload.get("stream")),
        "options": options,
    }


class OllamaClient:
    """Native Ollama /api/chat client (stream + one-shot completion)."""

    provider = "ollama"

    def __init__(self, config):
        self._base_url = (config.ollama_base_url).rstrip("/")

    async def stream_chat(self, payload: Dict[str, Any]):
        """Stream NDJSON lines from POST /api/chat.

        Mirrors the generator's original raw stream so this client can be used
        anywhere the canonical event shape is consumed.
        """
        options = payload.get("options") or {}
        body: Dict[str, Any] = {
            "model": payload["model"],
            "messages": payload["messages"],
            "stream": True,
            "options": {
                "num_ctx": options.get("num_ctx"),
                "num_predict": options.get("num_predict"),
                "temperature": options.get("temperature"),
                "top_p": options.get("top_p"),
            },
        }
        if options.get("think") is not None:
            body["think"] = options["think"]
        timeout = httpx.Timeout(10.0, read=None)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", f"{self._base_url}/api/chat", json=body
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning("Skipping malformed JSON line from Ollama stream")

    async def complete(self, payload: Dict[str, Any]):
        """One-shot non-streaming completion; returns the canonical response."""
        options = payload.get("options") or {}
        body: Dict[str, Any] = {
            "model": payload["model"],
            "messages": payload["messages"],
            "stream": False,
            "options": {
                "temperature": options.get("temperature", 0.0),
                "num_predict": options.get("num_predict"),
            },
        }
        async with httpx.AsyncClient(timeout=8.0) as client:
            response = await client.post(f"{self._base_url}/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
        return {"message": {"content": (data.get("message") or {}).get("content", "")}}


class OpenAICompatClient:
    """OpenAI-compatible /chat/completions client (Foundry / Azure OpenAI).

    Streaming parses SSE ``data:`` frames and normalises them into the canonical
    event dicts so the generator's existing event-parse layer is unchanged.
    """

    provider = "openai"

    def __init__(self, config):
        self._base_url = config.effective_llm_base_url
        self._api_key = config.llm_api_key or ""
        if not self._base_url:
            raise LLMError(
                "llm_provider='openai' requires an OpenAI-compatible base URL "
                "(set LLM_BASE_URL, e.g. https://<resource>.openai.azure.com/openai/v1/)"
            )
        if not self._api_key:
            raise LLMError(
                "llm_provider='openai' requires an API key "
                "(set AZURE_AI_FOUNDRY_API_KEY / AZURE_OPENAI_API_KEY / LLM_API_KEY)"
            )
        self._timeout = httpx.Timeout(60.0, read=None)

    def _headers(self) -> Dict[str, str]:
        # Azure OpenAI v1 accepts ``api-key``; Foundry Models accept
        # ``Authorization: Bearer``. Sending both keeps either endpoint happy.
        return {
            "Authorization": f"Bearer {self._api_key}",
            "api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _body(
        self, payload: Dict[str, Any], stream: bool
    ) -> Dict[str, Any]:
        options = payload.get("options") or {}
        body: Dict[str, Any] = {
            "model": payload["model"],
            "messages": payload["messages"],
            "stream": stream,
            "temperature": options.get("temperature", 0.5),
        }
        num_predict = options.get("num_predict")
        if num_predict is not None:
            body["max_tokens"] = num_predict
        top_p = options.get("top_p")
        if top_p is not None:
            body["top_p"] = top_p
        return body

    async def complete(self, payload: Dict[str, Any]):
        """One-shot completion -> canonical ``{"message": {"content": ...}}``."""
        body = self._body(payload, stream=False)
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=body,
            )
            response.raise_for_status()
            data = response.json()
        try:
            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = message.get("content") or message.get("reasoning_content") or ""
        except Exception as e:  # pragma: no cover - defensive shape guard
            logger.warning(f"Unexpected OpenAI completion shape ({e}): {data}")
            content = ""
        return {"message": {"content": content}}

    async def stream_chat(self, payload: Dict[str, Any]):
        """Stream SSE tokens as canonical event dicts."""
        body = self._body(payload, stream=True)
        endpoint = f"{self._base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST", endpoint, headers=self._headers(), json=body
            ) as response:
                response.raise_for_status()
                async for raw in response.aiter_lines():
                    line = raw.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        yield {"done": True}
                        return
                    try:
                        item = json.loads(data)
                    except json.JSONDecodeError:
                        logger.warning("Skipping malformed SSE frame from provider")
                        continue
                    if item.get("error"):
                        raise LLMError(f"Provider stream error: {item['error']}")
                    choices = item.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    reasoning = (delta.get("reasoning_content") or "").strip()
                    if reasoning:
                        yield {"message": {"reasoning_content": reasoning}}
                    content = delta.get("content")
                    if content:
                        yield {"message": {"content": content}}


def client_for(config) -> Any:
    """Return the LLM client matching ``config.llm_provider``."""
    if config.openai_configured:
        return OpenAICompatClient(config)
    return OllamaClient(config)
