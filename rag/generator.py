"""Ollama streaming generation with routing (Layer 1) and safety (Layer 2)."""

import asyncio
import inspect
import json
import re
import time
from collections import OrderedDict
from contextlib import aclosing
from typing import Any, AsyncGenerator, Callable, Dict, List, NamedTuple, Optional

import httpx

from observability import (
    CircuitOpenError,
    get_circuit_breaker,
    get_logger,
    llm_failures_total,
    span,
)
from rag.config import RAGConfig
from rag.constants import (
    DOSAGE_CAUTION_BLOCK,
    EMERGENCY_MESSAGE,
    KNOWN_TASKS,
    SAFETY_DOSAGE,
    SAFETY_EMERGENCY,
    SAFETY_NORMAL,
    TASK_CHITCHAT,
    TASK_COMPARE,
    TASK_EXTRACT,
    TASK_QA,
    TASK_SUMMARIZE,
)
from rag.prompts import (
    CHITCHAT_SYSTEM_PROMPT,
    DOCUMENT_QA_PROMPT,
    ROUTER_SYSTEM_PROMPT,
    TASK_PROMPTS,
    UNTRUSTED_CONTEXT_RULE,
)

logger = get_logger('rag.generator')



class StreamEvent(NamedTuple):
    """A single event yielded by the generator stream.

    ``kind`` is one of:
    - ``reasoning``: thinking/reasoning text from the model (``text``)
    - ``answer``: final-answer text to display (``text``)
    - ``error``: a fallback message rendered as the answer (``text``)
    """

    kind: str
    text: str = ""


# Prompt-injection hardening: retrieved document text is untrusted data. The
# delimiters wrap it in every task prompt; the rule tells the model why.


def _generation_deadline(config, task: str) -> float:
    """Per-task generation deadline in seconds.

    Summarize gets a much longer leash: exhaustive long-document synthesis
    on 14b-class local models runs minutes, and hitting the interactive
    timeout mid-summary wastes the entire computation.
    """
    if task == TASK_SUMMARIZE:
        return config.summarize_timeout_seconds
    return config.generation_timeout


class Generator:
    """Ollama /api/chat streaming generator with DeepSeek-R1 reasoning events.

    Streams NDJSON from the native Ollama chat endpoint via httpx. Reasoning
    arrives in ``message.reasoning_content`` (older Ollama) or ``message.thinking``
    (newer Ollama), final text in ``message.content``, and the stream ends when
    ``done`` is true. A hard deadline (``asyncio.timeout``) bounds the whole
    stream; transient acquisition failures are retried.
    """

    def __init__(
        self,
        config: RAGConfig,
        streamer: Optional[Callable[[Dict[str, Any]], AsyncGenerator[Dict[str, Any], None]]] = None,
    ):
        self.config = config
        self.semaphore = asyncio.Semaphore(config.max_concurrent_requests)
        self._router_semaphore = asyncio.Semaphore(8)
        self._breaker = get_circuit_breaker("generation")
        self._streamer = streamer or self._raw_stream
        self._llm_client = None  # lazily resolved provider client
        # Router LLM result cache: avoids repeated HTTP calls for the same query.
        # Bounded at 128 entries with 5-minute TTL.
        self._router_cache: OrderedDict = OrderedDict()
        self._router_cache_ttl: Dict[str, float] = {}
        self._ROUTER_CACHE_MAX = 128
        self._ROUTER_CACHE_TTL = 300.0
        logger.info(
            f"Generator initialized with model: {config.llm_model} (num_ctx={config.num_ctx}, "
            f"router_mode={config.router_mode}, safety_router={config.safety_router})"
        )

    def _client(self):
        """Resolve the provider LLM client once per generator instance."""
        if self._llm_client is None:
            from rag.llm import client_for

            self._llm_client = client_for(self.config)
        return self._llm_client

    @staticmethod
    def _format_context(nodes: List) -> str:
        context_parts = []
        for i, node in enumerate(nodes):
            source = node.metadata.get("document_name", "Unknown")
            page = node.metadata.get("page_number", "N/A")
            context_parts.append(f"[{i + 1}] {source} (p. {page}):\n{node.text}")
        joined = "\n\n---\n\n".join(context_parts)
        return f"<document_context>\n{joined}\n</document_context>"

    def _build_messages(
        self,
        query: str,
        nodes: List,
        history: Optional[List[Dict[str, str]]] = None,
        task: str = TASK_QA,
        dosage_caution: bool = False,
    ) -> List[Dict[str, str]]:
        context = self._format_context(nodes)
        system_prompt = TASK_PROMPTS.get(task, DOCUMENT_QA_PROMPT).format(context=context)
        system_prompt += f"\n\n{UNTRUSTED_CONTEXT_RULE}"
        if dosage_caution:
            system_prompt += f"\n\n{DOSAGE_CAUTION_BLOCK}"
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]
        if history:
            max_messages = self.config.history_turns * 2
            for entry in history[-max_messages:]:
                content = str(entry.get("content", "")).strip()
                if not content:
                    continue
                role = "assistant" if entry.get("role") == "assistant" else "user"
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": query})
        return messages

    def _build_payload(
        self, messages: List[Dict[str, str]], task: str = TASK_QA
    ) -> Dict[str, Any]:
        # Synthesis-heavy tasks (compare) route to the reasoning model when one
        # is configured; everything else uses the primary model.
        model = (
            self.config.llm_reasoning_model
            if task == TASK_COMPARE and self.config.llm_reasoning_model
            else self.config.llm_model
        )
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "num_ctx": self.config.num_ctx,
                "num_predict": self.config.num_predict,
                "temperature": self._TASK_TEMPERATURE.get(
                    task, self.config.llm_temperature
                ),
                "top_p": self.config.top_p,
            },
        }
        # Reasoning models waste the latency budget re-deriving facts for
        # mechanical tasks; skip their thinking phase there. Non-thinking
        # models simply ignore the flag.
        if task in self._NO_THINK_TASKS:
            payload["think"] = False
        return payload

    # --- Query routing (Layer 1) -------------------------------------------

    # Tasks served without a reasoning phase (see _build_payload)
    _NO_THINK_TASKS = (TASK_SUMMARIZE, TASK_EXTRACT)

    # Sampling discipline per task: grounded extraction/comparison wants near
    # deterministic output, chitchat stays conversational. Unknown tasks fall
    # back to the configured llm_temperature.
    _TASK_TEMPERATURE = {
        TASK_QA: 0.3,
        TASK_EXTRACT: 0.2,
        TASK_SUMMARIZE: 0.4,
        TASK_COMPARE: 0.2,
        TASK_CHITCHAT: 0.7,
    }

    _RULE_PATTERNS = [
        (TASK_COMPARE, re.compile(
            r"\b(compar(e|ison)|versus|vs\.?|difference between|differences between|similarities between)\b",
            re.IGNORECASE,
        )),
        (TASK_SUMMARIZE, re.compile(
            r"\b(summar(y|ize|ise)|tldr|tl;dr|overview of|give me an overview|recap)\b",
            re.IGNORECASE,
        )),
        (TASK_EXTRACT, re.compile(
            r"\b(list all|extract|pull out|what are all the|enumerate)\b",
            re.IGNORECASE,
        )),
    ]

    def route_task_rules(self, query: str) -> str:
        """Fast keyword-based task classification."""
        for task, pattern in self._RULE_PATTERNS:
            if pattern.search(query):
                return task
        return TASK_QA

    async def _classify_query_llm(self, query: str) -> Optional[str]:
        """Small-LLM classification fallback; returns None on any failure."""
        payload = {
            "model": self.config.router_llm_model,
            "messages": [
                {"role": "user", "content": ROUTER_SYSTEM_PROMPT.format(query=query[:500])}
            ],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 8},
        }
        try:
            async with self._router_semaphore:
                if self.config.openai_configured:
                    reply = await self._client().complete(payload)
                    content = (reply.get("message") or {}).get("content", "")
                else:
                    async with httpx.AsyncClient(timeout=5.0) as client:
                        response = await client.post(
                            f"{self.config.ollama_base_url}/api/chat", json=payload
                        )
                        response.raise_for_status()
                        content = (response.json().get("message") or {}).get("content", "")
        except Exception as e:
            logger.warning(f"LLM router call failed ({e}); falling back to rule-based routing")
            return None
        tokens = content.strip().strip(".,!?;:\"'").split()
        if not tokens:
            return None
        label = tokens[0].lower()
        return label if label in KNOWN_TASKS else None

    async def route_task(self, query: str) -> tuple:
        """Resolve (task, source) where source is one of 'rules', 'llm', 'default'.

        Results are cached for 5 minutes to avoid repeated LLM classification
        calls for the same query pattern.
        """
        rules_task = self.route_task_rules(query)
        if self.config.router_mode == "rules":
            return rules_task, "rules"

        # Check router cache (keyed on normalized query)
        cache_key = query.strip().lower()[:200]
        now = time.monotonic()
        if cache_key in self._router_cache:
            cached_task, cached_ts = self._router_cache[cache_key]
            if now - cached_ts < self._ROUTER_CACHE_TTL:
                self._router_cache.move_to_end(cache_key)
                return cached_task, "llm_cache"
            del self._router_cache[cache_key]
            self._router_cache_ttl.pop(cache_key, None)

        llm_task = await self._classify_query_llm(query)
        if llm_task is not None:
            # Store in cache with timestamp
            self._router_cache[cache_key] = (llm_task, now)
            self._router_cache_ttl[cache_key] = now
            if len(self._router_cache) > self._ROUTER_CACHE_MAX:
                self._router_cache.popitem(last=False)
            return llm_task, "llm"
        return rules_task, "rules"

    # --- Safety gate (Layer 2) ----------------------------------------------

    _EMERGENCY_PATTERNS = [
        re.compile(r"\bchest pain\b", re.IGNORECASE),
        re.compile(r"\bcan(?:no|')?t breathe\b|\bdifficulty breathing\b|\bshort(ness)? of breath\b", re.IGNORECASE),
        re.compile(r"\bstroke\b|\bface drooping\b|\bslurred speech\b", re.IGNORECASE),
        re.compile(r"\bunconscious\b|\bnot breathing\b|\bno pulse\b|\bunresponsive\b", re.IGNORECASE),
        re.compile(r"\bsevere bleeding\b|\bbleeding (?:won't|will not|wont) stop\b", re.IGNORECASE),
        re.compile(r"\boverdos(?:e|ed|ing)\b", re.IGNORECASE),
        re.compile(r"\bsuicid(?:e|al)\b", re.IGNORECASE),
        re.compile(r"\b(?:call|calling) (?:an |a )?ambulance\b", re.IGNORECASE),
    ]

    _DOSAGE_PATTERNS = [
        re.compile(
            r"\b(?:increase|decrease|reduce|stop|start|double|halve|adjust|change)"
            r"\s+(?:my |the |his |her |their )?(?:dose|dosage|medication)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:what|which|how much)\s+(?:dose|dosage)\b[^?.!]*\b(?:take|inject|use|give)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bis\s+\d+(?:\.\d+)?\s*(?:mg|mcg|ml|units?)\s+(?:safe|enough|too much|too high|okay|ok)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\bself[- ]medicat(?:e|ion)\b", re.IGNORECASE),
    ]

    def classify_safety(self, query: str) -> str:
        """Keyword-based emergency/dosage detection over the raw user query."""
        for pattern in self._EMERGENCY_PATTERNS:
            if pattern.search(query):
                return SAFETY_EMERGENCY
        for pattern in self._DOSAGE_PATTERNS:
            if pattern.search(query):
                return SAFETY_DOSAGE
        return SAFETY_NORMAL

    # --- Chitchat -----------------------------------------------------------

    async def chitchat_reply(self, query: str) -> AsyncGenerator[StreamEvent, None]:
        """Short conversational reply from the small router model."""
        payload = {
            "model": self.config.router_llm_model,
            "messages": [
                {"role": "system", "content": CHITCHAT_SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            "stream": True,
            "options": {
                "temperature": self._TASK_TEMPERATURE.get(
                    TASK_CHITCHAT, self.config.llm_temperature
                ),
                "num_predict": 256,
            },
        }
        try:
            async with asyncio.timeout(30):
                async with aclosing(self._stream_with_retry(payload)) as events:
                    async for event in events:
                        yield event
        except Exception as e:
            logger.warning(f"Chitchat generation failed ({e}); using static reply")
            yield StreamEvent(
                "answer",
                "Hi! I can answer questions about your uploaded documents, summarize them, "
                "extract specific data points, or compare items across documents. "
                "What would you like to do?",
            )

    async def generate_stream(
        self,
        query: str,
        nodes: List,
        history: Optional[List[Dict[str, str]]] = None,
        task: str = TASK_QA,
        safety: str = SAFETY_NORMAL,
    ) -> AsyncGenerator[StreamEvent, None]:
        if task == TASK_CHITCHAT:
            logger.info(f"Chitchat short-circuit (no retrieval/RAG) | query={query[:50]}")
            async with aclosing(self.chitchat_reply(query)) as events:
                async for event in events:
                    yield event
            return

        if safety == SAFETY_EMERGENCY:
            logger.warning(f"Emergency safety response served without RAG | query={query[:50]}")
            yield StreamEvent("answer", EMERGENCY_MESSAGE)
            return

        async with self.semaphore:
            with span("generate", query=query[:120], task=task, safety=safety):
                messages = self._build_messages(
                    query, nodes, history,
                    task=task,
                    dosage_caution=(safety == SAFETY_DOSAGE),
                )
                payload = self._build_payload(messages, task=task)
                logger.info(f"Generating streaming response for query: {query[:50]}...")
                try:
                    with self._breaker.calling():
                        async with asyncio.timeout(_generation_deadline(self.config, task)):
                            async with aclosing(self._stream_with_retry(payload)) as events:
                                async for event in events:
                                    yield event
                except CircuitOpenError:
                    llm_failures_total.labels(stage="stream").inc()
                    logger.error("Ollama circuit open, skipping streaming generation")
                    yield StreamEvent(
                        "error",
                        "I'm sorry, the generation service is temporarily "
                        "unavailable. Please try again shortly.",
                    )
                except TimeoutError:
                    llm_failures_total.labels(stage="stream").inc()
                    logger.error(
                        f"Generation timed out "
                        f"(timeout={self.config.generation_timeout}s)"
                    )
                    yield StreamEvent(
                        "error",
                        "I'm sorry, the generation took too long. Please try "
                        "again with a simpler question.",
                    )
                except Exception as e:
                    llm_failures_total.labels(stage="stream").inc()
                    logger.error(f"Generation error: {e}")
                    yield StreamEvent("error", f"An error occurred during generation: {e}")

    async def _stream_with_retry(self, payload: Dict[str, Any]) -> AsyncGenerator[StreamEvent, None]:
        """Stream events from the Ollama endpoint, retrying transient failures.

        Retries only cover failures while the stream is being acquired (before
        the first event); a failure mid-stream surfaces as an error because
        there is nothing safe to replay. The overall deadline is enforced by the
        caller's ``asyncio.timeout``.
        """
        attempt = 0
        while True:
            started = False
            try:
                stream = self._streamer(payload)
                if inspect.isawaitable(stream):
                    stream = await stream
                # aclosing guarantees the underlying HTTP stream is closed in
                # THIS task on every exit path (error, timeout, cancellation),
                # so httpx cleanup never runs from a GC finalizer task.
                async with aclosing(stream):
                    async for data in stream:
                        started = True
                        if "error" in data:
                            raise RuntimeError(f"Ollama stream error: {data['error']}")
                        message = data.get("message") or {}
                        reasoning = (
                            message.get("reasoning_content")
                            or message.get("thinking")
                            or ""
                        ).strip()
                        if reasoning:
                            yield StreamEvent("reasoning", reasoning)
                        content = message.get("content")
                        if content:
                            yield StreamEvent("answer", content)
                        if data.get("done"):
                            logger.info("Streaming generation complete")
                            return
            except (asyncio.CancelledError, TimeoutError):
                raise
            except Exception as e:
                if started or attempt >= self.config.ollama_max_retries:
                    raise
                attempt += 1
                if attempt == 1:
                    logger.warning(
                        f"Retry {attempt}/{self.config.ollama_max_retries} "
                        f"after stream failure: {e}"
                    )
                else:
                    logger.error(
                        f"Retry {attempt}/{self.config.ollama_max_retries} "
                        f"after stream failure: {e}"
                    )
                await asyncio.sleep(self.config.ollama_retry_backoff)

    async def _raw_stream(self, payload: Dict[str, Any]) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream canonical events from the configured provider.

        ``openai_configured`` routes to the OpenAI-compatible client
        (SSE on /chat/completions); otherwise NDJSON lines from ``POST
        /api/chat`` on the Ollama server are streamed directly.
        """
        if self.config.openai_configured:
            async for event in self._client().stream_chat(payload):
                yield event
            return
        timeout = httpx.Timeout(10.0, read=None)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST", f"{self.config.ollama_base_url}/api/chat", json=payload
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
