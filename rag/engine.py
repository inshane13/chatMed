"""RAGEngine facade wiring ingestor, retriever, and generator together."""

from contextlib import aclosing
from typing import Any, AsyncGenerator, Dict, List, Optional

from llama_index.core import Settings
from qdrant_client import models

from observability import get_logger, span
from rag.config import RAGConfig
from rag.constants import (
    CHUNK_TYPE_KEY,
    CHUNK_TYPE_TABLE,
    CHUNK_TYPE_TEXT,
    SAFETY_EMERGENCY,
    SAFETY_NORMAL,
    SECTION_ABSTRACT,
    SECTION_BODY_CONTENT,
    SECTION_DIAGNOSIS,
    SECTION_DISCLAIMER,
    SECTION_LAB_RESULTS,
    SECTION_METHODS,
    SECTION_RESULTS,
    SECTION_TAIL_REFERENCE,
    SECTION_TREATMENT_DOSAGE,
    SECTION_TYPE_KEY,
    TASK_CHITCHAT,
    TASK_QA,
)
from rag.embeddings import embed_model_for
from rag.generator import Generator, StreamEvent
from rag.ingestor import Ingestor
from rag.retriever import Retriever

logger = get_logger('rag.engine')



class RAGEngine:
    """Production wrapper for the RAG components.

    Supports optional dependency injection of components for testability.
    """

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        ingestor: Optional[Ingestor] = None,
        retriever: Optional[Retriever] = None,
        generator: Optional[Generator] = None,
    ):
        self.config = config or RAGConfig.from_env()

        # Configure LlamaIndex Settings to embed via the configured provider.
        Settings.embed_model = embed_model_for(self.config)

        self.ingestor = ingestor or Ingestor(self.config)
        self.retriever = retriever or Retriever(self.config)
        self.generator = generator or Generator(self.config)
        logger.info("RAGEngine initialized with all components")

    def load_and_split_pdf(
        self, file_path: str, doc_type: Optional[str] = None, owner_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> List:
        return self.ingestor.process_pdf(file_path, doc_type=doc_type, owner_id=owner_id, thread_id=thread_id)

    def retrieve(
        self,
        query: str,
        session_id: Optional[str] = None,
        task: str = TASK_QA,
        owner_id: Optional[str] = None,
        extra_doc_ids: Optional[List[str]] = None,
        thread_id: Optional[str] = None,
    ) -> List:
        """Retrieve relevant nodes for a query (with per-session caching).

        When ``owner_id`` is provided, hits are restricted to that requester's
        documents plus the shared corpus via a mandatory pre-search filter.
        ``extra_doc_ids`` adds documents explicitly shared with the requester
        (resolved from the ACL store) via a second merged search pass.
        ``thread_id`` scopes retrieval to a specific chat session's uploads.
        """
        return self.retriever.retrieve(
            query,
            session_id=session_id,
            task=task,
            owner_id=owner_id,
            extra_doc_ids=extra_doc_ids,
            thread_id=thread_id,
        )

    async def generate_stream(
        self,
        query: str,
        nodes: Optional[List] = None,
        history: Optional[List[Dict[str, str]]] = None,
        session_id: Optional[str] = None,
        task: Optional[str] = None,
        safety: Optional[str] = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """End-to-end streaming pipeline: safety gate -> route -> retrieve -> generate.

        When ``nodes`` is provided (legacy callers/tests), retrieval is skipped
        and the given context is used; the router still picks the prompt task.
        Pass explicitly resolved ``task``/``safety`` (e.g. from the UI layer) to
        skip the internal routing pass. A configured medical disclaimer is
        appended after a non-empty answer.
        """
        # Layer 2: safety gate runs before anything else.
        if safety is None:
            safety = (
                self.generator.classify_safety(query)
                if self.config.safety_router
                else SAFETY_NORMAL
            )
        if safety == SAFETY_EMERGENCY:
            logger.warning(f"Emergency safety gate triggered | query={query[:60]}")
            async with aclosing(self.generator.generate_stream(
                query, [], history=history, task=TASK_QA, safety=safety
            )) as events:
                async for event in events:
                    yield event
            return

        # Layer 1: task routing.
        if task is not None:
            source = "caller"
        elif nodes is not None:
            task, source = self.generator.route_task_rules(query), "rules"
        else:
            task, source = await self.generator.route_task(query)
        logger.info(f"Routed query to task={task} (source={source}) | query={query[:60]}")

        if task == TASK_CHITCHAT:
            async with aclosing(self.generator.generate_stream(
                query, [], history=history, task=TASK_CHITCHAT
            )) as events:
                async for event in events:
                    yield event
            return

        if nodes is None:
            with span("retrieve", query=query[:120], task=task):
                nodes = self.retriever.retrieve(query, session_id=session_id, task=task)

        answer_parts: List[str] = []
        async with aclosing(self.generator.generate_stream(
            query, nodes, history=history, task=task, safety=safety
        )) as events:
            async for event in events:
                if event.kind == "answer":
                    answer_parts.append(event.text)
                yield event

        full_answer = "".join(answer_parts)
        if self.config.disclaimer_text and full_answer.strip():
            yield StreamEvent("answer", f"\n\n---\n\n{self.config.disclaimer_text}")

    def build_or_load_vectorstore(self, nodes: List = None):
        if nodes:
            self.retriever.add_nodes(nodes)
        else:
            self.retriever.load_index()

    def has_index(self) -> bool:
        """True if the Qdrant collection exists and contains points."""
        try:
            info = self.retriever.client.get_collection(self.config.collection_name)
            return info.points_count > 0
        except Exception:
            return False

    def has_index_for_thread(self, thread_id: str) -> bool:
        """True if the collection contains any points tagged with this thread_id."""
        if not thread_id:
            return self.has_index()
        try:
            from qdrant_client import models as qm
            count = self.retriever.client.count(
                collection_name=self.config.collection_name,
                count_filter=qm.Filter(
                    must=[
                        qm.FieldCondition(
                            key="thread_id", match=qm.MatchValue(value=thread_id)
                        )
                    ]
                ),
                exact=True,
            ).count
            return count > 0
        except Exception:
            return self.has_index()

    def index_stats(self) -> Optional[Dict[str, Any]]:
        """Collection stats: total points plus section/chunk-type/document breakdowns.

        The extended breakdowns are best-effort; on any failure only the total
        chunk count is returned.
        """
        try:
            info = self.retriever.client.get_collection(self.config.collection_name)
        except Exception:
            return None

        stats: Dict[str, Any] = {"chunks": info.points_count}
        try:
            client = self.retriever.client
            name = self.config.collection_name

            def _count(key: str, value: str) -> int:
                try:
                    return client.count(
                        collection_name=name,
                        count_filter=models.Filter(
                            must=[
                                models.FieldCondition(
                                    key=key, match=models.MatchValue(value=value)
                                )
                            ]
                        ),
                        exact=True,
                    ).count
                except Exception:
                    return 0

            stats["sections"] = {
                st: _count(SECTION_TYPE_KEY, st)
                for st in (
                    SECTION_BODY_CONTENT,
                    SECTION_TAIL_REFERENCE,
                    SECTION_ABSTRACT,
                    SECTION_METHODS,
                    SECTION_RESULTS,
                    SECTION_DIAGNOSIS,
                    SECTION_TREATMENT_DOSAGE,
                    SECTION_LAB_RESULTS,
                    SECTION_DISCLAIMER,
                )
            }
            stats["chunk_types"] = {
                ct: _count(CHUNK_TYPE_KEY, ct)
                for ct in (CHUNK_TYPE_TEXT, CHUNK_TYPE_TABLE)
            }

            documents: Dict[str, Dict[str, Any]] = {}
            offset = None
            for _ in range(10):
                points, offset = client.scroll(
                    collection_name=name,
                    limit=256,
                    offset=offset,
                    with_payload=models.PayloadSelectorInclude(
                        fields=["doc_id", "document_name", "doc_type"]
                    ),
                    with_vectors=False,
                )
                for p in points:
                    payload = getattr(p, "payload", None) or {}
                    doc_id = payload.get("doc_id") or "unknown"
                    entry = documents.setdefault(
                        doc_id,
                        {
                            "name": payload.get("document_name") or doc_id,
                            "doc_type": payload.get("doc_type") or "unknown",
                            "chunks": 0,
                        },
                    )
                    entry["chunks"] += 1
                if offset is None or not points:
                    break
            stats["documents"] = documents
        except Exception as e:
            logger.debug(f"Extended index stats unavailable: {e}")
        return stats

    def load_existing_index(self) -> None:
        """Attach to a pre-populated Qdrant collection (e.g. after index_pdfs.py)."""
        self.retriever.load_index()
        self._warn_vector_size_mismatch()

    def _warn_vector_size_mismatch(self) -> None:
        """Warn when the collection stores vectors of a different length than
        the configured embedding model produces (a silent retrieval breaker)."""
        try:
            expected = self.retriever.expected_vector_size()
            if expected is None:
                return
            info = self.retriever.client.get_collection(self.config.collection_name)
            vectors = getattr(getattr(getattr(info, "config", None), "params", None), "vectors", None)
            if vectors is None:
                return
            actual = getattr(vectors, "size", None)
            if actual is None or actual == expected:
                return
            logger.warning(
                f"Qdrant collection '{self.config.collection_name}' stores {actual}-dimension "
                f"vectors, but embedding model '{self.config.embedding_model}' produces {expected}. "
                f"Retrieval will fail until the collection is rebuilt with matching dimensions."
            )
        except Exception as e:
            logger.debug(f"Vector-size check skipped: {e}")
