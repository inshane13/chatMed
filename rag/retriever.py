"""Hybrid retrieval: Qdrant search, reranking, whole-doc shortcuts, ACL merge."""

import os
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.postprocessor.flashrank_rerank import FlashRankRerank
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from observability import get_logger, retrieval_errors_total, span
from rag.config import RAGConfig
from rag.constants import (
    CHUNK_TYPE_KEY,
    DELETED_KEY,
    HAS_THREAD_ID_KEY,
    OWNER_ID_KEY,
    SECTION_TAIL_REFERENCE,
    SECTION_TYPE_KEY,
    SHARED_OWNER_ID,
    TASK_QA,
    TASK_SUMMARIZE,
    THREAD_ID_KEY,
)
from rag.embeddings import embed_model_for

logger = get_logger('rag.retriever')



def top_retrieval_score(nodes: List) -> Optional[float]:
    """Highest rerank/similarity score among retrieved nodes.

    Returns ``None`` when no node carries a numeric score (or the list is
    empty), so callers can distinguish "nothing to judge" from a real score.
    Used by the abstention gate: when FlashRank is active these are rerank
    scores on a stable 0..1-ish scale; raw vector scores use a different
    scale and should not be thresholded against ``abstention_score``.
    """
    scores = [
        n.score
        for n in nodes or []
        if getattr(n, "score", None) is not None
        and isinstance(n.score, (int, float))
    ]
    return max(scores) if scores else None


def is_low_confidence(
    nodes: List,
    abstention_score: Optional[float],
    reranker_active: bool,
) -> bool:
    """Single definition of the score-based abstention rule.

    Shared by the chat app (withholding weakly-grounded answers) and the eval
    harness (scoring abstention correctness). Only FlashRank scores are
    thresholded - raw vector scores from a missing reranker live on a
    different scale and would produce false abstentions. Empty ``nodes`` is
    NOT an abstention here: callers give zero-hit turns their own distinct
    treatment.
    """
    if abstention_score is None or not reranker_active or not nodes:
        return False
    top = top_retrieval_score(nodes)
    return top is not None and top < abstention_score


class Retriever:
    """LlamaIndex retriever with hybrid search, reranking, whole-doc context, and per-session caching."""

    def __init__(
        self,
        config: RAGConfig,
        client: Optional[QdrantClient] = None,
        embed_model: Optional[Any] = None,
        reranker: Optional[FlashRankRerank] = None,
    ):
        self.config = config
        self._cache_lock = threading.Lock()
        self._cache: "OrderedDict" = OrderedDict()

        self.client = client or QdrantClient(
            url=config.qdrant_url,
            api_key=config.qdrant_api_key,
            timeout=config.request_timeout,
        )

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=config.collection_name,
            enable_hybrid=True,
        )
        self.embed_model = embed_model or embed_model_for(config)

        if reranker is not None:
            self.reranker = reranker
        else:
            self.reranker = self._build_reranker(config)

        self.index = None
        # In-process node batches keyed by doc_id, used to serve whole-document
        # context when the collection contains exactly one small document.
        self._ingested: Dict[str, List] = {}
        self._ingested_ids: Dict[str, set] = {}
        # doc_id -> owner_id for in-process documents, so whole-document and
        # summarize shortcuts can never leak another requester's content.
        self._doc_owners: Dict[str, str] = {}
        # doc_ids soft-deleted at runtime; their in-process shortcuts (whole-doc
        # / summarize) must stop serving them until restored.
        self._deleted_doc_ids: set = set()
        logger.info(f"Retriever initialized with {config.embedding_model} embeddings (hybrid search enabled)")

    @staticmethod
    def _build_reranker(config: RAGConfig):
        """Initialise FlashRank, preferring an explicit cache_dir when supported."""
        cache_dir = os.getenv("FLASHRANK_CACHE_DIR") or "/home/chainlit/.cache/huggingface/flashrank"
        try:
            try:
                return FlashRankRerank(
                    top_n=config.final_k, model=config.reranker_model, cache_dir=cache_dir
                )
            except TypeError:
                logger.warning(
                    "FlashRankRerank does not accept cache_dir, using its default cache location"
                )
                return FlashRankRerank(top_n=config.final_k, model=config.reranker_model)
        except Exception as e:
            logger.warning(f"Failed to initialize FlashRank: {e}")
            return None

    def _ensure_payload_index(self) -> None:
        """Create payload indexes used by metadata filtering and admin stats."""
        indexes = {
            SECTION_TYPE_KEY: models.PayloadSchemaType.KEYWORD,
            CHUNK_TYPE_KEY: models.PayloadSchemaType.KEYWORD,
            "doc_id": models.PayloadSchemaType.KEYWORD,
            "page_number": models.PayloadSchemaType.INTEGER,
            OWNER_ID_KEY: models.PayloadSchemaType.KEYWORD,
            THREAD_ID_KEY: models.PayloadSchemaType.KEYWORD,
            HAS_THREAD_ID_KEY: models.PayloadSchemaType.BOOL,
        }
        for field_name, schema in indexes.items():
            try:
                self.client.create_payload_index(
                    collection_name=self.config.collection_name,
                    field_name=field_name,
                    field_schema=schema,
                )
            except Exception as e:
                logger.info(f"Payload index '{field_name}' creation passed (likely already exists): {e}")

    def expected_vector_size(self) -> Optional[int]:
        """Embed a probe text to determine the current embedding dimension."""
        try:
            vector = self.embed_model.get_text_embedding("probe")
            return len(vector) if vector is not None else None
        except Exception:
            return None

    def _record_nodes(self, nodes: List) -> None:
        """Track ingested nodes per doc_id (deduped by node_id) for whole-doc context."""
        for node in nodes:
            doc_id = node.metadata.get("doc_id")
            if not doc_id:
                continue
            seen_ids = self._ingested_ids.setdefault(doc_id, set())
            if node.node_id in seen_ids:
                continue
            seen_ids.add(node.node_id)
            self._ingested.setdefault(doc_id, []).append(node)
            self._doc_owners.setdefault(
                doc_id, node.metadata.get(OWNER_ID_KEY) or SHARED_OWNER_ID
            )

    def build_index(self, nodes: List) -> None:
        if not nodes:
            raise ValueError("Cannot build index: no nodes provided")
        logger.info(f"Building index with {len(nodes)} nodes")
        self._record_nodes(nodes)
        storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        self.index = VectorStoreIndex(nodes=nodes, storage_context=storage_context)
        self._ensure_payload_index()
        self._clear_cache()
        logger.info("Index built successfully")

    def load_index(self) -> None:
        logger.info(f"Loading existing index from collection: {self.config.collection_name}")
        self.index = VectorStoreIndex.from_vector_store(vector_store=self.vector_store)
        self._ensure_payload_index()
        self._clear_cache()
        logger.info("Index loaded successfully")

    def add_nodes(self, nodes: List) -> None:
        """Insert nodes into the index, building it first if needed.

        Builds a fresh index when none exists; otherwise inserts incrementally
        so previously indexed documents remain searchable. If the backing
        Qdrant collection vanished while an in-memory index was attached
        (e.g. the volume was recreated), the incremental write fails with a
        404 - in that case the index is rebuilt from scratch so uploads
        recover instead of surfacing the raw error.
        """
        if not nodes:
            raise ValueError("Cannot index: no nodes provided")
        if self.index is None:
            self.build_index(nodes)
            return
        self._record_nodes(nodes)
        try:
            self.index.insert_nodes(nodes)
        except Exception as e:
            if not self._collection_missing():
                raise
            logger.warning(
                f"Incremental insert failed and collection "
                f"'{self.config.collection_name}' no longer exists ({e}); "
                f"rebuilding the index from {len(nodes)} node(s)"
            )
            # The vector store cached collection_exists() at construction;
            # clear it or the rebuild's writes will skip creation and 404.
            self._reset_collection_cache()
            self.index = None
            self.build_index(nodes)
            return
        self._ensure_payload_index()
        self._clear_cache()
        logger.info(f"Inserted {len(nodes)} nodes into existing index")

    def _collection_missing(self) -> bool:
        """True only when Qdrant reports the configured collection absent."""
        try:
            return not self.client.collection_exists(self.config.collection_name)
        except Exception as e:
            # Cannot verify (Qdrant down etc.): treat as a real failure.
            logger.warning(f"Collection existence check failed: {e}")
            return False

    def _reset_collection_cache(self) -> None:
        """Invalidate QdrantVectorStore's construction-time existence snapshot.

        LlamaIndex checks whether the collection exists once when the vector
        store is built. If the backing data disappears afterwards (volume
        recreated under a live app), that cached True makes every write skip
        collection creation and fail with 404s. Flipping the flag lets the
        library recreate the collection - with the correct dense+sparse
        hybrid config - on the next write. Best-effort by design: ingestion
        must never crash inside the recovery path itself.
        """
        try:
            if getattr(self.vector_store, "_collection_initialized", False):
                self.vector_store._collection_initialized = False
                logger.warning(
                    "Reset stale Qdrant collection cache; "
                    "collection will be recreated on next write"
                )
        except Exception as e:
            logger.debug(f"Collection cache reset skipped ({e})")

    def set_doc_deleted(self, doc_id: str, deleted: bool) -> bool:
        """Stamp (or clear) the soft-delete flag on a document's points.

        Uses a payload merge so the change is invisible to retrieval until the
        flag is set; restoring clears it, bringing the vectors back without any
        re-embedding. In-process whole-document / summarize shortcuts are
        updated in lockstep so they never serve a deleted document.
        """
        try:
            self.client.set_payload(
                collection_name=self.config.collection_name,
                payload={DELETED_KEY: bool(deleted)},
                points=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchValue(value=doc_id),
                            )
                        ]
                    ),
                ),
            )
        except Exception as e:
            logger.warning(f"Could not {'' if deleted else 'un'}mark doc_id={doc_id}: {e}")
            return False
        if deleted:
            self._deleted_doc_ids.add(doc_id)
        else:
            self._deleted_doc_ids.discard(doc_id)
        self._clear_cache()
        logger.info(f"Marked doc_id={doc_id} deleted={deleted}")
        return True

    def delete_doc(self, doc_id: str) -> bool:
        """Delete every point belonging to ``doc_id`` (filter-based). Best-effort."""
        try:
            self.client.delete(
                collection_name=self.config.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchValue(value=doc_id),
                            )
                        ]
                    ),
                ),
            )
            logger.info(f"Deleted existing points for doc_id={doc_id}")
            return True
        except Exception as e:
            logger.warning(f"Could not delete points for doc_id={doc_id}: {e}")
            return False

    def _retrieve(
        self,
        query: str,
        filters: Optional[MetadataFilters] = None,
        similarity_top_k: Optional[int] = None,
    ) -> List:
        with span("retrieve_hybrid", query=query[:120]):
            return self._retrieve_impl(query, filters=filters, similarity_top_k=similarity_top_k)

    def _retrieve_impl(
        self,
        query: str,
        filters: Optional[MetadataFilters] = None,
        similarity_top_k: Optional[int] = None,
    ) -> List:
        top_k = similarity_top_k or self.config.initial_k
        nodes = self._search_hybrid(query, filters, top_k)
        if nodes is not None:
            return nodes
        return self._search_dense(query, filters, top_k)

    def _search_hybrid(self, query: str, filters, top_k: int) -> Optional[List]:
        try:
            retriever = self.index.as_retriever(
                vector_store_query_mode=VectorStoreQueryMode.HYBRID,
                similarity_top_k=top_k,
                sparse_top_k=top_k,
                hybrid_top_k=top_k,
                alpha=self.config.hybrid_alpha,
                filters=filters,
            )
            nodes = retriever.retrieve(query)
            logger.info(f"Hybrid retrieval returned {len(nodes)} candidates (alpha={self.config.hybrid_alpha})")
            return nodes
        except Exception as e:
            retrieval_errors_total.labels(stage="hybrid").inc()
            logger.warning(f"Hybrid retrieval failed ({e}), falling back to dense search")
            return None

    def _search_dense(self, query: str, filters, top_k: int) -> List:
        try:
            retriever = self.index.as_retriever(
                vector_store_query_mode=VectorStoreQueryMode.DEFAULT,
                similarity_top_k=top_k,
                filters=filters,
            )
            nodes = retriever.retrieve(query)
            logger.info(f"Dense retrieval returned {len(nodes)} candidates")
            return nodes
        except Exception as e:
            retrieval_errors_total.labels(stage="dense").inc()
            logger.error(f"Dense retrieval also failed: {e}")
            return []

    def _rerank(self, query: str, candidates: List) -> List:
        with span("rerank", query=query[:120]):
            return self._rerank_impl(query, candidates)

    def _rerank_impl(self, query: str, candidates: List) -> List:
        if not candidates:
            return []
        if self.reranker is None:
            return candidates[: self.config.final_k]

        try:
            logger.info(f"Applying FlashRank reranking to {len(candidates)} candidates")
            ranked = self.reranker.postprocess_nodes(candidates, query_str=query)
            if self.config.min_rerank_score is not None:
                ranked = [
                    n
                    for n in ranked
                    if getattr(n, "score", None) is None
                    or n.score >= self.config.min_rerank_score
                ]
            return ranked[: self.config.final_k]
        except Exception as e:
            logger.warning(f"FlashRank reranking failed ({e}), using raw vector distance scores")
            return candidates[: self.config.final_k]

    @staticmethod
    def _sort_by_document_order(nodes: List) -> List:
        """Preserve original document flow for the generator and citations."""
        return sorted(
            nodes,
            key=lambda n: (
                n.metadata.get("page_number", 9999),
                n.metadata.get("chunk_index", 9999),
            ),
        )

    def _clear_cache(self) -> None:
        """Drop cached retrievals; they may be stale after index changes."""
        with self._cache_lock:
            self._cache.clear()

    def _retrieval_filters(
        self,
        owner_id: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        thread_id: Optional[str] = None,
    ) -> MetadataFilters:
        """Mandatory search pre-filter: exclude tail references, and scope hits
        either to an ACL grant list (``doc_ids`` - explicit shares) or to the
        requester's documents plus the shared corpus. When ``thread_id`` is
        provided, results are restricted to that chat session's uploads.
        Without a thread_id, legacy unscoped points and the shared corpus are
        included. This is the authorization boundary - it applies to every
        vector-search path (hybrid and dense fallback alike)."""
        filters = [
            MetadataFilter(
                key=SECTION_TYPE_KEY,
                value=SECTION_TAIL_REFERENCE,
                operator=FilterOperator.NE,
            ),
            # Soft-deleted documents keep their vectors but must never surface
            # in answers until they are restored.
            MetadataFilter(
                key=DELETED_KEY,
                value=True,
                operator=FilterOperator.NE,
            ),
        ]
        if thread_id:
            # Exact match: only this thread's uploads.
            filters.append(
                MetadataFilter(
                    key=THREAD_ID_KEY,
                    value=thread_id,
                    operator=FilterOperator.EQ,
                )
            )
        else:
            # No thread context: include legacy unscoped points + shared corpus.
            # has_thread_id=False covers points stamped without a thread and
            # legacy points created before thread scoping was introduced.
            filters.append(
                MetadataFilter(
                    key=HAS_THREAD_ID_KEY,
                    value=False,
                    operator=FilterOperator.EQ,
                )
            )
        if doc_ids:
            filters.append(
                MetadataFilter(
                    key="doc_id",
                    value=list(doc_ids),
                    operator=FilterOperator.IN,
                )
            )
        elif owner_id:
            filters.append(
                MetadataFilter(
                    key=OWNER_ID_KEY,
                    value=[owner_id, SHARED_OWNER_ID],
                    operator=FilterOperator.IN,
                )
            )
        return MetadataFilters(filters=filters)

    def _owner_allows(self, doc_id: str, owner_id: Optional[str]) -> bool:
        """True when doc_id may be served wholesale to this requester.

        Unscoped callers (tests / legacy programmatic use) see everything;
        scoped callers see their own documents plus the shared corpus.
        """
        if owner_id is None:
            return True
        return self._doc_owners.get(doc_id, SHARED_OWNER_ID) in (owner_id, SHARED_OWNER_ID)

    def retrieve(
        self,
        query: str,
        session_id: Optional[str] = None,
        task: str = TASK_QA,
        owner_id: Optional[str] = None,
        extra_doc_ids: Optional[List[str]] = None,
        thread_id: Optional[str] = None,
    ) -> List:
        """Retrieve nodes for a query, caching results per (session, task, owner).

        Repeated (session_id, task, owner_id, query) pairs skip embedding +
        vector search; different tasks over the same query intentionally get
        separate entries because candidate counts differ per task. Owner is
        part of the key so one requester can never be served another's cached
        hits. ``extra_doc_ids`` (explicit ACL shares) are part of the key too,
        so revoking a grant takes effect on the next query. ``thread_id``
        scopes retrieval to a specific chat session's uploads.
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() or load_index() first.")

        session_id = session_id or "default"
        grants_key = tuple(sorted(extra_doc_ids)) if extra_doc_ids else ()
        cache_key = (session_id, task, owner_id or "*", grants_key, thread_id or "*", query)

        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                logger.info(f"Retrieval cache hit | session={session_id} task={task} query={query[:80]}")
                return cached
            if len(self._cache) >= self.config.cache_maxsize:
                self._cache.popitem(last=False)

        result = self._retrieve_pipeline(
            query, task, owner_id=owner_id, extra_doc_ids=extra_doc_ids, thread_id=thread_id
        )

        # Double-checked locking: prefer an entry a concurrent caller may have
        # inserted while we were computing, then promote it as most-recent.
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached
            self._cache[cache_key] = result
            self._cache.move_to_end(cache_key)

        return result

    def _retrieve_pipeline(
        self,
        query: str,
        task: str = TASK_QA,
        owner_id: Optional[str] = None,
        extra_doc_ids: Optional[List[str]] = None,
        thread_id: Optional[str] = None,
    ) -> List:
        filters = self._retrieval_filters(owner_id, thread_id=thread_id)

        if task == TASK_SUMMARIZE:
            # Whole-document shortcuts stay owner-scoped; explicit ACL shares
            # participate in the vector-search path only.
            full_doc = self._summarize_candidates(owner_id)
            if full_doc is not None:
                return full_doc
            candidates = self._retrieve(
                query, filters=filters, similarity_top_k=self.config.summarize_top_k
            )
            final = self._sort_by_document_order(candidates)
            pages = [n.metadata.get("page_number") for n in final]
            logger.info(
                f"Summarize retrieval complete | candidates={len(candidates)} final={len(final)} pages={pages}"
            )
            return final

        whole_doc = self._whole_document_candidates(owner_id)
        if whole_doc is not None and not extra_doc_ids:
            logger.info(
                f"Using whole-document context ({len(whole_doc)} chunks, "
                f"{sum(len(n.text or '') for n in whole_doc)} chars)"
            )
            return whole_doc

        candidates = self._retrieve(query, filters=filters)

        # Two-phase ACL merge: granted documents are searched with a doc_id IN
        # filter (the grant itself is the authorization) and merged into the
        # candidate pool before the single rerank pass. Avoids nested metadata
        # filter support requirements entirely.
        if extra_doc_ids:
            granted_filters = self._retrieval_filters(doc_ids=extra_doc_ids)
            granted_hits = self._retrieve(query, filters=granted_filters)
            if granted_hits:
                seen_ids = {getattr(n, "node_id", id(n)) for n in candidates}
                fresh = [n for n in granted_hits if getattr(n, "node_id", id(n)) not in seen_ids]
                logger.info(
                    f"ACL merge: +{len(fresh)} candidate(s) from {len(extra_doc_ids)} shared document(s)"
                )
                candidates = list(candidates) + fresh

        final = self._rerank(query, candidates)
        final = self._sort_by_document_order(final)

        pages = [n.metadata.get("page_number") for n in final]
        logger.info(
            f"Retrieval complete | candidates={len(candidates)} final={len(final)} pages={pages}"
        )
        return final

    def _summarize_candidates(self, owner_id: Optional[str] = None) -> Optional[List]:
        """Return every tracked body node when they all fit the context budget.

        Used for summarize tasks so the model sees the complete document flow
        instead of sparse matches. Only documents this requester may access
        are considered; falls back to retrieval (``None``) when the combined
        text exceeds the character budget or Qdrant holds documents not
        tracked in-process.
        """
        nodes = [
            n
            for doc_id, bucket in self._ingested.items()
            if self._owner_allows(doc_id, owner_id) and doc_id not in self._deleted_doc_ids
            for n in bucket
            if n.metadata.get(SECTION_TYPE_KEY) != SECTION_TAIL_REFERENCE
        ]
        if not nodes:
            return None
        total_chars = sum(len(n.text or "") for n in nodes)
        budget = self._whole_doc_char_budget()
        if total_chars > budget:
            logger.info(
                f"Full-document summarize skipped: {total_chars} chars exceeds budget {budget}"
            )
            return None
        if not self._collection_matches_ingested():
            return None
        logger.info(
            f"Using full-document context for summary ({len(nodes)} chunks, {total_chars} chars)"
        )
        return self._sort_by_document_order(nodes)

    def _whole_document_candidates(self, owner_id: Optional[str] = None) -> Optional[List]:
        """Return all nodes when the collection is exactly one small document.

        Only triggers when exactly one doc was ingested this process, that doc
        is visible to the requester (own or shared), its body text (tail
        references excluded, matching the hybrid path) fits
        ``_whole_doc_char_budget``, and Qdrant holds no other documents.
        Returns ``None`` otherwise so retrieval falls back to hybrid search.
        """
        if len(self._ingested) != 1:
            return None
        doc_id = next(iter(self._ingested))
        if doc_id in self._deleted_doc_ids:
            logger.info(
                f"Whole-document context skipped: doc {doc_id[:8]} is soft-deleted"
            )
            return None
        if not self._owner_allows(doc_id, owner_id):
            logger.info(
                f"Whole-document context skipped: doc {doc_id[:8]} is not "
                f"visible to requester (owner={self._doc_owners.get(doc_id)})"
            )
            return None
        bucket = self._ingested[doc_id]
        nodes = [
            n
            for n in bucket
            if n.metadata.get(SECTION_TYPE_KEY) != SECTION_TAIL_REFERENCE
        ]
        if not nodes:
            return None
        total_chars = sum(len(n.text or "") for n in nodes)
        budget = self._whole_doc_char_budget()
        if total_chars > budget:
            logger.info(
                f"Whole-document context skipped: {total_chars} chars exceeds budget {budget}"
            )
            return None
        if not self._collection_matches_ingested():
            return None
        return self._sort_by_document_order(nodes)

    def _collection_matches_ingested(self) -> bool:
        """True when Qdrant holds exactly the nodes tracked in-process."""
        expected = sum(len(bucket) for bucket in self._ingested.values())
        try:
            info = self.client.get_collection(self.config.collection_name)
        except Exception as e:
            logger.debug(f"Whole-document collection check failed: {e}")
            return False
        actual = getattr(info, "points_count", None)
        if actual is None or actual != expected:
            logger.info(
                f"Whole-document context skipped: collection has {actual} point(s), "
                f"in-process documents have {expected}"
            )
            return False
        return True

    def _whole_doc_char_budget(self) -> int:
        """Chars of source text that may be sent as whole-document context.

        Derives from the context window (num_ctx) minus reserved output tokens
        (num_predict) and prompt overhead, using a ~3.5 chars/token heuristic.
        """
        if self.config.whole_doc_char_budget is not None:
            return self.config.whole_doc_char_budget
        available = max(self.config.num_ctx - self.config.num_predict - 1024, 0)
        return int(available * 3.5)
