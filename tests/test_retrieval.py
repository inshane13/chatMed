"""Tests for hybrid/dense retrieval fallback, reranking fallback, and caching."""

import pytest

import rag
import rag.retriever
from rag_engine import TASK_QA, TASK_SUMMARIZE, RAGConfig, Retriever
from tests.conftest import FakeIndex, make_node


class _CollectionInfo:
    def __init__(self, points_count):
        self.points_count = points_count


class _StubClient:
    def __init__(self, points_count=None):
        self._points = points_count

    def get_collection(self, name):
        if self._points is None:
            raise RuntimeError("qdrant down")
        return _CollectionInfo(self._points)


def _hybrid_fallback_retriever(config, dense_result):
    r = Retriever(config)
    r.index = FakeIndex()
    r.index.hybrid_error = RuntimeError("hybrid down")
    r.index.dense_result = dense_result
    r.reranker = None
    return r


def test_hybrid_falls_back_to_dense(config):
    nodes = [make_node("one"), make_node("two")]
    r = _hybrid_fallback_retriever(config, nodes)

    result = r._retrieve("query", similarity_top_k=5)

    assert result == nodes
    assert r.index.calls == ["hybrid", "default"]


def test_dense_failure_returns_empty(config):
    r = _hybrid_fallback_retriever(config, [])
    r.index.dense_error = RuntimeError("dense down")

    assert r._retrieve("query") == []
    assert r.index.calls == ["hybrid", "default"]


def test_rerank_none_uses_raw_scores(config):
    r = Retriever(config)
    r.reranker = None
    candidates = [make_node(str(i)) for i in range(5)]

    result = r._rerank("query", candidates)

    assert len(result) == config.final_k


def test_rerank_failure_falls_back_to_raw_scores(retriever):
    class BoomReranker:
        def postprocess_nodes(self, nodes, query_str=None):
            raise RuntimeError("reranker down")

    retriever.reranker = BoomReranker()
    candidates = [make_node(str(i)) for i in range(5)]

    result = retriever._rerank("query", candidates)

    assert len(result) == retriever.config.final_k


def test_retrieve_caches_per_session(retriever):
    nodes = [make_node("hello world")]
    retriever.index.hybrid_result = nodes
    retriever.index.dense_result = nodes

    first = retriever.retrieve("hello", session_id="s1")
    calls_after_first = len(retriever.index.calls)

    second = retriever.retrieve("hello", session_id="s1")
    assert second == first
    assert len(retriever.index.calls) == calls_after_first, "expected cache hit"

    retriever.retrieve("hello", session_id="s2")
    assert len(retriever.index.calls) > calls_after_first, "different session must re-retrieve"


def test_retrieve_lru_eviction():
    config = RAGConfig(initial_k=10, final_k=3, cache_maxsize=2)
    r = Retriever(config)
    r.index = FakeIndex()
    r.index.hybrid_result = [make_node("x")]
    r.index.dense_result = [make_node("x")]
    r.reranker = None

    r.retrieve("q1", session_id="a")
    r.retrieve("q2", session_id="b")
    calls_after_two = len(r.index.calls)

    r.retrieve("q3", session_id="c")
    assert len(r.index.calls) > calls_after_two

    calls_after_three = len(r.index.calls)
    r.retrieve("q1", session_id="a")
    assert len(r.index.calls) > calls_after_three, "evicted entry must be re-fetched"


def test_retrieve_pipeline_passes_tail_filter(retriever):
    retriever.index.hybrid_result = [make_node("body")]
    retriever.index.dense_result = [make_node("body")]

    retriever.retrieve("q", session_id="s1")

    assert retriever.index.calls[0] == "hybrid"
    filters = retriever.index.kwargs_calls[0].get("filters")
    assert filters is not None, "tail_reference exclusion filter must be applied"


def test_retrieve_whole_document_when_single_small_doc(config):
    r = Retriever(config)
    r.index = FakeIndex()
    r.reranker = None
    r.client = _StubClient(points_count=2)
    nodes = [make_node("one", page=1, chunk=0), make_node("two", page=2, chunk=1)]
    r._ingested["doc1"] = nodes

    result = r.retrieve("question", session_id="s")

    assert result == nodes
    assert r.index.calls == [], "whole-doc path must not touch the vector index"


def test_whole_doc_excludes_tail_references(config):
    r = Retriever(config)
    r.index = FakeIndex()
    r.reranker = None
    r.client = _StubClient(points_count=2)
    nodes = [
        make_node("body text", page=1, chunk=0),
        make_node("bibliography entry", page=2, chunk=1, section="tail_reference"),
    ]
    r._ingested["doc1"] = nodes

    result = r.retrieve("question", session_id="s")

    assert [n.text for n in result] == ["body text"]


def test_retrieve_falls_back_when_collection_has_other_docs(config):
    r = Retriever(config)
    r.index = FakeIndex()
    r.reranker = None
    r.client = _StubClient(points_count=99)
    r._ingested["doc1"] = [make_node("a")]
    r.index.hybrid_result = [make_node("hit")]
    r.index.dense_result = [make_node("hit")]

    result = r.retrieve("q", session_id="s")

    assert [n.text for n in result] == ["hit"]
    assert r.index.calls == ["hybrid"]


def test_retrieve_falls_back_when_collection_check_errors(config):
    r = Retriever(config)
    r.index = FakeIndex()
    r.reranker = None
    r.client = _StubClient(points_count=None)
    r._ingested["doc1"] = [make_node("a")]
    r.index.hybrid_result = [make_node("hit")]
    r.index.dense_result = [make_node("hit")]

    result = r.retrieve("q", session_id="s")

    assert [n.text for n in result] == ["hit"]


def test_retrieve_falls_back_when_whole_doc_exceeds_budget(config):
    r = Retriever(config)
    r.index = FakeIndex()
    r.reranker = None
    r._ingested["doc1"] = [make_node("x" * 200000)]
    r.index.hybrid_result = [make_node("hit")]
    r.index.dense_result = [make_node("hit")]

    result = r.retrieve("q", session_id="s")

    assert [n.text for n in result] == ["hit"]


def test_retrieve_falls_back_when_multiple_docs_ingested(config):
    r = Retriever(config)
    r.index = FakeIndex()
    r.reranker = None
    r._ingested["doc1"] = [make_node("a")]
    r._ingested["doc2"] = [make_node("b")]
    r.index.hybrid_result = [make_node("hit")]
    r.index.dense_result = [make_node("hit")]

    result = r.retrieve("q", session_id="s")

    assert [n.text for n in result] == ["hit"]


def test_whole_doc_char_budget_derived_from_context(config):
    r = Retriever(config)
    assert r.config.whole_doc_char_budget is None
    assert r._whole_doc_char_budget() == int((config.num_ctx - config.num_predict - 1024) * 3.5)


def test_add_nodes_builds_index_when_none_exists(config):
    r = Retriever(config)
    r.reranker = None
    assert r.index is None

    r.add_nodes([make_node("hello")])

    assert r.index is not None


def test_add_nodes_inserts_into_existing_index(config):
    r = Retriever(config)
    r.reranker = None
    inserted = []

    class ExistingIndex:
        def insert_nodes(self, nodes):
            inserted.append(len(nodes))

    r.index = ExistingIndex()

    r.add_nodes([make_node("a"), make_node("b")])

    assert inserted == [2]


def test_add_nodes_rejects_empty(config):
    r = Retriever(config)
    r.reranker = None

    with pytest.raises(ValueError):
        r.add_nodes([])


def test_retrieve_cache_key_includes_task(retriever):
    nodes = [make_node("hit")]
    retriever.index.hybrid_result = nodes
    retriever.index.dense_result = nodes

    retriever.retrieve("q", session_id="s", task=TASK_QA)
    calls_after_first = len(retriever.index.calls)

    retriever.retrieve("q", session_id="s", task=TASK_QA)
    assert len(retriever.index.calls) == calls_after_first, "same (session, task, query) must hit cache"

    retriever.retrieve("q", session_id="s", task=TASK_SUMMARIZE)
    assert len(retriever.index.calls) > calls_after_first, "different task must re-retrieve"


def test_summarize_uses_full_document_context(config):
    r = Retriever(config)
    r.index = FakeIndex()
    r.reranker = None
    r.client = _StubClient(points_count=3)
    nodes = [make_node(f"part {i}", page=i + 1, chunk=i) for i in range(3)]
    r._ingested["doc1"] = nodes

    result = r.retrieve("summarize this document", session_id="s", task=TASK_SUMMARIZE)

    assert [n.text for n in result] == ["part 0", "part 1", "part 2"]
    assert r.index.calls == [], "full-document summary must bypass vector search"


def test_summarize_falls_back_to_retrieval_when_document_too_large(config):
    r = Retriever(config)
    r.index = FakeIndex()
    r.reranker = None
    r.client = _StubClient(points_count=99)  # collection check fails anyway
    r._ingested["doc1"] = [make_node("x" * 200000)]
    hit = make_node("hit")
    r.index.hybrid_result = [hit]
    r.index.dense_result = [hit]

    result = r.retrieve("summarize", session_id="s", task=TASK_SUMMARIZE)

    assert [n.text for n in result] == ["hit"]
    top_k = r.index.kwargs_calls[0].get("similarity_top_k")
    assert top_k == config.summarize_top_k, "summarize fallback must fetch more candidates"


# --- Self-healing add_nodes when the Qdrant collection vanished ---------------

class _BrokenInsertIndex:
    def insert_nodes(self, nodes):
        raise RuntimeError("Unexpected Response: 404 Collection doesn't exist!")


class _RecordingVectorStoreIndex:
    instances = []

    def __init__(self, nodes=None, storage_context=None):
        self.nodes = list(nodes or [])
        _RecordingVectorStoreIndex.instances.append(self)


class _CollectionStateClient:
    """Stub whose collection_exists() answers from a flag."""

    def __init__(self, exists=True, error=None):
        self.exists = exists
        self.error = error

    def collection_exists(self, name):
        if self.error is not None:
            raise self.error
        return self.exists


def test_add_nodes_rebuilds_when_collection_vanished(config, monkeypatch):
    r = Retriever(config)
    r.reranker = None
    r.index = _BrokenInsertIndex()
    r.client = _CollectionStateClient(exists=False)
    nodes = [make_node("fresh doc")]

    _RecordingVectorStoreIndex.instances = []
    monkeypatch.setattr(rag.retriever, "VectorStoreIndex", _RecordingVectorStoreIndex)

    r.add_nodes(nodes)  # must not raise

    assert len(_RecordingVectorStoreIndex.instances) == 1
    rebuilt = _RecordingVectorStoreIndex.instances[0]
    assert [n.text for n in rebuilt.nodes] == ["fresh doc"]
    assert r.index is rebuilt


def test_add_nodes_raises_when_insert_fails_but_collection_exists(config):
    r = Retriever(config)
    r.reranker = None
    r.index = _BrokenInsertIndex()
    r.client = _CollectionStateClient(exists=True)

    with pytest.raises(RuntimeError, match="404"):
        r.add_nodes([make_node("x")])


def test_add_nodes_raises_when_existence_check_fails(config):
    r = Retriever(config)
    r.reranker = None
    r.index = _BrokenInsertIndex()
    r.client = _CollectionStateClient(error=RuntimeError("qdrant down"))

    with pytest.raises(RuntimeError, match="404"):
        r.add_nodes([make_node("x")])
