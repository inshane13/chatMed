"""ACL sharing: store roundtrip + two-phase retrieval merge."""

import pytest

from rag_engine import Retriever
from store import Store
from tests.conftest import FakeIndex, _FakeRetriever, make_node

# -- store -------------------------------------------------------------------

@pytest.fixture
def store():
    return Store(":memory:")


def test_grant_and_list(store):
    assert store.granted_doc_ids("bob") == []
    assert store.grant_access("doc1", "bob", granted_by="alice")
    # Idempotent re-grant.
    store.grant_access("doc1", "bob", granted_by="alice")
    assert store.granted_doc_ids("bob") == ["doc1"]
    assert store.list_grants("doc1") == ["bob"]


def test_revoke(store):
    store.grant_access("doc1", "bob")
    assert store.revoke_access("doc1", "bob")
    assert store.granted_doc_ids("bob") == []
    # Revoking again is a harmless no-op write.
    assert store.revoke_access("doc1", "bob")


def test_grants_are_scoped_per_user(store):
    store.grant_access("doc1", "bob")
    store.grant_access("doc2", "carol")
    assert store.granted_doc_ids("bob") == ["doc1"]
    assert store.granted_doc_ids("carol") == ["doc2"]


# -- retrieval merge ---------------------------------------------------------

class QueuedIndex(FakeIndex):
    """FakeIndex returning a queued result list per as_retriever call."""

    def __init__(self, results):
        super().__init__()
        self.results = list(results)

    def as_retriever(self, **kwargs):
        self.calls.append(kwargs.get("vector_store_query_mode"))
        self.kwargs_calls.append(kwargs)
        result = self.results.pop(0) if self.results else []
        return _FakeRetriever("hybrid", result)


@pytest.fixture
def retriever(config):
    r = Retriever(config)  # final_k=3, initial_k=10
    r.reranker = None
    return r


def test_merge_includes_shared_hits(config, retriever):
    own = make_node("own doc hit", doc="own-doc", page=1, chunk=0)
    shared = make_node("shared doc hit", doc="shared-doc", page=2, chunk=0)
    retriever.index = QueuedIndex([[own], [shared]])

    nodes = retriever.retrieve(
        "query", session_id="s", task="qa", owner_id="alice",
        extra_doc_ids=["shared-doc"],
    )
    texts = [n.text for n in nodes]
    assert "own doc hit" in texts
    assert "shared doc hit" in texts
    assert len(retriever.index.calls) == 2  # two-phase: own search + grant search

    # Second (grant) pass must filter on doc_id IN, not owner_id.
    grant_filters = retriever.index.kwargs_calls[1]["filters"]
    grant_keys = [f.key for f in grant_filters.filters]
    assert "doc_id" in grant_keys
    assert all(f.key != "owner_id" for f in grant_filters.filters)


def test_no_extra_docs_single_search(config, retriever):
    own = [make_node(f"hit {i}", doc="d", page=i + 1, chunk=0) for i in range(4)]
    retriever.index = QueuedIndex([own])
    nodes = retriever.retrieve("query", session_id="s", owner_id="alice")
    assert len(nodes) == config.final_k
    assert len(retriever.index.calls) == 1


def test_duplicate_nodes_deduped(config, retriever):
    dup = make_node("same node both passes", doc="d", page=1, chunk=0)
    other = make_node("other", doc="d", page=2, chunk=0)
    retriever.index = QueuedIndex([[dup, other], [dup]])
    nodes = retriever.retrieve(
        "query", session_id="s", owner_id="alice", extra_doc_ids=["d"]
    )
    texts = [n.text for n in nodes]
    assert texts.count("same node both passes") == 1
    assert "other" in texts


def test_grant_cache_key_isolates_results(config, retriever):
    own_only = [make_node("own only", doc="d1", page=1, chunk=0)]
    merged = [make_node("with share", doc="d1", page=1, chunk=0)]
    retriever.index = QueuedIndex([list(merged), [make_node("extra", doc="d2")], own_only])

    first = retriever.retrieve("q", session_id="s", owner_id="alice", extra_doc_ids=["d2"])
    second = retriever.retrieve("q", session_id="s", owner_id="alice")
    third = retriever.retrieve("q", session_id="s", owner_id="alice", extra_doc_ids=["d2"])

    assert "with share" in [n.text for n in first]
    # No grants -> different cache key -> fresh single-pass search.
    assert "own only" in [n.text for n in second]
    # Grants cached separately; revoke takes effect via key change.
    assert "with share" in [n.text for n in third]


def test_whole_doc_shortcut_disabled_with_grants(config, retriever):
    retriever._ingested["d1"] = [make_node("whole doc body text here", doc="d1")]
    retriever._doc_owners["d1"] = "alice"
    retriever.index = QueuedIndex([
        [],
        [make_node("granted hit", doc="d2", page=1, chunk=0)],
    ])
    nodes = retriever.retrieve(
        "q", session_id="s", owner_id="alice", extra_doc_ids=["d2"]
    )
    assert [n.text for n in nodes] == ["granted hit"]
