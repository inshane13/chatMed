"""Per-user document isolation tests (Design 4 §20).

The authorization boundary must sit before retrieval: owner-scoped requests
get a mandatory ``owner_id IN {requester, shared}`` pre-search filter, and the
whole-document / summarize shortcuts may only serve documents the requester
is allowed to see.
"""

import types

import pytest

from rag_engine import (
    OWNER_ID_KEY,
    SHARED_OWNER_ID,
    Ingestor,
)
from tests.conftest import make_node

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _FakeResult:
    def __init__(self):
        self.pages = [object()]
        self.document = types.SimpleNamespace(export_to_dict=lambda: {})


class _FakeConverter:
    def convert(self, path):
        return _FakeResult()


class _FakeParser:
    def __init__(self, nodes):
        self._nodes = nodes

    def get_nodes_from_documents(self, documents):
        return self._nodes


def _make_ingestor(config, nodes):
    ingestor = Ingestor(config, converter=_FakeConverter())
    ingestor.node_parser = _FakeParser(nodes)
    return ingestor


def _captured_filters(retriever):
    """Filters kwarg captured on the most recent as_retriever call."""
    return retriever.index.kwargs_calls[-1]["filters"]


def _filter_of(filters, key):
    for f in filters.filters:
        if f.key == key:
            return f
    return None


# ---------------------------------------------------------------------------
# Ingestion stamping
# ---------------------------------------------------------------------------


def test_process_pdf_stamps_shared_owner_by_default(config, tmp_path):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    node = make_node("ALT 72 U/L which is above the listed reference range of 7-56")
    ingestor = _make_ingestor(config, [node])

    result = ingestor.process_pdf(str(pdf))

    assert result[0].metadata[OWNER_ID_KEY] == SHARED_OWNER_ID


def test_process_pdf_stamps_explicit_owner(config, tmp_path):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    node = make_node("Creatinine 0.9 mg/dL within the normal laboratory range given")
    ingestor = _make_ingestor(config, [node])

    result = ingestor.process_pdf(str(pdf), owner_id="google:doc@x.io")

    assert result[0].metadata[OWNER_ID_KEY] == "google:doc@x.io"


# ---------------------------------------------------------------------------
# Retrieval filter (hybrid + dense fallback)
# ---------------------------------------------------------------------------


def test_owner_filter_present_on_hybrid_and_dense(retriever):
    retriever.index.hybrid_result = [make_node("own doc hit", doc="d1")]
    retriever.index.hybrid_error = RuntimeError("no sparse support")
    retriever.index.dense_result = [make_node("dense hit", doc="d1")]

    hybrid_nodes = retriever.retrieve("query one", owner_id="u1")
    dense_nodes = retriever.retrieve("query two", owner_id="u1")

    assert hybrid_nodes and dense_nodes
    # Each retrieve attempts hybrid, fails, falls back to dense -> 2 calls per query.
    assert len(retriever.index.kwargs_calls) == 4
    for kwargs in retriever.index.kwargs_calls:
        filters = kwargs["filters"]
        tail = _filter_of(filters, "section_type")
        assert tail is not None and tail.operator == "ne"
        owner = _filter_of(filters, OWNER_ID_KEY)
        assert owner is not None
        assert owner.operator == "in"
        assert list(owner.value) == ["u1", SHARED_OWNER_ID]


def test_no_filter_without_requester(retriever):
    retriever.index.hybrid_result = [make_node("hit", doc="d1")]

    retriever.retrieve("legacy query")

    filters = _captured_filters(retriever)
    assert _filter_of(filters, OWNER_ID_KEY) is None
    assert _filter_of(filters, "section_type") is not None


# ---------------------------------------------------------------------------
# Whole-document shortcut gating
# ---------------------------------------------------------------------------


@pytest.fixture
def whole_doc_retriever(retriever, monkeypatch):
    """Retriever with exactly one small ingested doc; collection matches."""
    node = make_node("short single document body text for whole-doc serving", doc="d1")
    retriever._record_nodes([node])
    monkeypatch.setattr(retriever, "_collection_matches_ingested", lambda: True)
    retriever.index.hybrid_result = [make_node("searched hit", doc="other")]
    return retriever


def test_whole_doc_served_to_owner(whole_doc_retriever):
    nodes = whole_doc_retriever.retrieve("q", owner_id="u1")

    assert all(n.metadata["document_name"] == "d1" for n in nodes)


def test_whole_doc_denied_for_foreign_doc(whole_doc_retriever):
    whole_doc_retriever._doc_owners["d1"] = "someone-else"

    nodes = whole_doc_retriever.retrieve("q", owner_id="u1")

    assert [n.metadata["document_name"] for n in nodes] == ["other"]


def test_summarize_skips_foreign_docs(retriever, monkeypatch):
    own = make_node("own body content chunk with enough length here ok", doc="mine")
    foreign = make_node(
        "foreign body content chunk with enough length here too", doc="theirs"
    )
    foreign.metadata[OWNER_ID_KEY] = "someone-else"
    retriever._record_nodes([own, foreign])
    monkeypatch.setattr(retriever, "_collection_matches_ingested", lambda: True)

    nodes = retriever.retrieve("summarize this", task="summarize", owner_id="u1")

    assert {n.metadata["document_name"] for n in nodes} == {"mine"}


# ---------------------------------------------------------------------------
# Cache isolation
# ---------------------------------------------------------------------------


def test_cache_distinguishes_owners(retriever):
    retriever.index.hybrid_result = [make_node("hit", doc="d1")]

    retriever.retrieve("same query", session_id="s1", owner_id="u1")
    retriever.retrieve("same query", session_id="s1", owner_id="u1")  # cache hit
    retriever.retrieve("same query", session_id="s1", owner_id="u2")  # different key

    assert len(retriever.index.calls) == 2


# ---------------------------------------------------------------------------
# Identity resolution
# ---------------------------------------------------------------------------


def test_resolve_owner_id_matrix(monkeypatch):
    import auth

    user = types.SimpleNamespace(identifier="google:a@b.io")

    # Authenticated identity always wins.
    assert auth.resolve_owner_id(user, "sess1") == "google:a@b.io"

    # Anonymous degradation when auth is optional.
    monkeypatch.delenv("AUTH_REQUIRED", raising=False)
    assert auth.resolve_owner_id(None, "sess1") == "anon:sess1"

    # Hard requirement refuses unauthenticated sessions.
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    assert auth.resolve_owner_id(None, "sess1") is None
    assert auth.resolve_owner_id(user, "sess1") == "google:a@b.io"

    # Nothing to key on.
    assert auth.resolve_owner_id(None, None) is None
