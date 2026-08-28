"""Self-healing ingestion after external Qdrant data loss.

LlamaIndex's QdrantVectorStore snapshots ``collection_exists()`` once at
construction time. If the backing volume is recreated while the app is
live, that cached True makes every subsequent write skip collection
creation and fail with 404s - unless the flag is invalidated before the
rebuild. These tests pin both the helper behaviour and its call order.
"""

import ast
from pathlib import Path

from rag import Retriever
from tests.conftest import FakeIndex, make_node

REPO = Path(__file__).resolve().parent.parent


class _ResetTrackingStore:
    """Vector-store double that records when its cache flag is cleared."""

    def __init__(self):
        self.events = []
        object.__setattr__(self, "_collection_initialized", True)

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        if name == "_collection_initialized" and value is False:
            self.events.append("reset")


class _MissingCollectionClient:
    def collection_exists(self, name):
        return False


class _ExplodingIndex:
    """Simulates LlamaIndex writes against a vanished collection."""

    def insert_nodes(self, nodes, **kwargs):
        raise RuntimeError("404: collection not found")


# -- unit: flag-reset behaviour --------------------------------------------------


def test_reset_flips_stale_true_to_false(config):
    r = Retriever(config)
    store = _ResetTrackingStore()
    r.vector_store = store

    r._reset_collection_cache()

    assert store._collection_initialized is False
    assert store.events == ["reset"]


def test_reset_noops_when_already_false(config):
    r = Retriever(config)
    store = _ResetTrackingStore()
    object.__setattr__(store, "_collection_initialized", False)
    r.vector_store = store

    r._reset_collection_cache()

    assert store.events == []  # no warning-worthy flip


def test_reset_tolerates_missing_attribute(config):
    r = Retriever(config)

    class BareStore:
        pass

    r.vector_store = BareStore()

    r._reset_collection_cache()  # getattr default -> silent no-op


def test_reset_survives_hostile_store(config):
    r = Retriever(config)

    class HostileStore:
        _collection_initialized = True

        def __setattr__(self, name, value):
            raise RuntimeError("read-only store")

    r.vector_store = HostileStore()

    r._reset_collection_cache()  # swallowed by design; never breaks ingestion


# -- integration: rebuild path resets BEFORE re-indexing --------------------------


def test_rebuild_resets_stale_cache_before_build(config, monkeypatch):
    r = Retriever(config)
    store = _ResetTrackingStore()
    r.vector_store = store
    r.client = _MissingCollectionClient()
    r.index = _ExplodingIndex()

    monkeypatch.setattr(r, "_record_nodes", lambda nodes: None)
    monkeypatch.setattr(r, "_ensure_payload_index", lambda: None)

    def fake_build(nodes):
        store.events.append("build")

    monkeypatch.setattr(r, "build_index", fake_build)

    r.add_nodes([make_node("chunk")])

    assert store.events == ["reset", "build"], (
        "stale cache must be invalidated before the rebuild writes"
    )


def test_successful_insert_does_not_touch_cache_flag(config, monkeypatch):
    r = Retriever(config)
    store = _ResetTrackingStore()
    r.vector_store = store

    class HealthyIndex(FakeIndex):
        def insert_nodes(self, nodes, **kwargs):
            pass

    r.index = HealthyIndex()
    monkeypatch.setattr(r, "_record_nodes", lambda nodes: None)
    monkeypatch.setattr(r, "_ensure_payload_index", lambda: None)
    monkeypatch.setattr(r, "_clear_cache", lambda: None)

    r.add_nodes([make_node("chunk")])

    assert store._collection_initialized is True  # untouched on healthy path
    assert store.events == []


# -- static regressions: UI copy, attach-failure hint, boot gate -------------------


def test_no_dead_upload_button_copy():
    src = (REPO / "app.py").read_text()
    assert 'Use the **Upload a PDF** button above' not in src, (
        "the Upload button was removed; guidance must point at attaching"
    )
    assert "paperclip" in src


def test_attach_failure_hint_offers_retry():
    src = (REPO / "app.py").read_text()
    assert "make infra" not in src, (
        "technical infra hints were removed; users get plain-language retry"
    )
    assert "re-attach" not in src
    assert "You can try attaching the document again." in src


def test_makefile_gates_dev_on_qdrant_ready():
    mk = (REPO / "Makefile").read_text()
    assert "qdrant-ready:" in mk
    phony = next(
        line for line in mk.splitlines() if line.startswith(".PHONY:")
    )
    assert "qdrant-ready" in phony
    dev_rule = mk[mk.index("\ndev:") : mk.index("\ntest:")]
    assert "dev: infra qdrant-ready ollama-up" in dev_rule


def test_retriever_source_calls_reset_inside_recovery_branch():
    tree = ast.parse((REPO / "rag" / "retriever.py").read_text())
    add_nodes = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "add_nodes"
    )
    import rag.retriever as mod

    src = ast.get_source_segment(Path(mod.__file__).read_text(), add_nodes)
    reset_at = src.index("self._reset_collection_cache()")
    rebuild_at = src.index("self.build_index(nodes)", reset_at)
    missing_at = src.index('if not self._collection_missing()')
    assert missing_at < reset_at < rebuild_at
