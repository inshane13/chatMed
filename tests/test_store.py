"""Tests for the SQLite persistence layer (Design 4 §15).

Covers CRUD round-trips, idempotent upserts, history restore semantics,
upload retention, and the best-effort failure policy: storage errors must
degrade to warnings, never break chat.
"""

import os

import pytest

from store import Store, _now, _sanitize_path_component, persist_upload


@pytest.fixture
def store(tmp_path):
    return Store(str(tmp_path / "test.db"))


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------


def test_upsert_user_is_idempotent_and_updates(store):
    assert store.upsert_user("google:a@b.io", email="a@b.io", name="A", provider="google")
    assert store.upsert_user("google:a@b.io", email="a@b.io", name="A2", provider="google")

    rows = store._query("SELECT * FROM users WHERE id = ?", ("google:a@b.io",))
    assert len(rows) == 1
    assert rows[0]["name"] == "A2"


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


def test_touch_session_inserts_then_updates(store):
    assert store.touch_session("s1", "u1")
    assert store.touch_session("s1", "u1")

    rows = store._query("SELECT * FROM sessions WHERE id = ?", ("s1",))
    assert len(rows) == 1
    assert rows[0]["user_id"] == "u1"


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


def test_record_and_get_document(store):
    store.record_document(
        "doc123",
        owner_id="u1",
        filename="report.pdf",
        stored_path="/data/uploads/u1/abc.pdf",
        sha256="abc",
        doc_type="general",
        chunks=42,
        relevance="medical",
    )

    record = store.get_document("doc123")
    assert record["filename"] == "report.pdf"
    assert record["chunks"] == 42
    assert record["stored_path"].endswith("abc.pdf")
    assert record["relevance"] == "medical"
    assert store.document_relevance("doc123") == "medical"


def test_record_document_replaces_same_doc_id(store):
    store.record_document("doc123", owner_id="u1", filename="old.pdf")
    store.record_document("doc123", owner_id="u1", filename="new.pdf", chunks=7)

    record = store.get_document("doc123")
    assert record["filename"] == "new.pdf"
    assert record["chunks"] == 7

    count = store._query("SELECT COUNT(*) AS n FROM documents")[0]["n"]
    assert count == 1


# ---------------------------------------------------------------------------
# Messages / history restore
# ---------------------------------------------------------------------------


def test_recent_messages_returns_chronological_history(store):
    for i in range(5):
        store.append_message("s1", "user", f"q{i}")
        store.append_message("s1", "assistant", f"a{i}")

    history = store.recent_messages("s1", limit=6)

    # Last 6 messages, oldest first.
    assert [m["content"] for m in history] == ["q2", "a2", "q3", "a3", "q4", "a4"]
    assert all(set(m) == {"role", "content"} for m in history)


def test_recent_messages_skips_error_fallbacks(store):
    store.append_message("s1", "user", "q1")
    store.append_message("s1", "assistant", "boom", had_error=True)
    store.append_message("s1", "assistant", "good answer")

    history = store.recent_messages("s1", limit=10)

    assert [m["content"] for m in history] == ["q1", "good answer"]


def test_messages_store_sources_json(store):
    sources = [{"document": "r.pdf", "page": 3}]

    store.append_message("s1", "assistant", "answer with sources", sources=sources)

    row = store._query(
        "SELECT sources_json FROM messages WHERE session_id = 's1'"
    )[0]
    assert '"page": 3' in row["sources_json"]


# ---------------------------------------------------------------------------
# Best-effort failure policy
# ---------------------------------------------------------------------------


def test_writes_after_close_degrade_to_warnings(store):
    store.close()

    # Must not raise even though the connection is closed.
    assert store.append_message("s1", "user", "q") is None
    assert store.recent_messages("s1") == []
    assert store.get_document("d") is None


# ---------------------------------------------------------------------------
# Upload retention
# ---------------------------------------------------------------------------


def test_persist_upload_content_addressed(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    src = tmp_path / "upload.pdf"
    src.write_bytes(b"%PDF-1.4 fake-bytes")

    path, sha = persist_upload(str(src), "upload.pdf", "google:a@b.io")

    expected_dir = tmp_path / "data" / "uploads" / "google_a@b.io"
    assert len(sha) == 64
    assert path == str(expected_dir / f"{sha}.pdf")
    assert os.path.isfile(path)

    # Re-upload of identical content is a no-op overwrite-free dedup hit.
    path2, sha2 = persist_upload(str(src), "upload.pdf", "google:a@b.io")
    assert path2 == path and sha2 == sha


def test_sanitize_path_component():
    assert _sanitize_path_component("google:a@b.io") == "google_a@b.io"
    assert _sanitize_path_component("../../etc") == ".._.._etc"
    assert _sanitize_path_component("") == "unknown"


# ---------------------------------------------------------------------------
# Singleton fallback
# ---------------------------------------------------------------------------


def test_get_store_falls_back_to_memory(monkeypatch, tmp_path):
    import store as store_module

    monkeypatch.setattr(store_module, "_store", None)
    # A path that cannot be a database directory forces Store() to fail.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    monkeypatch.setenv("CHATMED_DB_PATH", str(blocker / "nested" / "impossible.db"))

    try:
        s = store_module.get_store()
        # In-memory fallback still provides full semantics for this process.
        assert isinstance(s.append_message("s1", "user", "hello"), int)
        assert s.recent_messages("s1")[0]["content"] == "hello"
    finally:
        monkeypatch.setattr(store_module, "_store", None)


# ---------------------------------------------------------------------------
# Document library / soft delete (R1)
# ---------------------------------------------------------------------------


def test_soft_delete_restore_and_rename_document(store):
    store.record_document("d1", owner_id="u1", filename="a.pdf", chunks=3)
    store.record_document("d2", owner_id="u1", filename="b.pdf", chunks=5)

    assert store.document_owner("d1") == "u1"
    assert store.soft_delete_document("d1")
    assert store.get_document("d1")["deleted_at"] is not None
    assert "d1" in store.deleted_doc_ids() and "d2" not in store.deleted_doc_ids()

    # Default listing hides deleted; include_deleted=True surfaces them.
    assert [r["doc_id"] for r in store.list_documents("u1")] == ["d2"]
    assert {r["doc_id"] for r in store.list_documents("u1", include_deleted=True)} == {
        "d1",
        "d2",
    }
    # Other owners never see these documents.
    assert store.list_documents("u2") == []

    assert store.restore_document("d1")
    assert store.get_document("d1")["deleted_at"] is None
    assert store.rename_document("d2", "renamed.pdf")
    assert store.get_document("d2")["filename"] == "renamed.pdf"


def test_record_document_clears_soft_delete_on_reindex(store):
    store.record_document("d1", owner_id="u1", filename="a.pdf")
    store.soft_delete_document("d1")
    store.record_document("d1", owner_id="u1", filename="a.pdf")
    assert store.get_document("d1")["deleted_at"] is None


def test_record_document_thread_scoping(store):
    store.record_document("ta", owner_id="u1", filename="a.pdf", thread_id="t1")
    store.record_document("tb", owner_id="u1", filename="b.pdf", thread_id="t1")
    store.record_document("tc", owner_id="u1", filename="c.pdf", thread_id="t2")

    assert store.document_thread("ta") == "t1"
    assert store.document_thread("tc") == "t2"
    assert set(store.documents_for_thread("t1")) == {"ta", "tb"}


def test_thread_soft_delete_restore_and_list(store):
    now = _now()
    store.execute(
        "INSERT INTO threads (id, user_identifier, name, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("t9", "google:x", "Q", now, now),
    )
    assert store.list_deleted_threads("google:x") == []

    assert store.soft_delete_thread("t9")
    rows = store.list_deleted_threads("google:x")
    assert [r["id"] for r in rows] == ["t9"]
    # Scoped to the owning identifier only.
    assert store.list_deleted_threads("google:y") == []

    assert store.restore_thread("t9")
    assert store.list_deleted_threads("google:x") == []


# ---------------------------------------------------------------------------
# Feedback capture
# ---------------------------------------------------------------------------


def test_append_message_returns_row_id(store):
    first = store.append_message("s1", "user", "q")
    second = store.append_message("s1", "assistant", "a")
    assert isinstance(first, int) and isinstance(second, int)
    assert second == first + 1


def test_set_feedback_roundtrip(store):
    mid = store.append_message("s1", "assistant", "grounded answer")
    assert store.set_feedback("s1", mid, -1)
    rows = store._query("SELECT feedback FROM messages WHERE id = ?", (mid,))
    assert rows[0]["feedback"] == -1

    # Update to a different value (e.g. user changes their mind).
    assert store.set_feedback("s1", mid, 1)
    rows = store._query("SELECT feedback FROM messages WHERE id = ?", (mid,))
    assert rows[0]["feedback"] == 1


def test_set_feedback_scoped_to_session_and_role(store):
    mid = store.append_message("s1", "assistant", "mine")
    other_session_mid = store.append_message("s2", "assistant", "theirs")

    assert not store.set_feedback("s2", mid, 1)      # wrong session
    assert store.set_feedback("s1", mid, 1)

    user_mid = store.append_message("s1", "user", "question")
    assert not store.set_feedback("s1", user_mid, 1)  # role != assistant
    assert not store.set_feedback("s1", other_session_mid, 1)


def test_set_feedback_rejects_junk_values(store):
    mid = store.append_message("s1", "assistant", "answer")
    assert not store.set_feedback("s1", mid, 0)
    assert not store.set_feedback("s1", mid, 99)
    assert not store.set_feedback("s1", mid, None)


def test_migration_adds_feedback_column_to_legacy_db(tmp_path):
    """A pre-upgrade database (no feedback column) is migrated on open."""
    import sqlite3

    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            had_error INTEGER NOT NULL DEFAULT 0,
            sources_json TEXT,
            created_at TEXT NOT NULL
        );
        INSERT INTO messages (session_id, role, content, created_at)
        VALUES ('old', 'assistant', 'legacy row', '2025-01-01T00:00:00+00:00');
        """
    )
    conn.commit()

    from store import Store

    legacy_store = Store(str(db_file))
    cols = {r[1] for r in legacy_store._query("PRAGMA table_info(messages)")}
    assert "feedback" in cols
    # Legacy rows survive the migration and accept feedback.
    assert legacy_store.set_feedback("old", 1, 1)
    rows = legacy_store._query("SELECT feedback FROM messages WHERE id = 1")
    assert rows[0]["feedback"] == 1
