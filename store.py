"""SQLite persistence for users, documents, sessions, and chat messages.

Design 4 §15 separates storage by responsibility; this module covers the
relational slice (identity, document registry, conversation history) while
Qdrant keeps embeddings and the filesystem keeps original PDFs.

Failure policy: persistence is best-effort. Every write swallows and logs
errors so a storage outage degrades to the pre-persistence behaviour (in-memory
history) instead of breaking chat. When even opening the database fails, the
process-wide store falls back to an in-memory database with identical
semantics for the lifetime of the process.
"""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from observability import get_logger

logger = get_logger("store")

DEFAULT_DATA_DIR = "./data"
DEFAULT_DB_FILENAME = "chatmed.db"


def data_dir() -> str:
    """Root directory for persisted artifacts (overridable via DATA_DIR)."""
    return os.getenv("DATA_DIR", DEFAULT_DATA_DIR)


def db_path() -> str:
    return os.getenv("CHATMED_DB_PATH") or os.path.join(data_dir(), DEFAULT_DB_FILENAME)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT,
    name TEXT,
    provider TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    stored_path TEXT,
    sha256 TEXT UNIQUE,
    doc_type TEXT,
    chunks INTEGER NOT NULL DEFAULT 0,
    relevance TEXT NOT NULL DEFAULT 'unknown',
    thread_id TEXT,
    deleted_at TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_owner ON documents(owner_id);
CREATE INDEX IF NOT EXISTS idx_documents_thread ON documents(thread_id);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT,
    created_at TEXT NOT NULL,
    last_active TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    had_error INTEGER NOT NULL DEFAULT 0,
    sources_json TEXT,
    feedback INTEGER,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS acl (
    doc_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    granted_by TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (doc_id, owner_id)
);
CREATE INDEX IF NOT EXISTS idx_acl_owner ON acl(owner_id);
CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    user_identifier TEXT,
    name TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    metadata_json TEXT,
    deleted_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_threads_user ON threads(user_identifier, updated_at DESC);
CREATE TABLE IF NOT EXISTS steps (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    parent_id TEXT,
    name TEXT,
    type TEXT,
    command TEXT,
    is_error INTEGER NOT NULL DEFAULT 0,
    input_json TEXT,
    output_json TEXT,
    metadata_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_steps_thread ON steps(thread_id, created_at);
CREATE TABLE IF NOT EXISTS thread_elements (
    id TEXT PRIMARY KEY,
    thread_id TEXT,
    mime TEXT,
    name TEXT,
    path TEXT,
    url TEXT,
    display TEXT,
    for_id TEXT,
    chainlit_key TEXT
);
CREATE TABLE IF NOT EXISTS feedbacks (
    id TEXT PRIMARY KEY,
    for_id TEXT,
    thread_id TEXT,
    value INTEGER NOT NULL,
    comment TEXT
);
"""


class Store:
    """Small SQLite wrapper; one connection guarded by a lock (low volume)."""

    def __init__(self, path: Optional[str] = None):
        self._path = path or db_path()
        parent = os.path.dirname(self._path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._conn:
            self._conn.executescript(_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Idempotent column additions for databases created before upgrades.

        CREATE TABLE IF NOT EXISTS cannot extend an existing table, so older
        message rows get the feedback column via ALTER TABLE.
        """
        try:
            with self._lock:
                cols = {
                    row[1]
                    for row in self._conn.execute("PRAGMA table_info(messages)")
                }
                if cols and "feedback" not in cols:
                    self._conn.execute(
                        "ALTER TABLE messages ADD COLUMN feedback INTEGER"
                    )
                ucols = {
                    row[1]
                    for row in self._conn.execute("PRAGMA table_info(users)")
                }
                if ucols and "identifier" not in ucols:
                    self._conn.execute(
                        "ALTER TABLE users ADD COLUMN identifier TEXT"
                    )
                dcols = {
                    row[1]
                    for row in self._conn.execute("PRAGMA table_info(documents)")
                }
                if dcols and "relevance" not in dcols:
                    self._conn.execute(
                        "ALTER TABLE documents ADD COLUMN relevance TEXT NOT NULL DEFAULT 'unknown'"
                    )
                if dcols and "thread_id" not in dcols:
                    self._conn.execute(
                        "ALTER TABLE documents ADD COLUMN thread_id TEXT"
                    )
                if dcols and "deleted_at" not in dcols:
                    self._conn.execute(
                        "ALTER TABLE documents ADD COLUMN deleted_at TEXT"
                    )
                tcols = {
                    row[1]
                    for row in self._conn.execute("PRAGMA table_info(threads)")
                }
                if tcols and "deleted_at" not in tcols:
                    self._conn.execute(
                        "ALTER TABLE threads ADD COLUMN deleted_at TEXT"
                    )
                ecols = {
                    row[1]
                    for row in self._conn.execute("PRAGMA table_info(thread_elements)")
                }
                if ecols and "chainlit_key" not in ecols:
                    self._conn.execute(
                        "ALTER TABLE thread_elements ADD COLUMN chainlit_key TEXT"
                    )
        except Exception as e:
            logger.warning(f"schema migration skipped ({e}); continuing")

    # -- internals -----------------------------------------------------------

    def _write(self, sql: str, params: Tuple = ()) -> bool:
        try:
            with self._lock:
                with self._conn:
                    self._conn.execute(sql, params)
            return True
        except Exception as e:
            logger.warning(f"Store write failed ({e}); continuing without persistence")
            return False

    def _query(self, sql: str, params: Tuple = ()) -> List[sqlite3.Row]:
        try:
            with self._lock:
                cur = self._conn.execute(sql, params)
                return cur.fetchall()
        except Exception as e:
            logger.warning(f"Store read failed ({e}); returning empty result")
            return []

    @staticmethod
    def _as_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
        return dict(row) if row is not None else None

    # -- generic accessors (used by the chainlit history data layer) ---------

    def execute(self, sql: str, params: Tuple = ()) -> bool:
        return self._write(sql, params)

    def fetchone(self, sql: str, params: Tuple = ()) -> Optional[sqlite3.Row]:
        rows = self._query(sql, params)
        return rows[0] if rows else None

    def fetchall(self, sql: str, params: Tuple = ()) -> List[sqlite3.Row]:
        return self._query(sql, params)

    # -- users ---------------------------------------------------------------

    def upsert_user(
        self,
        user_id: str,
        email: Optional[str] = None,
        name: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> bool:
        now = _now()
        return self._write(
            """
            INSERT INTO users (id, identifier, email, name, provider, first_seen, last_seen)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                identifier=excluded.identifier, email=excluded.email, name=excluded.name,
                provider=excluded.provider, last_seen=excluded.last_seen
            """,
            (user_id, user_id, email, name, provider, now, now),
        )

    # -- sessions ------------------------------------------------------------

    def touch_session(self, session_id: str, user_id: Optional[str] = None) -> bool:
        now = _now()
        return self._write(
            """
            INSERT INTO sessions (id, user_id, created_at, last_active)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                user_id=excluded.user_id, last_active=excluded.last_active
            """,
            (session_id, user_id, now, now),
        )

    # -- documents -----------------------------------------------------------

    def record_document(
        self,
        doc_id: str,
        owner_id: str,
        filename: str,
        stored_path: Optional[str] = None,
        sha256: Optional[str] = None,
        doc_type: Optional[str] = None,
        chunks: int = 0,
        relevance: str = "unknown",
        thread_id: Optional[str] = None,
    ) -> bool:
        return self._write(
            """
            INSERT INTO documents
                (doc_id, owner_id, filename, stored_path, sha256, doc_type,
                 chunks, relevance, thread_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                owner_id=excluded.owner_id, filename=excluded.filename,
                stored_path=excluded.stored_path, sha256=excluded.sha256,
                doc_type=excluded.doc_type, chunks=excluded.chunks,
                relevance=excluded.relevance,
                thread_id=COALESCE(excluded.thread_id, documents.thread_id),
                deleted_at=NULL
            """,
            (
                doc_id, owner_id, filename, stored_path, sha256, doc_type,
                chunks, relevance, thread_id, _now(),
            ),
        )

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        rows = self._query("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
        return self._as_dict(rows[0] if rows else None)

    def document_relevance(self, doc_id: str) -> str:
        """Stored medical-relevance verdict for a document (best-effort)."""
        row = self._query(
            "SELECT relevance FROM documents WHERE doc_id = ?", (doc_id,)
        )
        return (row[0]["relevance"] if row else "unknown")

    def document_owner(self, doc_id: str) -> Optional[str]:
        """Resolve the owner_id a document belongs to (or None)."""
        row = self._query(
            "SELECT owner_id FROM documents WHERE doc_id = ?", (doc_id,)
        )
        return (row[0]["owner_id"] if row else None)

    def document_thread(self, doc_id: str) -> Optional[str]:
        row = self._query(
            "SELECT thread_id FROM documents WHERE doc_id = ?", (doc_id,)
        )
        return (row[0]["thread_id"] if row and row[0]["thread_id"] else None)

    def documents_for_thread(self, thread_id: str) -> List[str]:
        """doc_ids registered to a thread (used for delete cascades)."""
        rows = self._query(
            "SELECT doc_id FROM documents WHERE thread_id = ?", (thread_id,)
        )
        return [r["doc_id"] for r in rows]

    # -- document library / soft delete -------------------------------

    def list_documents(
        self, owner_id: str, include_deleted: bool = False
    ) -> List[Dict[str, Any]]:
        """Documents owned by ``owner_id`` (optionally including soft-deleted).

        Ordered newest-first so the library panel mirrors upload order.
        """
        sql = "SELECT * FROM documents WHERE owner_id = ?"
        params: list = [owner_id]
        if not include_deleted:
            sql += " AND deleted_at IS NULL"
        sql += " ORDER BY created_at DESC, doc_id"
        rows = self._query(sql, tuple(params))
        return [dict(r) for r in rows]

    def soft_delete_document(self, doc_id: str) -> bool:
        return self._write(
            "UPDATE documents SET deleted_at = ? WHERE doc_id = ?",
            (_now(), doc_id),
        )

    def restore_document(self, doc_id: str) -> bool:
        return self._write(
            "UPDATE documents SET deleted_at = NULL WHERE doc_id = ?", (doc_id,)
        )

    def rename_document(self, doc_id: str, new_name: str) -> bool:
        return self._write(
            "UPDATE documents SET filename = ? WHERE doc_id = ?",
            (new_name, doc_id),
        )

    def deleted_doc_ids(self) -> List[str]:
        """Every soft-deleted doc_id, regardless of owner (resume/list filtering)."""
        rows = self._query("SELECT doc_id FROM documents WHERE deleted_at IS NOT NULL")
        return [r["doc_id"] for r in rows]

    def list_deleted_threads(self, user_identifier: str) -> List[Dict[str, Any]]:
        """Soft-deleted threads (sidebar "deleted chats" section)."""
        rows = self._query(
            "SELECT id, name, updated_at FROM threads "
            "WHERE user_identifier = ? AND deleted_at IS NOT NULL "
            "ORDER BY updated_at DESC",
            (user_identifier,),
        )
        return [dict(r) for r in rows]

    def soft_delete_thread(self, thread_id: str) -> bool:
        return self._write(
            "UPDATE threads SET deleted_at = ? WHERE id = ?", (_now(), thread_id)
        )

    def restore_thread(self, thread_id: str) -> bool:
        return self._write(
            "UPDATE threads SET deleted_at = NULL WHERE id = ?", (thread_id,)
        )

    # -- document ACL (sharing between specific users) -----------------------

    def grant_access(self, doc_id: str, owner_id: str, granted_by: Optional[str] = None) -> bool:
        """Allow ``owner_id`` to retrieve ``doc_id`` in addition to its owner."""
        return self._write(
            """
            INSERT INTO acl (doc_id, owner_id, granted_by, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(doc_id, owner_id) DO NOTHING
            """,
            (doc_id, owner_id, granted_by, _now()),
        )

    def revoke_access(self, doc_id: str, owner_id: str) -> bool:
        return self._write(
            "DELETE FROM acl WHERE doc_id = ? AND owner_id = ?",
            (doc_id, owner_id),
        )

    def granted_doc_ids(self, owner_id: str) -> List[str]:
        """doc_ids this user was explicitly granted access to."""
        rows = self._query(
            "SELECT doc_id FROM acl WHERE owner_id = ? ORDER BY doc_id",
            (owner_id,),
        )
        return [r["doc_id"] for r in rows]

    def list_grants(self, doc_id: str) -> List[str]:
        """Users a document is shared with (audit / UI display)."""
        rows = self._query(
            "SELECT owner_id FROM acl WHERE doc_id = ? ORDER BY created_at",
            (doc_id,),
        )
        return [r["owner_id"] for r in rows]

    # -- messages ------------------------------------------------------------

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        had_error: bool = False,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[int]:
        """Persist one message; returns its row id (None on failure).

        The row id lets the UI attach feedback (thumbs up/down) to exactly
        this assistant turn.
        """
        sources_json = json.dumps(sources) if sources else None
        try:
            with self._lock:
                with self._conn:
                    cur = self._conn.execute(
                        """
                        INSERT INTO messages
                            (session_id, role, content, had_error, sources_json, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (session_id, role, content, int(had_error), sources_json, _now()),
                    )
                    return cur.lastrowid
        except Exception as e:
            logger.warning(f"Store write failed ({e}); continuing without persistence")
            return None

    def set_feedback(self, session_id: str, message_id: int, value: int) -> bool:
        """Attach +/-1 feedback to one assistant message of this session.

        Returns True only when a matching assistant row of this exact session
        was updated - a wrong session/id is reported as failure, not silently
        swallowed.
        """
        if value not in (1, -1):
            return False
        try:
            with self._lock:
                with self._conn:
                    cur = self._conn.execute(
                        """
                        UPDATE messages SET feedback = ?
                        WHERE id = ? AND session_id = ? AND role = 'assistant'
                        """,
                        (value, message_id, session_id),
                    )
                    return cur.rowcount > 0
        except Exception as e:
            logger.warning(f"Store write failed ({e}); feedback not persisted")
            return False

    def recent_messages(self, session_id: str, limit: int = 12) -> List[Dict[str, str]]:
        """Last ``limit`` messages in chronological order (memory-restore shape).

        Error fallbacks were never written as assistant memory, but if one
        slips through it is skipped here so restored history stays clean.
        """
        rows = self._query(
            """
            SELECT role, content FROM messages
            WHERE session_id = ? AND had_error = 0 AND content != ''
            ORDER BY id DESC LIMIT ?
            """,
            (session_id, limit),
        )
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def close(self) -> None:
        try:
            with self._lock:
                self._conn.close()
        except Exception:
            pass

    def migrate_thread_identifiers(self) -> int:
        """One-time: convert UUID-hex user_identifier to email-based values.

        Legacy threads stored the UUID hex from ``PersistedUser.id`` as
        ``user_identifier``.  Chainlit's ``is_thread_author`` compares the
        JWT email, so these threads became un-deletable.  This migration
        resolves each UUID to its email via the ``users`` table.
        """
        try:
            with self._lock:
                with self._conn:
                    rows = self._conn.execute(
                        "SELECT t.id, t.user_identifier FROM threads t "
                        "WHERE t.user_identifier NOT LIKE '%:%'"
                    ).fetchall()
                    updated = 0
                    for row in rows:
                        uid = row["user_identifier"]
                        if not uid:
                            continue
                        user_row = self._conn.execute(
                            "SELECT identifier FROM users WHERE id = ?", (uid,)
                        ).fetchone()
                        if user_row:
                            self._conn.execute(
                                "UPDATE threads SET user_identifier = ? WHERE id = ?",
                                (user_row["identifier"], row["id"]),
                            )
                            updated += 1
                    return updated
        except Exception as e:
            logger.debug(f"Thread identifier migration skipped ({e})")
            return 0


# ---------------------------------------------------------------------------
# Module-level store singleton (in-memory fallback keeps chat alive)
# ---------------------------------------------------------------------------

_store: Optional[Store] = None
_store_lock = threading.Lock()


def get_store() -> Store:
    global _store
    with _store_lock:
        if _store is None:
            try:
                _store = Store()
            except Exception as e:
                logger.warning(f"Persistent store unavailable ({e}); using in-memory DB")
                try:
                    _store = Store(":memory:")
                except Exception as inner:  # pragma: no cover - sqlite always available
                    raise RuntimeError("Could not open any SQLite store") from inner
        return _store


# ---------------------------------------------------------------------------
# Upload retention (content-addressed copies of user-uploaded PDFs)
# ---------------------------------------------------------------------------


def _sanitize_path_component(part: str) -> str:
    return re.sub(r"[^A-Za-z0-9._@-]", "_", part) or "unknown"


def persist_upload(
    src_path: str, original_name: str, owner_id: Optional[str]
) -> Tuple[Optional[str], Optional[str]]:
    """Copy an upload into ``DATA_DIR/uploads/<owner>/<sha256>.pdf``.

    Content addressing makes re-uploads idempotent and gives citations a
    stable file to point at. Returns ``(stored_path, sha256)``, or
    ``(None, None)`` when retention fails (chat continues on the temp copy).
    """
    try:
        digest = hashlib.sha256()
        with open(src_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                digest.update(chunk)
        sha = digest.hexdigest()
        owner_part = _sanitize_path_component(owner_id or "shared")
        dest_dir = os.path.join(data_dir(), "uploads", owner_part)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, f"{sha}.pdf")
        if not os.path.exists(dest):
            shutil.copyfile(src_path, dest)
        return dest, sha
    except Exception as e:
        logger.warning(f"Could not retain upload {original_name!r}: {e}")
        return None, None
