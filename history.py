"""Persistent chat history: a local SQLite data layer for Chainlit.

Implements Chainlit's ``BaseDataLayer`` over the app's existing ``Store``,
which unlocks the built-in history sidebar and ``@cl.on_chat_resume``
without any external service. Design points:

- **Sign-in gating**: threads carry the authenticated ``user_identifier``;
  ``list_threads`` returns nothing when the requester is anonymous.
- **Transient filtering**: steps flagged ``metadata.transient`` (spinner
  states, processing notes, CTAs) are never persisted, so resumed
  conversations contain only substantive Q&A.
- **Shared connection**: the layer reuses the process-wide ``Store`` (its
  lock guards writes); ``close()`` is therefore a no-op.

Ownership note: thread ids are unguessable UUIDs and chainlit's socket
layer refuses resume when ``userIdentifier`` mismatches the authenticated
user; this layer additionally scopes every listing by identifier. A
formal per-call authorization model belongs to the cloud edition.
"""

import json
import uuid
from typing import Dict, List, Optional

from chainlit.data.base import BaseDataLayer
from chainlit.types import Feedback, PaginatedResponse, Pagination, ThreadFilter
from chainlit.user import PersistedUser, User

from observability import get_logger
from store import _now

TRANSIENT_KEY = "transient"

_logger = get_logger("history")


def _dumps(value) -> Optional[str]:
    if value is None:
        return None
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(str(value))


def _loads(raw: Optional[str]):
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


def _is_transient(step_dict: Dict) -> bool:
    return bool((step_dict.get("metadata") or {}).get(TRANSIENT_KEY))


class SQLiteDataLayer(BaseDataLayer):
    """Chainlit persistence backed by the app's SQLite store."""

    def __init__(self, store):
        self._store = store
        # Optional callback run when a thread deletion soft-deletes its
        # documents (wired to the retriever by app.py so their vectors stop
        # surfacing). Best-effort by contract: hook failures must never undo
        # the persistence.
        self.deleted_docs_hook = None

    # -- users ---------------------------------------------------------------

    async def get_user(self, identifier: str) -> Optional[PersistedUser]:
        row = self._store.fetchone(
            "SELECT * FROM users WHERE identifier = ?", (identifier,)
        )
        if row is None:
            return None
        return PersistedUser(
            identifier=identifier,
            display_name=row["name"] or identifier,
            metadata={},
            id=row["id"],
            createdAt=row["first_seen"],
        )

    async def create_user(self, user: User) -> Optional[PersistedUser]:
        existing = await self.get_user(user.identifier)
        if existing is not None:
            return existing
        row_id = uuid.uuid4().hex
        provider = user.identifier.split(":", 1)[0]
        now = _now()
        self._store.execute(
            """INSERT INTO users (id, identifier, email, name, provider,
                                   first_seen, last_seen)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                row_id,
                user.identifier,
                user.metadata.get("email"),
                user.display_name or user.identifier,
                provider,
                now,
                now,
            ),
        )
        return PersistedUser(
            identifier=user.identifier,
            display_name=user.display_name or user.identifier,
            metadata=dict(user.metadata or {}),
            id=row_id,
            createdAt=now,
        )

    # -- steps ---------------------------------------------------------------

    async def create_step(self, step_dict: Dict):
        if _is_transient(step_dict):
            return
        self._store.execute(
            """INSERT OR REPLACE INTO steps (id, thread_id, parent_id, name,
                   type, command, is_error, input_json, output_json,
                   metadata_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, COALESCE(?, ?))""",
            (
                step_dict.get("id"),
                step_dict.get("threadId"),
                step_dict.get("parentId"),
                step_dict.get("name"),
                step_dict.get("type"),
                step_dict.get("command"),
                1 if step_dict.get("isError") else 0,
                _dumps(step_dict.get("input")),
                _dumps(step_dict.get("output")),
                _dumps(step_dict.get("metadata")),
                step_dict.get("createdAt"),
                _now(),
            ),
        )

    async def update_step(self, step_dict: Dict):
        if _is_transient(step_dict):
            return
        # Upsert: chainlit may stream updates before/without an explicit
        # create depending on message lifecycle timing.
        await self.create_step(step_dict)

    async def delete_step(self, step_id: str):
        self._store.execute("DELETE FROM steps WHERE id = ?", (step_id,))

    def _step_rows(self, thread_id: str) -> List[Dict]:
        rows = self._store.fetchall(
            "SELECT * FROM steps WHERE thread_id = ? ORDER BY created_at, id",
            (thread_id,),
        )
        steps = []
        for r in rows:
            # Hide hidden "/cm*" library-command user bubbles from restored
            # transcripts (their live bubbles are hidden by custom.js).
            if r["type"] == "user_message":
                out = _loads(r["output_json"])
                if isinstance(out, str) and out.strip().startswith("/cm"):
                    continue
            steps.append(
                {
                    "id": r["id"],
                    "threadId": r["thread_id"],
                    "parentId": r["parent_id"],
                    "name": r["name"],
                    "type": r["type"],
                    "command": r["command"],
                    "isError": bool(r["is_error"]),
                    "input": _loads(r["input_json"]),
                    "output": _loads(r["output_json"]),
                    "metadata": _loads(r["metadata_json"]) or {},
                    "createdAt": r["created_at"],
                }
            )
        return steps

    # -- elements ------------------------------------------------------------

    def _element_rows(self, thread_id: str) -> List[Dict]:
        rows = self._store.fetchall(
            "SELECT * FROM thread_elements WHERE thread_id = ? ORDER BY rowid",
            (thread_id,),
        )
        return [dict(r) for r in rows]

    async def create_element(self, element):
        self._store.execute(
            """INSERT OR REPLACE INTO thread_elements
                   (id, thread_id, mime, name, path, url, display, for_id, chainlit_key)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                getattr(element, "id", None),
                getattr(element, "thread_id", None),
                getattr(element, "mime", None),
                getattr(element, "name", None),
                getattr(element, "path", None),
                getattr(element, "url", None),
                getattr(element, "display", None),
                getattr(element, "for_id", None),
                getattr(element, "chainlit_key", None),
            ),
        )

    async def get_element(self, thread_id: str, element_id: str):
        row = self._store.fetchone(
            "SELECT * FROM thread_elements WHERE id = ? AND thread_id = ?",
            (element_id, thread_id),
        )
        if row is None:
            return None
        return dict(row)

    async def delete_element(self, element_id: str, thread_id: Optional[str] = None):
        if thread_id:
            self._store.execute(
                "DELETE FROM thread_elements WHERE id = ? AND thread_id = ?",
                (element_id, thread_id),
            )
        else:
            self._store.execute("DELETE FROM thread_elements WHERE id = ?", (element_id,))

    # -- feedback --------------------------------------------------------------

    async def upsert_feedback(self, feedback: Feedback) -> str:
        fid = feedback.id or uuid.uuid4().hex
        self._store.execute(
            """INSERT OR REPLACE INTO feedbacks (id, for_id, thread_id,
                   value, comment)
               VALUES (?, ?, ?, ?, ?)""",
            (fid, feedback.forId, feedback.threadId, feedback.value, feedback.comment),
        )
        return fid

    async def delete_feedback(self, feedback_id: str) -> bool:
        self._store.execute("DELETE FROM feedbacks WHERE id = ?", (feedback_id,))
        return True

    # -- threads ---------------------------------------------------------------

    def _thread_row(self, thread_id: str):
        return self._store.fetchone(
            "SELECT * FROM threads WHERE id = ?", (thread_id,)
        )

    def _element_to_dict(self, row: Dict) -> Dict:
        mime = row.get("mime") or ""
        etype = "pdf" if mime == "application/pdf" else "file"
        return {
            "id": row.get("id"),
            "threadId": row.get("thread_id"),
            "type": etype,
            "mime": mime,
            "name": row.get("name"),
            "path": row.get("path"),
            "url": row.get("url"),
            "display": row.get("display") or "inline",
            "forId": row.get("for_id"),
            "chainlitKey": row.get("chainlit_key") or row.get("id"),
        }

    async def get_thread_elements(self, thread_id: str) -> List[Dict]:
        """All persisted element rows for a thread (resume file re-registration)."""
        return self._element_rows(thread_id)

    def _thread_to_dict(self, row, include_steps: bool = True) -> Dict:
        return {
            "id": row["id"],
            "createdAt": row["created_at"],
            "name": row["name"],
            "userId": None,
            "userIdentifier": row["user_identifier"],
            "tags": [],
            "metadata": _loads(row["metadata_json"]) or {},
            "steps": self._step_rows(row["id"]) if include_steps else [],
            "elements": [
                self._element_to_dict(e)
                for e in self._element_rows(row["id"])
            ],
        }

    async def get_thread_author(self, thread_id: str) -> str:
        """Return the email-based identifier that Chainlit's ACL checks against.

        Chainlit's ``is_thread_author`` compares the JWT ``user.identifier``
        (email) with this return value.  Threads may store either an email
        (``google:...``) or a legacy UUID hex; the latter is resolved to the
        matching email via the ``users`` table so the comparison always passes.
        """
        row = self._thread_row(thread_id)
        if not row:
            return ""
        uid = row["user_identifier"] or ""
        if ":" in uid:
            return uid  # already email-based (e.g. "google:...")
        # Legacy UUID hex — resolve to the email Chainlit expects.
        user_row = self._store.fetchone(
            "SELECT identifier FROM users WHERE id = ?", (uid,)
        )
        return (user_row["identifier"] if user_row else uid)

    async def get_thread(self, thread_id: str):
        row = self._thread_row(thread_id)
        return self._thread_to_dict(row) if row else None

    async def delete_thread(self, thread_id: str):
        """Soft-delete a thread: hide it (and its documents) without destroying
        data, so a restore brings the whole consultation back."""
        doc_ids = self._store.documents_for_thread(thread_id)
        self._store.soft_delete_thread(thread_id)
        for doc_id in doc_ids:
            self._store.soft_delete_document(doc_id)
            if self.deleted_docs_hook:
                try:
                    self.deleted_docs_hook(doc_id, True)
                except Exception as e:
                    _logger.debug(f"Retriever soft-delete for {doc_id} skipped ({e})")

    async def list_threads(self, pagination: Pagination, filters: ThreadFilter):
        # Sign-in gating: anonymous requesters get an empty history panel.
        identifier = (filters.userId or "").strip() if filters else ""
        if not identifier:
            return PaginatedResponse(
                data=[],
                pageInfo={"hasNextPage": False, "startCursor": None, "endCursor": None},
            )

        # Resolve UUID hex → email when the filter carries a persisted user id
        # instead of the email-based identifier stored in threads.
        if ":" not in identifier:
            user_row = self._store.fetchone(
                "SELECT identifier FROM users WHERE id = ?", (identifier,)
            )
            if user_row:
                identifier = user_row["identifier"]

        offset = int(pagination.cursor) if pagination.cursor else 0
        limit = max(int(pagination.first), 1)

        where = ["user_identifier = ?", "deleted_at IS NULL"]
        params: list = [identifier]
        if filters.search:
            like = f"%{filters.search}%"
            where.append("(name LIKE ? OR id IN "
                         "(SELECT thread_id FROM steps WHERE output_json LIKE ?))")
            params += [like, like]

        rows = self._store.fetchall(
            f"SELECT * FROM threads WHERE {' AND '.join(where)} "
            "ORDER BY updated_at DESC LIMIT ? OFFSET ?",
            (*params, limit + 1, offset),
        )
        has_next = len(rows) > limit
        rows = rows[:limit]

        data = [self._thread_to_dict(r, include_steps=False) for r in rows]
        end_cursor = str(offset + len(rows)) if has_next else None
        return PaginatedResponse(
            data=data,
            pageInfo={
                "hasNextPage": has_next,
                "startCursor": str(offset),
                "endCursor": end_cursor,
            },
        )

    async def update_thread(
        self,
        thread_id: str,
        name: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict] = None,
        tags: Optional[List[str]] = None,
    ):
        row = self._thread_row(thread_id)
        now = _now()
        if row is None:
            # First contact with this thread: bind ownership when known.
            self._store.execute(
                """INSERT INTO threads (id, user_identifier, name, created_at,
                       updated_at, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    thread_id,
                    user_id,
                    name,
                    now,
                    now,
                    _dumps(metadata),
                ),
            )
            return
        # Preserve prior ownership on partial updates (socket.py pings
        # metadata-only); refresh name/metadata only when provided.
        owner = user_id or row["user_identifier"]
        new_name = name if name not in (None, "") else row["name"]
        merged_meta = _loads(row["metadata_json"]) or {}
        if metadata:
            merged_meta.update(metadata)
        self._store.execute(
            """UPDATE threads SET user_identifier = ?, name = ?,
                   updated_at = ?, metadata_json = ? WHERE id = ?""",
            (owner, new_name, now, _dumps(merged_meta), thread_id),
        )

    async def bind_owner(self, thread_id: str, owner_identifier: str, name: Optional[str] = None):
        """App-side hook: attach the resolved chatmed owner to a thread."""
        await self.update_thread(thread_id, name=name, user_id=owner_identifier)

    # -- favorites / misc --------------------------------------------------------

    async def get_favorite_steps(self, user_id: str) -> List[Dict]:
        return []  # favorites disabled in config

    async def build_debug_url(self) -> str:
        return ""

    async def close(self) -> None:
        pass  # shares the process-wide Store connection
