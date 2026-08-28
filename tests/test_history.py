"""Unit tests for the SQLite chat-history data layer.

Covers the chainlit BaseDataLayer contract surface we rely on: user
persistence, thread ownership binding, transient-step filtering, listing
scope, and feedback storage — all against a temp database via the shared
Store wrapper.
"""

import asyncio

import pytest
from chainlit.types import Feedback, Pagination, ThreadFilter

from history import SQLiteDataLayer
from store import Store


@pytest.fixture
def store(tmp_path):
    return Store(path=str(tmp_path / "history.db"))


@pytest.fixture
def layer(store):
    return SQLiteDataLayer(store)


def run(coro):
    return asyncio.run(coro)


def _pagination(n=10):
    return Pagination(first=n, cursor=None)


def _filter(user=None, search=None):
    return ThreadFilter(feedback=None, userId=user, search=search)


# -- users -------------------------------------------------------------------


def test_create_and_get_user(layer):
    from chainlit.user import User

    created = run(layer.create_user(User(identifier="google:stu", display_name="Stu")))
    assert created.id and created.identifier == "google:stu"

    fetched = run(layer.get_user("google:stu"))
    assert fetched is not None and fetched.id == created.id
    assert run(layer.get_user("nope:x")) is None


def test_create_user_is_idempotent(layer):
    from chainlit.user import User

    first = run(layer.create_user(User(identifier="google:stu")))
    again = run(layer.create_user(User(identifier="google:stu")))
    assert first.id == again.id


# -- threads & ownership -----------------------------------------------------


def test_update_thread_creates_binds_and_preserves_owner(layer):
    run(layer.update_thread("t1", user_id="google:stu", name="hello"))
    row = run(layer.get_thread("t1"))
    assert row["userIdentifier"] == "google:stu"
    assert row["name"] == "hello"

    # Metadata-only ping (socket heartbeat style) must not clobber owner/name.
    run(layer.update_thread("t1", metadata={"document_name": "ageing.pdf"}))
    row = run(layer.get_thread("t1"))
    assert row["userIdentifier"] == "google:stu"
    assert row["name"] == "hello"
    assert row["metadata"]["document_name"] == "ageing.pdf"


def test_bind_owner_names_thread(layer):
    run(layer.bind_owner("t2", "google:stu", name="what is CRISPR?"))
    assert run(layer.get_thread_author("t2")) == "google:stu"
    assert run(layer.get_thread("t2"))["name"] == "what is CRISPR?"


def test_list_threads_scopes_to_identifier(layer):
    run(layer.update_thread("mine", user_id="google:stu"))
    run(layer.update_thread("theirs", user_id="google:other"))

    mine = run(layer.list_threads(_pagination(), _filter(user="google:stu")))
    ids = [t["id"] for t in mine.data]
    assert ids == ["mine"]

    anon = run(layer.list_threads(_pagination(), _filter(user=None)))
    assert anon.data == []


def test_list_threads_search_matches_output(layer):
    run(layer.bind_owner("t3", "google:stu"))
    run(
        layer.create_step(
            {
                "id": "s3",
                "threadId": "t3",
                "type": "assistant_message",
                "output": "telomere attrition drives aging",
                "metadata": {},
            }
        )
    )

    hit = run(layer.list_threads(_pagination(), _filter(user="google:stu", search="telomere")))
    miss = run(layer.list_threads(_pagination(), _filter(user="google:stu", search="quantum")))
    assert [t["id"] for t in hit.data] == ["t3"]
    assert miss.data == []


# -- steps & transient filtering ----------------------------------------------


def test_transient_steps_are_never_persisted(layer):
    run(layer.bind_owner("t4", "google:stu"))
    run(
        layer.create_step(
            {
                "id": "spin",
                "threadId": "t4",
                "type": "assistant_message",
                "output": "⠋ Learning from document.pdf…",
                "metadata": {"transient": True},
            }
        )
    )
    thread = run(layer.get_thread("t4"))
    assert thread["steps"] == []


def test_step_upsert_updates_in_place(layer):
    run(layer.bind_owner("t5", "google:stu"))
    base = {
        "id": "s5",
        "threadId": "t5",
        "type": "assistant_message",
        "output": "",
        "metadata": {},
    }
    run(layer.create_step(dict(base)))
    run(layer.update_step({**base, "output": "final answer text"}))

    thread = run(layer.get_thread("t5"))
    assert len(thread["steps"]) == 1
    assert thread["steps"][0]["output"] == "final answer text"


def test_delete_thread_soft_deletes_and_restores(layer, store):
    run(layer.bind_owner("t6", "google:stu"))
    run(
        layer.create_step(
            {
                "id": "s6",
                "threadId": "t6",
                "type": "user_message",
                "output": "q",
                "metadata": {},
            }
        )
    )
    before = run(layer.list_threads(_pagination(), _filter(user="google:stu")))
    assert [t["id"] for t in before.data] == ["t6"]

    run(layer.delete_thread("t6"))

    # Soft-deleted: hidden from listings (sidebar) but the row survives so a
    # restore brings the whole consultation back.
    after = run(layer.list_threads(_pagination(), _filter(user="google:stu")))
    assert after.data == []
    assert run(layer.get_thread_author("t6")) == "google:stu"

    store.restore_thread("t6")
    restored = run(layer.list_threads(_pagination(), _filter(user="google:stu")))
    assert [t["id"] for t in restored.data] == ["t6"]
    assert run(layer.get_thread("t6"))["steps"][0]["output"] == "q"


def test_delete_thread_soft_deletes_documents_and_invokes_hook(layer, store):
    hook = []
    layer.deleted_docs_hook = lambda doc_id, deleted: hook.append((doc_id, deleted))

    store.record_document("dhd", owner_id="google:stu", filename="f.pdf", thread_id="t7")
    run(layer.bind_owner("t7", "google:stu"))
    run(layer.delete_thread("t7"))

    assert store.get_document("dhd")["deleted_at"] is not None
    assert hook == [("dhd", True)]
    # Row survives soft deletion; only listings exclude it.
    assert run(layer.get_thread("t7")) is not None


def test_cm_command_steps_are_filtered_from_restore(layer):
    run(layer.bind_owner("t8", "google:stu"))
    run(
        layer.create_step(
            {
                "id": "s8q",
                "threadId": "t8",
                "type": "user_message",
                "output": "what causes ageing?",
                "metadata": {},
            }
        )
    )
    run(
        layer.create_step(
            {
                "id": "s8a",
                "threadId": "t8",
                "type": "assistant_message",
                "output": "telomere attrition",
                "metadata": {},
            }
        )
    )
    run(
        layer.create_step(
            {
                "id": "s8cm",
                "threadId": "t8",
                "type": "user_message",
                "output": "/cmdelete abc123",
                "metadata": {},
            }
        )
    )

    thread = run(layer.get_thread("t8"))
    outputs = [s["output"] for s in thread["steps"]]
    assert "/cmdelete abc123" not in outputs
    assert set(outputs) == {"what causes ageing?", "telomere attrition"}


# -- feedback ------------------------------------------------------------------


def test_feedback_upsert_and_delete(layer):
    fid = run(layer.upsert_feedback(Feedback(forId="s9", value=1, comment="nice")))
    assert fid

    deleted = run(layer.delete_feedback(fid))
    assert deleted is True
