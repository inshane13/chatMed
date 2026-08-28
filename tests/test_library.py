"""Tests for the authenticated document-library HTTP API (R1).

Exercises the FastAPI router mounted on Chainlit's server app:
authentication via the JWT cookie, owner-scoped listings, ownership guards
on every mutation, the retriever soft-delete stamp, and the file-serve route.
"""


import pytest

pytest.importorskip("chainlit.server")

from chainlit.auth import create_jwt  # noqa: E402
from chainlit.server import app as chainlit_app  # noqa: E402
from chainlit.user import User  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import library as library_module  # noqa: E402
import store as store_layer  # noqa: E402


@pytest.fixture
def api(tmp_path, monkeypatch):
    """TestClient with login enabled and an isolated store singleton."""
    monkeypatch.setenv("CHAINLIT_CUSTOM_AUTH", "1")
    monkeypatch.setenv("CHAINLIT_AUTH_SECRET", "x" * 40)
    monkeypatch.setenv("CHATMED_DB_PATH", str(tmp_path / "api.db"))
    old = store_layer._store
    store_layer._store = None
    try:
        yield TestClient(chainlit_app)
    finally:
        store_layer._store = old


@pytest.fixture
def stored(api):
    """Seed the singleton store behind the API (same process/DB as requests)."""
    s = store_layer.get_store()
    s.record_document("mine", owner_id="google:a@b.io", filename="mine.pdf", chunks=4)
    s.record_document(
        "theirs", owner_id="google:other", filename="theirs.pdf", chunks=9
    )
    return s


def _cookies(identifier="google:a@b.io"):
    return {"access_token": create_jwt(User(identifier=identifier))}


def test_anonymous_requests_are_rejected(api):
    assert api.get("/api/library").status_code == 401
    assert api.post("/api/library/mine/delete").status_code == 401


def test_list_library_is_owner_scoped(api, stored):
    docs = api.get("/api/library", cookies=_cookies()).json()["docs"]
    assert [d["filename"] for d in docs] == ["mine.pdf"]

    other = api.get("/api/library", cookies=_cookies("google:other")).json()["docs"]
    assert [d["filename"] for d in other] == ["theirs.pdf"]


def test_delete_restores_and_stamps_retriever(api, stored, monkeypatch):
    calls = []

    class _R:
        @staticmethod
        def set_doc_deleted(doc_id, deleted):
            calls.append((doc_id, deleted))

    class _E:
        def __init__(self):
            self.retriever = _R()

    library_module.bind_engine(_E())
    ck = _cookies()

    assert api.post("/api/library/mine/delete", cookies=ck).status_code == 200
    assert calls == [("mine", True)]
    assert stored.deleted_doc_ids() == ["mine"]

    # Deleted docs drop out of the panel listing.
    docs = api.get("/api/library", cookies=ck).json()["docs"]
    assert docs == []

    assert api.post("/api/library/mine/restore", cookies=ck).status_code == 200
    assert calls[-1] == ("mine", False)
    assert [d["filename"] for d in api.get("/api/library", cookies=ck).json()["docs"]] == [
        "mine.pdf"
    ]


def test_renames_document(api, stored):
    ck = _cookies()
    assert (
        api.post(
            "/api/library/mine/rename", json={"name": "aged.pdf"}, cookies=ck
        ).status_code
        == 200
    )
    assert stored.get_document("mine")["filename"] == "aged.pdf"
    assert (
        api.post("/api/library/mine/rename", json={"name": "  "}, cookies=ck).status_code
        == 400
    )


def test_mutations_reject_foreign_documents(api, stored):
    ck = _cookies()
    assert api.post("/api/library/theirs/delete", cookies=ck).status_code == 404
    assert api.post("/api/library/theirs/restore", cookies=ck).status_code == 404
    assert (
        api.post(
            "/api/library/theirs/rename", json={"name": "x.pdf"}, cookies=ck
        ).status_code
        == 404
    )
    assert stored.get_document("theirs")["deleted_at"] is None


def test_thread_restore_is_scoped_to_owner(api, stored):
    from store import _now

    now = _now()
    for uid, tid in (("google:a@b.io", "ta"), ("google:other", "tb")):
        stored.execute(
            "INSERT INTO threads (id, user_identifier, name, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (tid, uid, "thread", now, now),
        )
    ck = _cookies()
    # Someone else's deleted thread is invisible.
    assert api.post("/api/library/threads/tb/restore", cookies=ck).status_code == 404
    # Missing thread too.
    assert api.post("/api/library/threads/nope/restore", cookies=ck).status_code == 404


def test_file_route_serves_owned_document(api, tmp_path):
    f = tmp_path / "copy.pdf"
    f.write_bytes(b"%PDF-1.4 abc")
    ck = _cookies()
    stored = store_layer.get_store()
    stored.record_document("mine", owner_id="google:a@b.io", filename="mine.pdf")
    stored.execute(
        "UPDATE documents SET stored_path = ? WHERE doc_id = 'mine'", (str(f),)
    )
    r = api.get("/api/library/mine/file", cookies=ck)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert "inline" in r.headers["content-disposition"]
