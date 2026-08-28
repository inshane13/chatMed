"""HTTP API for the sidebar document library (signed-in users).

The library panel itself is rendered from server-pushed snapshots (see
``app._push_library``) so every session sees it, but mutations run through
this authenticated API: Chainlit's JWT cookie (``access_token``) is resolved
to a persisted user and every write re-checks document ownership, so one
account can never delete or rename another's document.

Anonymous sessions skip this API and fall back to hidden ``/cm*`` composer
commands handled in ``app.handle_document_command``.
"""

import os
from typing import Annotated, Any

from chainlit.auth import get_current_user
from chainlit.server import app
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import store as store_layer
from observability import get_logger

logger = get_logger("library")

router = APIRouter(prefix="/api/library", tags=["library"])

# Injected by app.py once the RAG engine exists; used to stamp/clear the
# soft-delete payload flag on a document's vectors when the DB row changes.
_set_doc_deleted = None  # callable(doc_id: str, deleted: bool) -> bool


def bind_engine(engine) -> None:
    """Attach the retriever's soft-delete hook (called after engine init)."""
    global _set_doc_deleted
    _set_doc_deleted = getattr(engine.retriever, "set_doc_deleted", None)
    logger.debug("Library API bound to retriever soft-delete hook")


_CurrentUserDep = Annotated[Any, Depends(get_current_user)]


async def _current_owner(dep_user: _CurrentUserDep) -> str:
    """Resolve the requester's owner id from the JWT cookie (401 otherwise)."""
    if dep_user is None or not getattr(dep_user, "identifier", None):
        raise HTTPException(status_code=401, detail="Authentication required")
    return str(dep_user.identifier)


_OwnerDep = Annotated[str, Depends(_current_owner)]


def _owned_doc_or_404(owner_id: str, doc_id: str) -> dict:
    rec = store_layer.get_store().get_document(doc_id)
    if rec is None or rec["owner_id"] != owner_id:
        raise HTTPException(status_code=404, detail="Document not found")
    return rec


def _visible_doc_or_404(owner_id: str, doc_id: str) -> dict:
    """Owner or explicitly-shared documents may be read (citation links)."""
    rec = store_layer.get_store().get_document(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Document not found")
    if rec["owner_id"] == owner_id or doc_id in (
        store_layer.get_store().granted_doc_ids(owner_id)
    ):
        return rec
    raise HTTPException(status_code=404, detail="Document not found")


def _doc_payload(rec: dict) -> dict:
    return {
        "doc_id": rec["doc_id"],
        "filename": rec["filename"],
        "chunks": rec["chunks"],
        "relevance": rec["relevance"],
        "created_at": rec["created_at"],
        "deleted": bool(rec.get("deleted_at")),
        "thread_id": rec.get("thread_id"),
    }


@router.get("")
async def list_library(owner_id: str = Depends(_current_owner)):  # noqa: B008
    docs = [
        _doc_payload(r)
        for r in store_layer.get_store().list_documents(owner_id)
    ]
    threads = store_layer.get_store().list_deleted_threads(owner_id) or []
    return {"docs": docs, "deleted_threads": threads}


@router.post("/{doc_id}/delete")
async def delete_document(
    doc_id: str, owner_id: _OwnerDep
):
    _owned_doc_or_404(owner_id, doc_id)
    store_layer.get_store().soft_delete_document(doc_id)
    if _set_doc_deleted:
        _set_doc_deleted(doc_id, True)
    logger.info(f"Document soft-deleted via API | doc={doc_id[:8]} owner={owner_id}")
    return {"success": True}


@router.post("/{doc_id}/restore")
async def restore_document(
    doc_id: str, owner_id: _OwnerDep
):
    _owned_doc_or_404(owner_id, doc_id)
    store_layer.get_store().restore_document(doc_id)
    if _set_doc_deleted:
        _set_doc_deleted(doc_id, False)
    logger.info(f"Document restored via API | doc={doc_id[:8]} owner={owner_id}")
    return {"success": True}


class RenameBody(BaseModel):
    name: str


@router.post("/{doc_id}/rename")
async def rename_document(
    doc_id: str,
    body: RenameBody,
    owner_id: _OwnerDep,
):
    name = (body.name or "").strip()
    if not name or len(name) > 255:
        raise HTTPException(status_code=400, detail="Invalid name")
    _owned_doc_or_404(owner_id, doc_id)
    store_layer.get_store().rename_document(doc_id, name)
    return {"success": True}


class ShareBody(BaseModel):
    email: str


@router.post("/{doc_id}/share")
async def share_document(
    doc_id: str,
    body: ShareBody,
    owner_id: _OwnerDep,
):
    email = (body.email or "").strip().lower()
    if "@" not in email:
        raise HTTPException(status_code=400, detail="Invalid email")
    _owned_doc_or_404(owner_id, doc_id)
    # The project authenticates via Google OAuth, so recipients map to the
    # same ``google:<email>`` owner id used everywhere else.
    store_layer.get_store().grant_access(doc_id, f"google:{email}")
    return {"success": True}


@router.get("/{doc_id}/file")
async def serve_document_file(
    doc_id: str, owner_id: _OwnerDep
):
    rec = _visible_doc_or_404(owner_id, doc_id)
    path = rec.get("stored_path")
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'inline; filename="{os.path.basename(path)}"'
            )
        },
    )


@router.post("/threads/{thread_id}/restore")
async def restore_thread(
    thread_id: str, owner_id: _OwnerDep
):
    row = store_layer.get_store().fetchone(
        "SELECT * FROM threads WHERE id = ?", (thread_id,)
    )
    if row is None or row["user_identifier"] != owner_id:
        raise HTTPException(status_code=404, detail="Thread not found")
    for doc_id in store_layer.get_store().documents_for_thread(thread_id):
        store_layer.get_store().restore_document(doc_id)
        if _set_doc_deleted:
            _set_doc_deleted(doc_id, False)
    store_layer.get_store().restore_thread(thread_id)
    logger.info(f"Thread restored via API | thread={thread_id[:8]} owner={owner_id}")
    return {"success": True}


# Attach to the running Chainlit FastAPI app (same-origin requests pass the
# Fetch-Metadata guard installed in middleware.py). Chainlit registers an SPA
# catch-all (`/{full_path:path}`) *behind* its own router, but any router we
# append afterwards would lose that race — Starlette matches routes in order —
# so the newly added routes are spliced to the front of the app's route table.
_ATTACHED = False


def _attach() -> None:
    global _ATTACHED
    if _ATTACHED:
        return
    _ATTACHED = True
    count = len(app.routes)
    app.include_router(router)
    inserted = list(app.routes[count:])
    del app.routes[count:]
    for route in reversed(inserted):
        app.routes.insert(0, route)
    logger.debug(f"Library API routes attached | routes={len(inserted)}")


_attach()
