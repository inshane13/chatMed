import asyncio
import glob
import json
import os
import time
from contextlib import aclosing
from typing import Dict, List, Optional

import chainlit as cl
from chainlit.types import ThreadDict

import auth as auth_layer
import history as history_layer
import library as library_layer
import store as store_layer
from citations import (
    cited_sources,
    detect_action_advice,
    validate_citations,
    validate_claims,
)
from observability import (
    abstentions_total,
    action_advice_total,
    citations_invalid_total,
    get_logger,
    install_quiet_unraisable_hook,
    queries_total,
    query_duration_seconds,
    setup_logging,
)
from rag import (
    SAFETY_DOSAGE,
    SAFETY_EMERGENCY,
    SAFETY_NORMAL,
    SHARED_OWNER_ID,
    TASK_CHITCHAT,
    TASK_QA,
    RAGConfig,
    RAGEngine,
    is_low_confidence,
)
from rag.relevance import (
    RELEVANCE_UNKNOWN,
    RelevanceClassifier,
)

setup_logging()
logger = get_logger("app")

install_quiet_unraisable_hook()

# Persistent chat history: local SQLite data layer powers the sidebar and
# resume. Signed-in users get full history; anonymous requesters see none.
_data_layer_instance = history_layer.SQLiteDataLayer(store_layer.get_store())


@cl.data_layer
def _data_layer():
    return _data_layer_instance


def _thread_id() -> Optional[str]:
    try:
        return getattr(cl.context.session, "thread_id", None)
    except Exception:
        return None


async def _bind_thread_owner(name: Optional[str] = None) -> None:
    """Attach the resolved owner to the active chainlit thread.

    ``user_identifier`` stores the email/session identifier (e.g.
    ``google:...`` or ``anon:...``) because both Chainlit's delete ACL
    (``is_thread_author`` compares ``current_user.identifier`` against
    ``get_thread_author``) and the sidebar listing (which resolves the
    persisted-user UUID to this identifier) key off that string.
    """
    owner = _current_owner_id()
    tid = _thread_id()
    if not owner or not tid:
        return
    try:
        await _data_layer_instance.bind_owner(tid, owner, name)
    except Exception as e:
        logger.debug(f"Thread owner binding skipped ({e})")

# OAuth login (Google) when configured; anonymous session isolation otherwise.
auth_layer.register_oauth()

# CSRF hardening: reject cross-site non-navigation requests before they reach
# any route (Fetch-Metadata headers; no-ops outside browsers).
import middleware as middleware_layer

middleware_layer.install_same_site_guard()

# RAG Engine setup (configuration resolved from environment for container networking)
engine = RAGEngine(config=RAGConfig.from_env())
relevance_classifier = RelevanceClassifier(engine.config)

# Library API + soft-delete wiring: the sidebar's HTTP mutations stamp the
# same Qdrant payload flag the retriever filters on, and deleting a chat
# hides its documents from retrieval too.
_library_bound = False
try:
    _data_layer_instance.deleted_docs_hook = engine.retriever.set_doc_deleted
    library_layer.bind_engine(engine)
    _library_bound = True
except Exception as e:  # pragma: no cover - defensive; never crash startup
    logger.warning(f"Library/soft-delete hook binding failed ({e})")

DOCS_DIR = os.getenv("PDF_DIR", "documents")

# Log where each service can be reached (Qdrant dashboard is the main one).
logger.info(
    f"Service URLs | app=http://localhost:8000 "
    f"qdrant={engine.config.qdrant_url}/dashboard"
)


def _current_session_id():
    """Best-effort Chainlit session id; falls back to a stable default."""
    try:
        sid = getattr(cl.user_session, "id", None)
        if sid is None:
            sid = cl.user_session.get("id")
        if sid is None:
            sid = getattr(cl.context.session, "id", None)
        return sid
    except Exception:
        return None


def _current_owner_id() -> str | None:
    """Resolve the requester identity used for retrieval isolation.

    Authenticated users map to their OAuth identifier; without login the
    session degrades to an anonymous owner unless AUTH_REQUIRED refuses it.
    """
    try:
        user = cl.user_session.get("user")
    except Exception:
        user = None
    owner = auth_layer.resolve_owner_id(user, _current_session_id())
    if owner is None and auth_layer.auth_required():
        logger.warning("AUTH_REQUIRED is set but no authenticated user; refusing")
    return owner


def _local_pdfs() -> List[str]:
    """PDFs in the mounted documents directory (recursive, case-insensitive)."""
    seen: Dict[str, str] = {}
    for pattern in ("**/*.pdf", "**/*.PDF"):
        for path in glob.glob(os.path.join(DOCS_DIR, pattern), recursive=True):
            if os.path.isfile(path):
                seen[path] = path
    return sorted(seen)


def _preload_enabled() -> bool:
    return os.getenv("PRELOAD_KB", "false").lower() in ("true", "1", "yes")


async def _welcome(text: str):
    await _push_library()
    msg = cl.Message(content=text)
    await msg.send()


# Plain "I don't know how to answer about that." fallback for queries the
# indexed documents don't support (zero hits or below the abstention score).
_NO_ANSWER_MESSAGE = (
    "I don't know how to answer about that — the documents I have don't "
    "cover it. Try rephrasing, or attach a relevant PDF."
)


_LIBRARY_MARKER = "CM_LIBRARY_PAYLOAD:"


def _library_payload(owner_id: Optional[str]) -> Dict:
    """Sidebar panel snapshot: this requester's documents + deleted chats."""
    store = store_layer.get_store()
    signed_in = bool(owner_id) and not (owner_id or "").startswith("anon:")
    docs = [
        {
            "doc_id": r["doc_id"],
            "filename": r["filename"],
            "chunks": r["chunks"],
            "relevance": r["relevance"],
            "created_at": r["created_at"],
            "deleted": bool(r.get("deleted_at")),
            "thread_id": r.get("thread_id"),
        }
        for r in store.list_documents(owner_id) if owner_id
    ]
    deleted_threads = store.list_deleted_threads(owner_id) if owner_id else []
    return {
        "signed_in": signed_in,
        "docs": docs,
        "deleted_threads": deleted_threads,
    }


async def _push_library() -> None:
    """Push a library snapshot to the frontend sidebar (fire-and-forget).

    Rides an ordinary (transient) assistant message whose content starts with
    a recognizable marker; custom.js renders it into the sidebar and hides the
    bubble. Transient steps are never persisted, so resumed chats stay clean.
    """
    try:
        payload = _library_payload(_current_owner_id())
        await cl.Message(
            content=f"{_LIBRARY_MARKER}{json.dumps(payload)}",
            metadata={"transient": True, "cm_library": True},
        ).send()
    except Exception as e:
        logger.debug(f"Library panel push skipped ({e})")


async def handle_document_command(query: str, owner_id: Optional[str]) -> Optional[str]:
    """Handle hidden ``/cm*`` library commands (anonymous fallback transport).

    Returns ``None`` when the query is not a command (or succeeded silently);
    returns an error string when the command was recognised but could not be
    honoured. Mutations are ownership-checked exactly like the HTTP API.
    """
    q = query.strip()
    if not q.startswith("/cm"):
        return None
    cmd, _, arg = q.partition(" ")
    arg = arg.strip()
    store = store_layer.get_store()

    async def _mark(doc_id: str, deleted: bool) -> None:
        set_deleted = getattr(engine.retriever, "set_doc_deleted", None)
        if set_deleted:
            try:
                await asyncio.to_thread(set_deleted, doc_id, deleted)
            except Exception as e:
                logger.debug(f"Soft-delete payload stamp skipped ({e})")

    if cmd == "/cmdelete":
        if store.document_owner(arg) != owner_id:
            return "I couldn't find that document to remove."
        store.soft_delete_document(arg)
        await _mark(arg, True)
        return None

    if cmd == "/cmrestore":
        if store.document_owner(arg) != owner_id:
            return "I couldn't find that document to restore."
        store.restore_document(arg)
        await _mark(arg, False)
        return None

    if cmd == "/cmrename":
        doc_id, _, name = arg.partition("::")
        doc_id, name = doc_id.strip(), name.strip()
        if not doc_id or not name:
            return "Rename needs a document and a new name."
        if store.document_owner(doc_id) != owner_id:
            return "I couldn't find that document to rename."
        store.rename_document(doc_id, name)
        return None

    if cmd == "/cmthreadrestore":
        row = store.fetchone("SELECT * FROM threads WHERE id = ?", (arg,))
        if row is None or row["user_identifier"] != owner_id:
            return "I couldn't find that chat to restore."
        for doc_id in store.documents_for_thread(arg):
            store.restore_document(doc_id)
            await _mark(doc_id, False)
        store.restore_thread(arg)
        return None

    logger.warning(f"Unknown library command | cmd={cmd}")
    return None


async def _index_pdf(
    pdf_path: str, owner_id: str | None, thread_id: str | None = None
) -> tuple:
    """Split and index one PDF.

    Returns ``(chunk_count, text_sample)`` where the sample is the leading
    text of the first parsed nodes (used by the relevance check).
    """

    def _do_index():
        nodes = engine.load_and_split_pdf(pdf_path, None, owner_id, thread_id)
        engine.build_or_load_vectorstore(nodes)
        sample = "\n".join(
            (getattr(n, "get_content", None)() if callable(getattr(n, "get_content", None)) else (n.text or ""))[:420]
            for n in nodes[:5]
        )[: engine.config.relevance_sample_chars]
        return len(nodes), sample

    return await asyncio.to_thread(_do_index)


async def _attach_thread_index(thread_id: str, resume_note: str = "") -> bool:
    """Attach this thread's vector index when it has stored uploads.

    Returns True when an index was attached or the failure was already
    surfaced (caller should skip the empty-state welcome).
    """
    if not engine.has_index_for_thread(thread_id):
        return False
    try:
        await asyncio.to_thread(engine.load_existing_index)
    except Exception as e:
        logger.warning(f"Could not attach to existing index: {e}")
        await _welcome(
            "I couldn't load your saved documents right now. Please try again "
            "or attach a PDF."
        )
        return True

    await _welcome(
        "Documents ready. Ask me anything about them, or attach a new one anytime."
        f"{resume_note}"
    )
    return True


async def _register_session_files(thread_id: str) -> None:
    """Re-register a resumed thread's PDFs into the current websocket session.

    Chainlit serves elements via ``/project/file/{key}`` from the *active*
    session's files registry. On resume that registry is empty and the stored
    paths point at the previous session's cache, so files 404. Registering
    them again (keyed by the element id / chainlit key) restores the PDFs.
    """
    if not thread_id:
        return
    try:
        session = getattr(cl.context, "session", None)
    except Exception:
        session = None
    if session is None or not getattr(session, "files", None):
        return
    try:
        elements = await _data_layer_instance.get_thread_elements(thread_id)
    except Exception:
        return
    for el in elements:
        key = el.get("chainlit_key") or el.get("id")
        path = el.get("path")
        if not key or not path or not os.path.exists(path):
            continue
        try:
            session.files[key] = {
                "id": key,
                "path": path,
                "name": el.get("name") or os.path.basename(path),
                "type": el.get("mime") or "application/pdf",
                "size": os.path.getsize(path),
            }
        except Exception:
            pass


@cl.on_chat_start
async def on_chat_start():
    session_id = _current_session_id()
    try:
        user = cl.user_session.get("user")
    except Exception:
        user = None

    # Persistence: register the session and restore prior conversation memory
    # so history survives app restarts (best-effort; never blocks startup).
    restored_history: List[Dict[str, str]] = []
    resumed = False
    if session_id:
        store_layer.get_store().touch_session(
            session_id, getattr(user, "identifier", None)
        )
        restored_history = store_layer.get_store().recent_messages(
            session_id, limit=engine.config.history_turns * 2
        )
        resumed = bool(restored_history)
    cl.user_session.set("history", list(restored_history))
    cl.user_session.set("document_name", None)
    # Thread row is created lazily on the first user message or attachment
    # (via _bind_thread_owner) so empty "New consultation" ghosts never appear.
    # Store thread_id for thread-scoped KB isolation.
    thread_id = _thread_id()
    cl.user_session.set("thread_id", thread_id)
    # One-time: migrate legacy UUID-hex thread identifiers to email-based.
    try:
        store_layer.get_store().migrate_thread_identifiers()
    except Exception:
        pass
    resume_note = (
        f" Previous consultation ({len(restored_history)} messages) was restored."
        if resumed
        else ""
    )

    # 1) Already indexed in Qdrant for THIS thread? (e.g. pre-indexed via index_pdfs.py)
    #    New chats start empty; only threads with their own uploads show a KB.
    if await _attach_thread_index(thread_id or "", resume_note):
        return

    # 2) Preload the mounted documents directory (PRELOAD_KB=true).
    #    Preloaded files form the shared corpus (owner=shared), mirroring
    #    index_pdfs.py's default.
    if _preload_enabled():
        pdfs = _local_pdfs()
        if pdfs:
            all_nodes = []
            for pdf in pdfs:
                try:
                    nodes = await asyncio.to_thread(
                        engine.load_and_split_pdf, pdf, None, SHARED_OWNER_ID
                    )
                    all_nodes.extend(nodes)
                except Exception as e:
                    logger.warning(f"Preload failed for {os.path.basename(pdf)}: {e}")
            if not all_nodes:
                await _welcome(
                    "I couldn't read those documents. Please attach a PDF instead."
                )
                return
            try:
                await asyncio.to_thread(engine.build_or_load_vectorstore, all_nodes)
            except Exception:
                logger.exception("Preload indexing failed")
                await _welcome(
                    "Your documents were read but couldn't be saved. Please try again."
                )
                return
            cl.user_session.set("document_name", "preloaded knowledge base")
            await _welcome(
                "Your documents are ready. Ask anything about them below, or "
                "attach more documents at any time."
            )
            return

    # 3) Nothing to load: point at composer attachments. No modal prompt -
    # uploads arrive as ordinary messages, so the composer never locks and
    # users can type context before/while attaching.
    await _welcome(
        "Attach a PDF (paperclip or drag & drop) and I'll learn it before answering."
    )


def _is_pdf_attachment(element) -> bool:
    """True when a message element is a user-attached PDF file."""
    name = (getattr(element, "name", "") or "").lower()
    mime = (getattr(element, "mime", "") or "").lower()
    return mime == "application/pdf" or (
        name.endswith(".pdf") and bool(getattr(element, "path", None))
    )


async def _index_attachments(attachments, owner_id: str | None):
    """Index every attached PDF behind a blinking status bubble.

    Each file gets ONE transient message: an animated "Learning from the
    document…" spinner while work runs. Success removes it entirely (the
    caller posts the CTA); failures keep a ✗ bubble with recovery hints.
    Returns structured results ``[{name, chunks, error}]``.
    """
    thread_id = cl.user_session.get("thread_id")
    results = []
    for pdf in attachments:
        note = cl.Message(content="", metadata={"transient": True})
        await note.send()
        spin = _spinner_task(note, f"Learning from {pdf.name}…")
        chunks, error = 0, None
        relevance = RELEVANCE_UNKNOWN

        # Retain a content-addressed copy so citations can open the original
        # file later; indexing falls back to the session copy when retention
        # fails. Retention is inside the try so its failures get the same
        # graceful ✗ treatment as parsing/indexing errors.
        try:
            stored_path, sha256 = await asyncio.to_thread(
                store_layer.persist_upload, pdf.path, pdf.name, owner_id
            )
            index_path = stored_path or pdf.path
            chunks, sample = await _index_pdf(index_path, owner_id, thread_id)
            doc_id = engine.ingestor.stable_doc_id(index_path)
            if sample:
                try:
                    relevance = await relevance_classifier.classify(sample)
                except Exception:
                    relevance = RELEVANCE_UNKNOWN
            store_layer.get_store().record_document(
                doc_id,
                owner_id=owner_id or SHARED_OWNER_ID,
                filename=pdf.name,
                stored_path=stored_path,
                sha256=sha256,
                doc_type=engine.config.default_doc_type,
                chunks=chunks,
                relevance=relevance,
                thread_id=thread_id,
            )
            cl.user_session.set("document_name", pdf.name)
            await _stop_spinner(spin)
            await _bind_thread_owner(f"Re: {pdf.name}")
            await note.remove()  # success leaves no trace; the CTA speaks
        except Exception as e:
            logger.exception(f"Error indexing attachment {pdf.name}")
            await _stop_spinner(spin)
            error = str(e)
            relevance = RELEVANCE_UNKNOWN
            note.content = (
                f"✗ Could not open **{pdf.name}** for learning: {e}\n\n"
                "_You can try attaching the document again._"
            )
            await note.update()
        results.append(
            {"name": pdf.name, "chunks": chunks, "error": error, "relevance": relevance}
        )
    return results


_THINKING_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


def _spinner_task(msg, label: str):
    """Cycle braille frames + label into a bubble until stopped."""
    async def _spin():
        i = 0
        while True:
            msg.content = f"{_THINKING_FRAMES[i % len(_THINKING_FRAMES)]} {label}"
            try:
                await msg.update()
            except Exception:
                return  # socket gone; final update below is best-effort too
            await asyncio.sleep(0.12)
            i += 1

    return asyncio.create_task(_spin())


async def _stop_spinner(task) -> None:
    """Cancel-safe stop: callable twice, never raises, never leaks the task."""
    if not task.done():
        task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def _stream_events(events, response_msg):
    """Stream answer tokens into the UI word-by-word (ChatGPT-style).

    While waiting for the first token, an animated "Thinking" spinner cycles
    inside the answer bubble itself - no extra avatars, steps, or rows. It
    is cancelled the moment real content arrives so streaming starts clean.
    Reasoning events are consumed but never rendered. Every answer/error
    chunk is pushed immediately via ``stream_token`` so text appears at the
    model's own cadence instead of in batches. Returns ``(answer_text,
    had_error)``; error events are shown inline but flagged so callers keep
    them out of conversation memory.
    """
    chunks: List[str] = []
    had_error = False
    spinner = _spinner_task(response_msg, "Thinking…")

    # aclosing closes the generator chain in THIS task on every exit path -
    # including Chainlit cancelling us mid-token (Stop button) - so httpx
    # cleanup never runs from a GC finalizer task (anyio cancel-scope noise).
    try:
        async with aclosing(events):
            async for event in events:
                if event.kind == "reasoning":
                    continue
                if not chunks and not had_error:
                    # First real token: stop the spinner, start clean.
                    await _stop_spinner(spinner)
                    response_msg.content = ""
                if event.kind == "error":
                    had_error = True
                chunks.append(event.text)
                try:
                    await response_msg.stream_token(event.text)
                except Exception as e:
                    # Final content is set below regardless, so a failed push
                    # only costs live rendering, never correctness.
                    logger.debug(f"Token push failed ({e}); deferring to final update")
    finally:
        await _stop_spinner(spinner)

    final_answer = "".join(chunks) or "The system did not produce a response. Please try again."
    response_msg.content = final_answer
    await response_msg.update()
    return final_answer, had_error


@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict):
    """Restore conversation memory when the user reopens a past chat.

    Authorization mirrors chainlit's socket check (thread owner ≡ resolved
    identity). Only substantive steps were persisted (transient ones are
    filtered at write time), so reconstruction is straightforward.
    """
    owner = _current_owner_id()
    thread_owner = thread.get("userIdentifier")
    if owner is None or (thread_owner and thread_owner != owner):
        await cl.Message(
            content="Access denied to this consultation."
        ).send()
        return

    restored: List[Dict] = []
    for step in sorted(
        thread.get("steps", []), key=lambda s: s.get("createdAt") or ""
    ):
        stype = step.get("type") or ""
        if stype not in ("user_message", "assistant_message"):
            continue
        content = step.get("output")
        if isinstance(content, str) and content.strip():
            restored.append(
                {
                    "role": "user" if stype == "user_message" else "assistant",
                    "content": content,
                }
            )

    cl.user_session.set("history", restored[-12:])
    # Restore thread_id for thread-scoped KB isolation.
    restored_thread_id = thread.get("id")
    cl.user_session.set("thread_id", restored_thread_id)
    metadata = thread.get("metadata") or {}
    if metadata.get("document_name"):
        cl.user_session.set("document_name", metadata["document_name"])
    # Re-attach this thread's vector index so queries work again after
    # switching chats (mimics on_chat_start's index path).
    await _attach_thread_index(restored_thread_id or "")
    # Re-register persisted PDF files into the current websocket session so
    # the frontend can fetch them instead of 404ing on the old session's cache.
    await _register_session_files(restored_thread_id or "")
    await _push_library()
    logger.info(
        f"Chat resumed | thread={thread.get('id')} "
        f"restored_messages={len(restored)}"
    )


@cl.on_message
async def on_message(message: cl.Message):
    query = message.content
    start_time = time.monotonic()
    session_id = _current_session_id()
    history = cl.user_session.get("history", [])
    config = engine.config

    # Authorization boundary: resolve the requester identity up front so every
    # downstream retrieval is scoped to their documents + shared corpus.
    owner_id = _current_owner_id()
    if owner_id is None:
        await cl.Message(
            content="Authentication is required before querying documents. "
                    "Please sign in and try again."
        ).send()
        return

    logger.info(f"Query received | query={query[:60]}")

    # Hidden library commands (anonymous transport): short-circuit before
    # routing/retrieval. The raw user bubble is hidden by custom.js and the
    # sidebar refresh is pushed below.
    if query.strip().startswith("/cm"):
        reply = await handle_document_command(query, owner_id)
        if reply is not None:
            await _push_library()
            if reply:
                await cl.Message(
                    content=reply, metadata={"transient": True}
                ).send()
            return

    # Name + own the thread from its first real question (deterministic,
    # free) so the history sidebar is meaningful immediately.
    if query.strip():
        await _bind_thread_owner(query.strip()[:60])

    # Composer attachments: PDFs arrive as ordinary message elements, so
    # uploads never lock the composer and users can pair context text with a
    # document in one bubble. Index first; if the bubble also carries text,
    # fall through so that text is answered against the fresh content.
    pdfs = [el for el in (message.elements or []) if _is_pdf_attachment(el)]
    ignored = [
        el for el in (message.elements or []) if not _is_pdf_attachment(el)
    ]
    if pdfs:
        results = await _index_attachments(pdfs, owner_id)
        await _push_library()
        if not query.strip():
            # Attach-only turn: a single friendly invitation, only when
            # every file indexed cleanly (failures keep their ✗ guidance).
            if results and all(r["error"] is None for r in results):
                await cl.Message(
                    content="Attached. Ask me anything about it.",
                    metadata={"transient": True},
                ).send()
            return
    elif ignored:
        await cl.Message(
            content="Only PDF documents are supported — some files were skipped."
        ).send()

    # Layer 2: emergency gate short-circuits retrieval and generation.
    safety = (
        engine.generator.classify_safety(query) if config.safety_router else SAFETY_NORMAL
    )
    store_layer.get_store().append_message(session_id, "user", query)
    if safety == SAFETY_EMERGENCY:
        logger.warning(f"Emergency safety gate triggered | query={query[:60]}")
        msg = cl.Message(content="")
        await msg.send()
        answer, _ = await _stream_events(
            engine.generator.generate_stream(
                query, [], history=history, task=TASK_QA, safety=safety
            ),
            msg,
        )
        await _close_simple_turn(query, answer, history, session_id)
        return

    # Layer 1: route the query to a task.
    task, source = await engine.generator.route_task(query)
    logger.info(f"Routed query to task={task} (source={source})")

    has_index = engine.retriever.index is not None

    # Chitchat is answered conversationally without touching the index.
    if task == TASK_CHITCHAT:
        msg = cl.Message(content="")
        await msg.send()
        answer, _ = await _stream_events(
            engine.generator.generate_stream(query, [], history=history, task=TASK_CHITCHAT),
            msg,
        )
        await _close_simple_turn(query, answer, history, session_id)
        return

    if not has_index:
        await cl.Message(
            content=(
                "Please attach a PDF first — use the paperclip or drag one "
                "into the chat."
            )
        ).send()
        return

    # Retrieval happens silently; no retrieval UI step is shown. Explicit ACL
    # shares (documents granted to this requester) are merged in by the engine.
    # thread_id scopes retrieval to this chat session's uploads only.
    nodes = []
    thread_id = cl.user_session.get("thread_id")
    try:
        extra_doc_ids = (
            store_layer.get_store().granted_doc_ids(owner_id) or None
            if owner_id != SHARED_OWNER_ID
            else None
        )
        nodes = await asyncio.to_thread(
            engine.retrieve, query, session_id, task, owner_id, extra_doc_ids, thread_id
        )
    except Exception:
        logger.exception("Retrieval failed")
        await cl.Message(
            content="I couldn't search your documents right now. Please try again."
        ).send()
        return

    if not nodes:
        await cl.Message(
            content=_NO_ANSWER_MESSAGE
        ).send()
        return

    # Abstention gate: when FlashRank reranking is active, a top score below
    # the configured threshold means the corpus likely lacks the answer - say
    # so explicitly instead of letting the model fill gaps.
    if is_low_confidence(
        nodes, config.abstention_score, engine.retriever.reranker is not None
    ):
        abstentions_total.inc()
        logger.info(
            f"Abstaining: top retrieval score below threshold "
            f"{config.abstention_score} | query={query[:60]}"
        )
        await cl.Message(
            content=_NO_ANSWER_MESSAGE
        ).send()
        return

    # Pre-token provenance: routing/safety/retrieval decisions go to structured
    # logs only - the chat surface stays ChatGPT-minimal.
    logger.info(
        f"Turn provenance | routed={task} safety={safety} "
        f"sources={len(nodes)} elapsed_ms="
        f"{int((time.monotonic() - start_time) * 1000)}"
    )

    # Response streaming (sources stay in the engine; nothing shown side-panel)
    response_msg = cl.Message(content="")
    await response_msg.send()

    final_answer, had_error = await _stream_events(
        engine.generate_stream(
            query, nodes=nodes, history=history, session_id=session_id, task=task
        ),
        response_msg,
    )

    # Clean conversation memory: persist reasoning-stripped messages in session state.
    # Error fallbacks are shown to the user but never stored as assistant memory.
    history.append({"role": "user", "content": query})
    if not had_error:
        history.append({"role": "assistant", "content": final_answer})
    cl.user_session.set("history", history[-12:])

    # Citation chain (Design 4 §3/§22): verify [p. X]/[Title, p. X] references
    # against the pages actually retrieved, then surface clickable sources
    # (verified citations listed first).
    sources = _source_entries(nodes, limit=32)
    cited = {(c["document"], c["page"]) for c in cited_sources(final_answer, nodes)}
    if cited:
        # Stable sort keeps document order inside each partition.
        sources = sorted(
            sources, key=lambda s: (s["document"], s["page"]) not in cited
        )
    sources = sources[:8]
    # R2: one clickable PDF chip per cited document rides the answer message
    # itself (chainlit serves it via /project/file/... from the session cache).
    await _attach_citation_files(response_msg, sources, nodes)
    report = validate_citations(final_answer, retrieved_pages(nodes))
    if report.invalid:
        citations_invalid_total.inc(len(report.invalid))
        logger.warning(
            f"Citation validation found {len(report.invalid)} unavailable page ref(s): "
            f"{sorted(report.invalid)}"
        )

    # Action-advice heuristic: directive clinical language outside the
    # dosage-caution flow is a review signal, never a blocker.
    action_hits = detect_action_advice(final_answer)
    if action_hits and safety != SAFETY_DOSAGE:
        action_advice_total.inc()
        logger.warning(
            f"Action-advice heuristic flagged {len(action_hits)} phrase(s): "
            f"{action_hits}"
        )

    # Claim-level pass: numeric statements without any page ref are a review
    # signal (deterministic heuristic, aggregate badge only).
    claims = validate_claims(final_answer)
    if claims.has_findings:
        logger.warning(
            f"{claims.uncited_numeric} numeric claim(s) lack page citations | "
            f"samples={claims.uncited_numeric_samples}"
        )

    db_sources = sources
    db_sources.append({
        "_stats": {
            "claims_total": claims.total,
            "claims_cited": claims.cited,
            "uncited_numeric": claims.uncited_numeric,
            "action_flags": len(action_hits),
        }
    })
    store_layer.get_store().append_message(
        session_id,
        "assistant",
        final_answer,
        had_error=had_error,
        sources=db_sources,
    )
    # Inline provenance: one muted line inside the answer bubble itself -
    # no extra avatars, steps, or source cards on the chat surface. The
    # footer is display-only: memory, citations, and the DB store the
    # clean answer.
    if sources:
        label = "cited sources" if cited else "sources"
        response_msg.content = f"{final_answer}\n\n· {len(sources)} {label}"
        try:
            await response_msg.update()
        except Exception as e:
            logger.debug(f"Source note update failed ({e})")

    queries_total.inc()
    query_duration_seconds.observe(time.monotonic() - start_time)


async def _attach_citation_files(message, sources, nodes) -> int:
    """Attach one clickable PDF chip per cited document (R2).

    Each cited source becomes a ``cl.File`` element on the answer message,
    served by chainlit from the session cache (``/project/file/{key}``) using
    the persisted upload copy, so the original PDF is one click away. Preloaded
    / shared-corpus nodes without a store record fall back to their own
    ``source`` path. Returns how many chips were attached.
    """
    store = store_layer.get_store()
    doc_ids = {
        (n.metadata.get("document_name") or "Unknown"): n.metadata.get("doc_id")
        for n in nodes
    }
    source_paths = {
        (n.metadata.get("document_name") or "Unknown"): n.metadata.get("source")
        for n in nodes
    }
    attached = 0
    for entry in sources:
        doc_name = entry["document"]
        doc_id = doc_ids.get(doc_name) or ""
        rec = store.get_document(doc_id) if doc_id else None
        path = (rec or {}).get("stored_path") or source_paths.get(doc_name)
        if not path or not os.path.isfile(path):
            continue
        filename = (rec or {}).get("filename") or os.path.basename(path)
        try:
            element = cl.File(name=filename, path=path, mime="application/pdf")
            await element.send(for_id=message.id, persist=True)
            attached += 1
        except Exception as e:
            logger.debug(f"Citation file skipped for {doc_name} ({e})")
    return attached


async def _close_simple_turn(query: str, answer: str, history, session_id):
    """Shared tail for non-RAG turns (emergency / chitchat): memory + persistence."""
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": answer})
    cl.user_session.set("history", history[-12:])
    store_layer.get_store().append_message(session_id, "assistant", answer)
    queries_total.inc()


def retrieved_pages(nodes) -> set:
    """Distinct integer page numbers among the retrieved nodes."""
    return {
        n.metadata.get("page_number")
        for n in nodes
        if isinstance(n.metadata.get("page_number"), int)
    }


def _source_entries(nodes, limit: int = 8) -> List[Dict]:
    """(document, page) pairs in document order for provenance logging."""
    entries: List[Dict] = []
    seen = set()
    for node in sorted(
        nodes,
        key=lambda n: (
            n.metadata.get("page_number", 9999),
            n.metadata.get("chunk_index", 9999),
        ),
    ):
        doc = node.metadata.get("document_name") or "Unknown"
        page = node.metadata.get("page_number")
        key = (doc, page)
        if key in seen:
            continue
        seen.add(key)
        entries.append({"document": doc, "page": page})
        if len(entries) >= limit:
            break
    return entries
