import asyncio
import glob
import os
import time
import uuid
from contextlib import aclosing
from typing import Dict, List, Optional

import chainlit as cl
from chainlit.types import ThreadDict

import auth as auth_layer
import history as history_layer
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
    bind_log_context,
    citations_invalid_total,
    get_logger,
    install_quiet_unraisable_hook,
    queries_total,
    query_duration_seconds,
    setup_logging,
    start_metrics_server,
)
from rag_engine import (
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

setup_logging()
logger = get_logger("app")

start_metrics_server()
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
    """Attach the resolved chatmed owner to the active chainlit thread.

    chainlit only forwards user_id on authenticated session init; this
    guarantees ownership is bound on our side too (first turn, uploads),
    which the resume authorization and sidebar listing both key off.
    """
    owner = _current_owner_id()
    tid = _thread_id()
    if not owner or not tid or owner.startswith("anon:"):
        return
    try:
        await _data_layer_instance.bind_owner(tid, owner, name)
    except Exception as e:
        logger.debug(f"Thread owner binding skipped ({e})")

# OAuth login (Google) when configured; anonymous session isolation otherwise.
auth_layer.register_oauth()


def setup_telemetry():
    """Initialize OpenTelemetry OTLP batch exporting to Phoenix with safe instrumentation.

    Uses an out-of-process OTLP collector (the phoenix container) instead of an
    in-process Phoenix server, avoiding telemetry thread deadlocks. Instrumentation
    is wrapped in try/except so version mismatches never crash the app.
    """
    if os.getenv("PHOENIX_TRACING_ENABLED", "true").lower() not in ("true", "1", "yes"):
        logger.info("Phoenix tracing disabled via PHOENIX_TRACING_ENABLED")
        return
    try:
        from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:4317")
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(tracer_provider)
        LlamaIndexInstrumentor().instrument()
        logger.info(f"OpenTelemetry traces exporting to Phoenix at {endpoint}")
    except Exception as e:
        logger.warning(f"Telemetry setup failed ({e}); continuing without tracing")


setup_telemetry()

# CSRF hardening: reject cross-site non-navigation requests before they reach
# any route (Fetch-Metadata headers; no-ops outside browsers).
import middleware as middleware_layer

middleware_layer.install_same_site_guard()

# RAG Engine setup (configuration resolved from environment for container networking)
engine = RAGEngine(config=RAGConfig.from_env())

DOCS_DIR = os.getenv("PDF_DIR", "documents")

# Log where each service can be reached (helps find Qdrant/Phoenix UIs).
logger.info(
    f"Service URLs | app=http://localhost:8000 "
    f"qdrant={engine.config.qdrant_url}/dashboard "
    f"phoenix=http://localhost:6006 metrics=http://localhost:9100/metrics"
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
    msg = cl.Message(content=text)
    await msg.send()


async def _index_pdf(pdf_path: str, owner_id: str | None) -> int:
    """Split and index one PDF. Returns the number of chunks."""
    nodes = await asyncio.to_thread(
        engine.load_and_split_pdf, pdf_path, None, owner_id
    )
    await asyncio.to_thread(engine.build_or_load_vectorstore, nodes)
    return len(nodes)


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
    resume_note = (
        f" Previous conversation ({len(restored_history)} messages) was restored."
        if resumed
        else ""
    )

    # 1) Already indexed in Qdrant? (e.g. pre-indexed via index_pdfs.py)
    if engine.has_index():
        try:
            await asyncio.to_thread(engine.load_existing_index)
        except Exception as e:
            logger.warning(f"Could not attach to existing index: {e}")
            await _welcome(
                "A knowledge base exists in the vector database, but it could not "
                "be attached right now (check Qdrant connectivity in the server logs). "
                "You can still attach a PDF (paperclip or drag-and-drop) to add more documents.",
            )
            return
        else:
            stats = engine.index_stats() or {}
            chunks = stats.get("chunks", "?")
            summary_bits = [f"**{chunks} chunks**"]
            sections = stats.get("sections")
            if sections:
                body = sum(
                    count
                    for name, count in sections.items()
                    if name not in ("tail_reference",) and isinstance(count, int)
                )
                tail = sections.get("tail_reference", 0)
                if tail:
                    summary_bits.append(f"{body} content / {tail} reference chunks")
            documents = stats.get("documents") or {}
            doc_names = sorted({entry["name"] for entry in documents.values()})
            if doc_names:
                shown = ", ".join(f"`{name}`" for name in doc_names[:5])
                extra = len(doc_names) - 5
                summary_bits.append(shown + (f" +{extra} more" if extra > 0 else ""))
            await _welcome(
                f"A knowledge base is already loaded from the vector database "
                f"({' · '.join(summary_bits)}). Ask a question below; attach more "
                f"PDFs anytime to add documents.{resume_note}"
            )
            return

    # 2) Preload the mounted documents directory (PRELOAD_KB=true).
    #    Preloaded files form the shared corpus (owner=shared), mirroring
    #    index_pdfs.py's default.
    if _preload_enabled():
        pdfs = _local_pdfs()
        if pdfs:
            all_nodes = []
            indexed = 0
            for pdf in pdfs:
                try:
                    nodes = await asyncio.to_thread(
                        engine.load_and_split_pdf, pdf, None, SHARED_OWNER_ID
                    )
                    all_nodes.extend(nodes)
                    indexed += 1
                except Exception as e:
                    logger.warning(f"Preload failed for {os.path.basename(pdf)}: {e}")
            if not all_nodes:
                await _welcome(
                    "No documents could be parsed from the `documents/` folder. "
                    "Attach a PDF instead."
                )
                return
            try:
                await asyncio.to_thread(engine.build_or_load_vectorstore, all_nodes)
            except Exception:
                logger.exception("Preload indexing failed")
                await _welcome("Documents were parsed but indexing failed. See server logs.")
                return
            cl.user_session.set("document_name", "preloaded knowledge base")
            await _welcome(
                f"Preloaded **{indexed} document(s)** ({len(all_nodes)} chunks) from "
                f"the `{DOCS_DIR}` folder. Ask a question below; attach more PDFs anytime."
            )
            return

    # 3) Nothing to load: point at composer attachments. No modal prompt -
    # uploads arrive as ordinary messages, so the composer never locks and
    # users can type context before/while attaching.
    await _welcome(
        "Nothing is loaded yet. **Attach a PDF** with the paperclip (or drag it "
        "into the chat) to build your knowledge base — or add PDFs to the "
        "`documents/` folder and restart with PRELOAD_KB=true."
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

    Each file gets ONE transient message: an animated "Processing your
    document…" spinner while work runs. Success removes it entirely (the
    caller posts the CTA); failures keep a ✗ bubble with recovery hints.
    Returns structured results ``[{name, chunks, error}]``.
    """
    results = []
    for pdf in attachments:
        note = cl.Message(content="", metadata={"transient": True})
        await note.send()
        spin = _spinner_task(note, "Processing your document…")
        chunks, error = 0, None

        # Retain a content-addressed copy so citations can open the original
        # file later; indexing falls back to the session copy when retention
        # fails. Retention is inside the try so its failures get the same
        # graceful ✗ treatment as parsing/indexing errors.
        try:
            stored_path, sha256 = await asyncio.to_thread(
                store_layer.persist_upload, pdf.path, pdf.name, owner_id
            )
            index_path = stored_path or pdf.path
            chunks = await _index_pdf(index_path, owner_id)
            doc_id = engine.ingestor.stable_doc_id(index_path)
            store_layer.get_store().record_document(
                doc_id,
                owner_id=owner_id or SHARED_OWNER_ID,
                filename=pdf.name,
                stored_path=stored_path,
                sha256=sha256,
                doc_type=engine.config.default_doc_type,
                chunks=chunks,
            )
            cl.user_session.set("document_name", pdf.name)
            await _stop_spinner(spin)
            await _bind_thread_owner()
            await note.remove()  # success leaves no trace; the CTA speaks
        except Exception as e:
            logger.exception(f"Error indexing attachment {pdf.name}")
            await _stop_spinner(spin)
            error = str(e)
            note.content = (
                f"✗ Could not index **{pdf.name}**: {e}\n\n"
                "_If this keeps happening, restart the backing services "
                "(`make infra`) and re-attach the file — indexing rebuilds "
                "automatically after data loss._"
            )
            await note.update()
        results.append({"name": pdf.name, "chunks": chunks, "error": error})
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
            await asyncio.sleep(0.35)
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

    final_answer = "".join(chunks) or "I didn't produce a response. Please try again."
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
            content="You don't have access to this conversation."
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
    metadata = thread.get("metadata") or {}
    if metadata.get("document_name"):
        cl.user_session.set("document_name", metadata["document_name"])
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

    # Correlation: one request id per turn, carried by every structured log
    # line via contextvars (task-scoped, so no cross-turn leakage).
    request_id = uuid.uuid4().hex[:12]
    bind_log_context(
        request_id=request_id,
        session_id=session_id or "unknown",
        owner_id=owner_id,
    )
    logger.info(f"Query received | query={query[:60]}")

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
        if not query.strip():
            # Attach-only turn: a single friendly invitation, only when
            # every file indexed cleanly (failures keep their ✗ guidance).
            if results and all(r["error"] is None for r in results):
                await cl.Message(
                    content="Feel free to ask anything about your document.",
                    metadata={"transient": True},
                ).send()
            return
    elif ignored:
        names = ", ".join(f"`{getattr(el, 'name', 'file')}`" for el in ignored[:3])
        await cl.Message(
            content=f"Only PDF attachments are indexed — skipped {names}."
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
                "No document is indexed yet. **Attach a PDF** with the "
                "paperclip (or drag it into the chat) to add one."
            )
        ).send()
        return

    # Retrieval happens silently; no retrieval UI step is shown. Explicit ACL
    # shares (documents granted to this requester) are merged in by the engine.
    nodes = []
    try:
        extra_doc_ids = (
            store_layer.get_store().granted_doc_ids(owner_id) or None
            if owner_id != SHARED_OWNER_ID
            else None
        )
        nodes = await asyncio.to_thread(
            engine.retrieve, query, session_id, task, owner_id, extra_doc_ids
        )
    except Exception as e:
        logger.exception("Retrieval failed")
        await cl.Message(
            content=f"I couldn't search your documents right now ({e}). Please try again."
        ).send()
        return

    if not nodes:
        await cl.Message(
            content="I couldn't find relevant passages to answer that. "
                    "You can rephrase, or upload a document first if you haven't."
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
            content="I couldn't find sufficiently relevant passages for that "
                    "question in the indexed documents. Try rephrasing, or "
                    "upload a document that covers this topic."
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
    mid = store_layer.get_store().append_message(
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
        response_msg.content = f"{final_answer}\n\n· {len(sources)} sources"
        try:
            await response_msg.update()
        except Exception as e:
            logger.debug(f"Source note update failed ({e})")

    # Feedback capture: thumbs on grounded answers only (never errors).
    if mid is not None and not had_error:
        response_msg.actions = [
            cl.Action(name="fb_up", payload={"mid": mid}, label="👍 Helpful"),
            cl.Action(name="fb_down", payload={"mid": mid}, label="👎 Not helpful"),
        ]
        try:
            await response_msg.update()
        except Exception as e:
            logger.debug(f"Feedback actions not attached ({e})")

    queries_total.inc()
    query_duration_seconds.observe(time.monotonic() - start_time)


@cl.action_callback("fb_up")
@cl.action_callback("fb_down")
async def on_feedback(action: cl.Action):
    """Persist thumbs feedback for the assistant message in the payload."""
    payload = action.payload or {}
    mid = payload.get("mid")
    value = 1 if action.name == "fb_up" else -1
    session_id = _current_session_id()
    ok = False
    if isinstance(mid, int) and session_id:
        ok = store_layer.get_store().set_feedback(session_id, mid, value)
    logger.info(
        f"Feedback received | value={value} message_id={mid} stored={ok}"
    )
    ack = (
        "Thanks — feedback saved."
        if ok
        else "Thanks! (Feedback could not be persisted.)"
    )
    await cl.Message(content=ack).send()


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
