"""Static checks for modules the test suite never imports.

``app.py`` starts servers and initializes the engine at import time, so no
test executes it. These AST-based checks catch what an import would: typos,
missing imports, and imports of symbols that do not exist in ``rag_engine``
(the exact failure mode of the SAFETY_EMERGENCY NameError).
"""

import ast
import builtins
from pathlib import Path

import rag_engine

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "app.py"

_BUILTINS = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__"}

# Names referenced dynamically / injected by frameworks are rare here; keep an
# explicit escape hatch so future additions don't silently weaken the check.
_ALLOWED_UNBOUND = set()


def _collect_bound_names(tree: ast.AST) -> set:
    """Names bound anywhere in the module (flat approximation of Python scoping).

    Flat-by-design: it cannot prove a runtime NameError, but reliably flags
    typos and genuinely missing imports without false positives from scoping.
    """
    bound = set(_BUILTINS)

    class _Binder(ast.NodeVisitor):
        def visit_Import(self, node):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])

        def visit_ImportFrom(self, node):
            for alias in node.names:
                bound.add(alias.asname or alias.name)

        def visit_ClassDef(self, node):
            bound.add(node.name)
            self.generic_visit(node)

        def _function(self, node):
            bound.add(node.name)
            self.generic_visit(node)

        visit_FunctionDef = _function
        visit_AsyncFunctionDef = _function

        def visit_arg(self, node):
            bound.add(node.arg)

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Store):
                bound.add(node.id)

        def visit_ExceptHandler(self, node):
            if node.name:
                bound.add(node.name)
            self.generic_visit(node)

    _Binder().visit(tree)
    return bound


def test_app_has_no_undefined_names():
    tree = ast.parse(APP_PATH.read_text(), filename=str(APP_PATH))
    bound = _collect_bound_names(tree)
    used = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    unresolved = sorted((used - bound) - _ALLOWED_UNBOUND)
    assert not unresolved, f"app.py references undefined names: {unresolved}"


def test_app_rag_engine_imports_exist():
    tree = ast.parse(APP_PATH.read_text(), filename=str(APP_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "rag_engine":
            missing = [
                alias.name for alias in node.names if not hasattr(rag_engine, alias.name)
            ]
            assert not missing, f"rag_engine does not export: {missing}"


def test_app_parses():
    ast.parse(APP_PATH.read_text(), filename=str(APP_PATH))


def test_app_only_uses_real_chainlit_attributes():
    """Every ``cl.<attr>`` referenced by app.py must exist on the library.

    app.py is never imported by the suite (it starts servers at import
    time), so a wrong attribute like ``cl.ThreadDict`` only explodes when
    chainlit boots. Walk the AST and validate each reference against the
    installed package - this runs against real chainlit, which conftest
    deliberately does not stub.
    """
    import chainlit

    tree = ast.parse(APP_PATH.read_text(), filename=str(APP_PATH))
    used = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "cl"
    }
    assert used, "guard became vacuous: no cl.* references found"
    missing = sorted(attr for attr in used if not hasattr(chainlit, attr))
    assert not missing, f"app.py references non-existent chainlit attrs: {missing}"


def test_uploads_flow_through_composer_not_modal():
    """Uploads must arrive as composer attachments, never an Ask modal.

    Chainlit's Ask* elements lock the composer while pending, which made
    "type context first, upload later" impossible and needed input-lock
    balancing workarounds. Composer attachments arrive as ordinary message
    elements - no lock, no timeout, no failure messaging.
    """
    source = APP_PATH.read_text()
    tree = ast.parse(source)

    # No modal machinery remains anywhere.
    assert "AskFileMessage" not in source
    assert "No file received" not in source
    for gone in ("_ask_and_index_pdf", "_end_input_lock", "on_upload"):
        assert f"def {gone}" not in source
        assert f'"{gone.removeprefix("_")}"' not in source or gone == "_ask_and_index_pdf"

    # on_message inspects message elements for PDFs.
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "_is_pdf_attachment" in functions
    assert "_index_attachments" in functions

    on_message = functions["on_message"]
    on_message_src = ast.get_source_segment(source, on_message) or ""
    assert "message.elements" in on_message_src
    assert "_is_pdf_attachment(el)" in on_message_src

    # Attachment-only turns end early; text turns fall through to RAG.
    assert "_index_attachments(pdfs" in on_message_src


def test_qa_generation_streams_once():
    """Regression guard for the doubled QA generation.

    The QA branch of ``on_message`` used to call
    ``_stream_events(engine.generate_stream(...))`` twice with identical
    arguments, running the full Ollama generation twice per question and
    letting the second stream overwrite the first answer in the UI.
    """
    tree = ast.parse(APP_PATH.read_text(), filename=str(APP_PATH))
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "on_message" in functions

    # engine.generate_stream(...) only - the emergency and chitchat paths use
    # engine.generator.generate_stream(...), whose func.value is not a Name.
    engine_generate_calls = [
        node
        for node in ast.walk(functions["on_message"])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "generate_stream"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "engine"
    ]
    assert len(engine_generate_calls) == 1, (
        "on_message must stream generation exactly once; duplicate calls "
        "re-run the LLM and overwrite the streamed answer"
    )


def test_attach_flow_single_bubble_with_cta():
    """Attach-only turns: one animated bubble per file, zero duplicates.

    The old flow updated each per-file bubble AND re-sent the same lines as
    an aggregate message (identical bubbles twice). Now: animated
    'Processing your document…' state, exactly one final update per file,
    CTA appended inside the last bubble on full success, and indexing turns
    no longer counted as retrieval queries.
    """
    source = APP_PATH.read_text()
    tree = ast.parse(source)
    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    ia_src = ast.get_source_segment(
        source, funcs["_index_attachments"]
    ) or ""
    assert '"Processing your document…"' in ia_src
    assert "_spinner_task(note" in ia_src
    assert "_stop_spinner(spin)" in ia_src
    # Success vanishes entirely; only failures leave a visible bubble.
    assert "await note.remove()" in ia_src
    assert "✓ Indexed" not in ia_src

    # Spinner helper is shared by both flows (DRY), defined exactly once.
    assert source.count("def _spinner_task(") == 1
    stream_src = ast.get_source_segment(
        source, funcs["_stream_events"]
    ) or ""
    assert "_spinner_task(response_msg" in stream_src

    # The duplicate aggregate send is gone for good.
    assert "cl.Message(content=summary)" not in source

    om_src = ast.get_source_segment(source, funcs["on_message"]) or ""
    assert "Feel free to ask anything about your document." in om_src
    # Indexing is not a query: the only two increments left are the RAG tail
    # and the shared emergency/chitchat turn closer.
    assert source.count("queries_total.inc()") == 2


def test_chat_history_wiring():
    """Persistent history: sqlite data layer + resume + transient markers.

    - The data layer is registered via chainlit's factory decorator.
    - on_chat_resume restores memory and authorizes by thread owner.
    - Transient UI states (processing notes, CTA) are marked so the layer
      never persists them into resumed conversations.
    """
    source = APP_PATH.read_text()
    assert "@cl.data_layer" in source
    assert "SQLiteDataLayer(store_layer.get_store())" in source

    tree = ast.parse(source)
    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "on_chat_resume" in funcs
    resume_src = ast.get_source_segment(
        source, funcs["on_chat_resume"]
    ) or ""
    assert "userIdentifier" in resume_src  # authorization check present
    assert "history" in resume_src         # memory restoration present

    # Transient marker applied to processing notes and the CTA message.
    assert source.count('metadata={"transient": True}') >= 2


def test_empty_user_echo_bubble_is_suppressed():
    """Attachment-only sends render an empty user bubble in chainlit.

    UserMessage renders its rounded content box even when the send carried
    no text (the file chip is a sibling above it). We suppress that via
    custom.js; this pins the wiring and the targeted selector so a chainlit
    upgrade that changes the DOM fails loudly here instead of silently
    regressing the UI.
    """
    cfg = (REPO_ROOT / ".chainlit" / "config.toml").read_text()
    assert 'custom_js = "/public/custom.js"' in cfg

    js = (REPO_ROOT / "public" / "custom.js").read_text()
    assert "MutationObserver" in js
    # The selector pair unique to chainlit's user bubble (sourcemap-verified).
    assert "div.bg-accent.rounded-3xl" in js


def test_chat_surface_is_minimal():
    """ChatGPT-style minimalism: nothing but question and streamed answer.

    - No cl.Step / cl.Pdf anywhere: Chainlit renders every Step as an
      avatar + "Used" tool box, which read as clutter (Thinking indicator,
      sources row).
    - Provenance ("routed · safety · sources · ms") is a structured log.
    - Sources surface as one muted italic line inside the answer bubble.
    """
    source = APP_PATH.read_text()
    tree = ast.parse(source)

    # Zero auxiliary UI artifacts in any code path.
    assert "cl.Step" not in source, "Steps render as 'Used' boxes; keep them out of the chat"
    assert "cl.Pdf" not in source

    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    on_message = funcs["on_message"]
    on_message_src = ast.get_source_segment(source, on_message) or ""
    assert "Turn provenance" in on_message_src
    assert "_send_sources_message" not in source

    # Inline source footer inside the same message (display-only).
    assert "· {len(sources)} sources" in on_message_src
