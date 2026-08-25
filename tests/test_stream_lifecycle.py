"""Stream lifecycle: every async-for over a stream must sit inside aclosing().

Bare ``async for`` never closes its iterator on error/early-exit/cancellation;
the abandoned generators get finalized later by the GC in a *different* task,
where httpx/anyio cleanup raises cancel-scope RuntimeErrors (and can leak
connections). This statically enforces the deterministic-teardown convention.
"""

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# (file, function name) - every streaming consumer must guard its loops
TARGETS = [
    ("rag/generator.py", "chitchat_reply"),
    ("rag/generator.py", "generate_stream"),
    ("rag/generator.py", "_stream_with_retry"),
    ("rag/engine.py", "generate_stream"),
    ("app.py", "_stream_events"),
]


def _parents(tree):
    return {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _guarded_by_aclosing(node, parents, stop):
    """True when an enclosing async-with calls aclosing(...) before the fn root."""
    cur = parents.get(node)
    while cur is not None and cur is not stop:
        if isinstance(cur, ast.AsyncWith):
            for item in cur.items:
                call = item.context_expr
                if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "aclosing":
                    return True
        cur = parents.get(cur)
    return False


def test_every_stream_loop_is_closed_in_task():
    total_guarded = 0
    for rel, func_name in TARGETS:
        path = REPO / rel
        tree = ast.parse(path.read_text(), filename=str(path))
        parents = _parents(tree)

        funcs = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.AsyncFunctionDef) and n.name == func_name
        ]
        assert funcs, f"{rel}: function {func_name} not found"
        fn = funcs[0]

        loops = [n for n in ast.walk(fn) if isinstance(n, ast.AsyncFor)]
        # Only loops consuming the streaming pipeline (not e.g. file scans).
        stream_loops = [n for n in loops if "event" in ast.unparse(n.target) or "data" in ast.unparse(n.target)]
        assert stream_loops, f"{rel}:{func_name} lost its stream loop?"

        unguarded = [
            ast.unparse(n)
            for n in stream_loops
            if not _guarded_by_aclosing(n, parents, fn)
        ]
        assert not unguarded, (
            f"{rel}:{func_name} has stream loops without aclosing(): {unguarded}"
        )
        total_guarded += len(stream_loops)

    assert total_guarded >= len(TARGETS), "guard became vacuous"
