"""Unit tests for the quiet-unraisable-hook GC-noise filter.

Long LLM streams cancelled mid-flight orphan httpcore cleanup coroutines;
the interpreter reports them via ``sys.unraisablehook`` as "Exception
ignored in: <coroutine ...>" plus anyio cancel-scope RuntimeErrors. The
hook demotes exactly that family to debug logs and forwards everything
else untouched.
"""

import sys
import types

import observability
from observability import install_quiet_unraisable_hook


async def _agen():
    yield 1


def _make_unraisable(obj, exc):
    return types.SimpleNamespace(exc_value=exc, object=obj)


def _install_with_sink(monkeypatch):
    """Install the hook with a recording 'previous' hook; returns the sink."""
    forwarded = []
    # Patch the real seam FIRST so install() captures our sink as the
    # previous hook, whatever state earlier suites left behind.
    monkeypatch.setattr(sys, "unraisablehook", forwarded.append)
    install_quiet_unraisable_hook()
    return forwarded


def test_install_replaces_and_is_idempotent(monkeypatch):
    monkeypatch.setattr(sys, "unraisablehook", lambda u: None)

    install_quiet_unraisable_hook()
    installed = sys.unraisablehook
    assert installed is observability._quiet_unraisable_hook

    install_quiet_unraisable_hook()  # second call must not stack wrappers
    assert sys.unraisablehook is installed


def test_suppresses_abandoned_async_generator_runtime_error(monkeypatch):
    forwarded = _install_with_sink(monkeypatch)

    sys.unraisablehook(
        _make_unraisable(
            _agen(),
            RuntimeError("Attempted to exit cancel scope in a different task"),
        )
    )
    assert forwarded == []  # suppressed, never forwarded

    # Non-matching family still reaches the previous hook.
    other = _make_unraisable(ValueError("x"), ValueError("boom"))
    sys.unraisablehook(other)
    assert other in forwarded


def test_generator_exit_style_noise_is_suppressed(monkeypatch):
    forwarded = _install_with_sink(monkeypatch)

    ag = _agen()
    try:
        sys.unraisablehook(_make_unraisable(ag, RuntimeError("ignored GeneratorExit")))
    finally:
        ag.aclose()  # deterministic teardown of the probe generator

    assert forwarded == []


def test_non_runtime_error_still_forwarded(monkeypatch):
    forwarded = _install_with_sink(monkeypatch)

    unraisable = _make_unraisable(_agen(), TypeError("real bug"))
    sys.unraisablehook(unraisable)

    assert unraisable in forwarded


def test_plain_object_runtime_error_still_forwarded(monkeypatch):
    forwarded = _install_with_sink(monkeypatch)

    unraisable = _make_unraisable(object(), RuntimeError("not stream related"))
    sys.unraisablehook(unraisable)

    assert unraisable in forwarded
