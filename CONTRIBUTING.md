# Contributing

Thanks for helping improve ChatPDF. Keep PRs small, focused, and green.

## Setup

```bash
uv sync --group dev          # runtime + test deps
make infra                   # Qdrant + Phoenix containers
make dev                     # app on :8000
```

## Ground rules

1. **Principles** — SOLID where it earns its keep; DRY / KISS / YAGNI always.
   No speculative features ("just in case" code gets deleted on review).
2. **Clean code** — small focused functions, meaningful names, no magic
   numbers (constants or config), consistent error handling, comments only
   when the code can't explain itself.
3. **Style** — `ruff` enforces it: 100-col target, hard fail at 120 (`E501`),
   import order (`I`), bugbear (`B`). Run `make lint` before pushing.
4. **Tests** — every behavior change ships with a test. The suite stubs heavy
   deps in `tests/conftest.py`; prefer pure-logic units over integration
   where possible. Static/AST regressions are used deliberately for modules
   that can't be imported safely in tests.
5. **Streaming discipline** — any consumer of an async generator must wrap it
   in `contextlib.aclosing()` so teardown happens in-task (see
   `tests/test_stream_lifecycle.py`).
6. **Secrets** — never commit `.env`, keys, tokens, or real user data
   (`data/` is gitignored).

## Commits

Conventional Commits:

```
feat: streaming word-by-word token rendering
fix: reset stale qdrant collection cache before rebuild
docs: add architecture overview to README
chore: remove dead badge renderer
```

## Pull requests

- One logical change per PR; rebase on `main`, no merge commits.
- CI must pass: `ruff check .` + `pytest -q` + syntax battery (`make check`).
- Update docs (`README.md`, env table) when behavior or configuration changes.
- New config knobs need a default and an entry in `rag/config.py` docs.

## Local verification checklist

```bash
make check        # compile all modules
make lint         # ruff
make test         # pytest
make eval         # offline golden-set gate (--strict)
```
