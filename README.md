# chatMed

Chat with your medical books: Docling-powered ingestion, hybrid (dense + sparse)
retrieval with reranking, and streaming DeepSeek-R1 answers through a Chainlit
UI — fully local.

## Architecture

```
 Browser ── Chainlit (app.py, :8000)
              │
              ├── auth.py            Google OAuth (optional) / anonymous sessions
              ├── middleware.py      CSRF / Fetch-Metadata guard
              ├── store.py           SQLite: documents, messages, feedback (data/)
              │
              └── rag_engine ── rag/
                    ├── engine.py      retrieve → rerank → generate orchestration
                    ├── retriever.py   hybrid search + FlashRank + ACL filters (Qdrant)
                    ├── generator.py   Ollama streaming, task routing, retries
                    ├── ingestor.py    Docling PDF parsing → nodes
                    ├── prompts.py     per-task system prompts
                    ├── redaction.py   optional PHI scrubbing
                    ├── config.py      pydantic settings from env
                    └── observability  structlog · Prometheus :9100 · Phoenix traces
```

Backing services run via Docker (`compose.dev.yaml`): **Qdrant** (:6333) for vectors,
**Phoenix** (:6006) for traces. **Ollama** (:11434) runs on the host.

## Quickstart

```bash
make dev          # infra + readiness gates + Chainlit on http://localhost:8000
```

First run pulls the models it needs (`make models` does this idempotently):

- `deepseek-r1:14b` — primary LLM (QA / summarize / extract)
- `qwen2.5:3b` — fast router + chitchat model
- `nomic-embed-text` — embeddings

Then attach a PDF with the paperclip (or drop one into `documents/` and set
`PRELOAD_KB=true` before starting).

## Make targets

| Target | Purpose |
|---|---|
| `make dev` | Full stack up + app on :8000 |
| `make infra` / `infra-down` | Qdrant + Phoenix containers up/down |
| `make qdrant-ready` | Block until Qdrant answers `/readyz` |
| `make ollama-up` / `models` | Ensure server reachable / pull expected models |
| `make test` | pytest suite |
| `make check` / `lint` | Syntax-check every module / ruff |
| `make eval` | Offline golden-set retrieval eval (--mock --strict) |
| `make eval-live` | Eval against live Qdrant + embeddings |
| `make index` | Batch-index `documents/` into Qdrant (incremental) |
| `make smoke` | Playwright browser smoke harness |

## Configuration

All configuration is environment-driven (`rag/config.py`, `.env`). Highlights:

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_LLM_MODEL` | `deepseek-r1:14b` | Primary generation model |
| `GENERATION_TIMEOUT_SECONDS` | `90` | Interactive-task deadline |
| `SUMMARIZE_TIMEOUT_SECONDS` | `300` | Long-document summarize deadline |
| `NUM_CTX` | `32768` | LLM context window |
| `SUMMARIZE_TOP_K` | `24` | Retrieval breadth when whole-doc context doesn't fit |
| `INITIAL_K` / `FINAL_K` | `20` / `5` | Candidate pool / post-rerank depth |
| `PHOENIX_TRACING_ENABLED` | `true` | OTLP trace export to Phoenix |

See `rag/config.py` for the complete list.

## Testing & evaluation

```bash
uv run pytest -q                      # unit suite (heavy deps stubbed)
uv run python -m evals.run_eval --mock --strict            # offline metrics gate
uv run python -m evals.run_eval --retrieval-only --index-corpus --strict   # live retrieval
```

Golden datasets live in `evals/dataset.jsonl` / `evals/corpus.jsonl`.

## Security notes

Google OAuth is enabled automatically when configured; otherwise sessions are
anonymous-but-isolated. PHI redaction during ingestion is available via the
`phi` extra. See [SECURITY.md](SECURITY.md) for disclosure policy.

## License

[MIT](LICENSE)
