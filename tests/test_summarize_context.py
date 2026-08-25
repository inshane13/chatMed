"""Summarize-task ergonomics: deadline selection and config plumbing.

Exhaustive long-document synthesis on 14b-class local models runs minutes;
hitting the interactive 90 s timeout mid-summary wasted the entire
computation. These pin the per-task deadline and the broader summarize
retrieval fallback.
"""

from rag.constants import TASK_QA, TASK_SUMMARIZE
from rag.generator import _generation_deadline


def _config(**overrides):
    from rag.config import RAGConfig

    defaults = {"generation_timeout": 90, "summarize_timeout_seconds": 300}
    defaults.update(overrides)
    return RAGConfig(**defaults)


def test_qa_keeps_interactive_deadline():
    assert _generation_deadline(_config(), TASK_QA) == 90


def test_summarize_gets_long_deadline():
    assert _generation_deadline(_config(), TASK_SUMMARIZE) == 300


def test_summarize_deadline_env_override(monkeypatch):
    monkeypatch.setenv("SUMMARIZE_TIMEOUT_SECONDS", "450")
    from rag.config import RAGConfig

    cfg = RAGConfig.from_env()
    assert _generation_deadline(cfg, TASK_SUMMARIZE) == 450


def test_summarize_fallback_retrieval_is_broader_than_final_k():
    from rag.config import RAGConfig

    cfg = RAGConfig.from_env()
    # Whole-doc context does not always fit; the vector fallback must see
    # far more of the document than the interactive final_k slice.
    assert cfg.summarize_top_k > cfg.final_k
