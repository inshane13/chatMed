"""Abstention gate: config plumbing and the top_retrieval_score helper."""

import pytest

from rag_engine import RAGConfig, top_retrieval_score
from tests.conftest import make_node


def test_top_score_empty():
    assert top_retrieval_score([]) is None


def test_top_score_none_scores_only():
    nodes = [make_node("a"), make_node("b")]
    for n in nodes:
        n.score = None
    assert top_retrieval_score(nodes) is None


def test_top_score_max_of_numeric():
    nodes = [make_node("a"), make_node("b"), make_node("c")]
    nodes[0].score = 0.2
    nodes[1].score = 0.9
    nodes[2].score = 0.4
    assert top_retrieval_score(nodes) == pytest.approx(0.9)


def test_top_score_ignores_non_numeric_and_none():
    nodes = [make_node("a"), make_node("b")]
    nodes[0].score = "high"
    nodes[1].score = None
    assert top_retrieval_score(nodes) is None


def test_top_score_none_for_missing_list():
    assert top_retrieval_score(None) is None


def test_config_default_off():
    cfg = RAGConfig()
    assert cfg.abstention_score is None


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("ABSTENTION_SCORE", "0.25")
    cfg = RAGConfig.from_env()
    assert cfg.abstention_score == pytest.approx(0.25)


def test_config_from_env_unset(monkeypatch):
    monkeypatch.delenv("ABSTENTION_SCORE", raising=False)
    cfg = RAGConfig.from_env()
    assert cfg.abstention_score is None
