"""Pure metric math for the golden-set harness."""

import pytest

from evals.metrics import (
    abstention_correct,
    citation_precision,
    keyword_coverage,
    mrr,
    recall_at_k,
)

# -- recall -------------------------------------------------------------------

def test_recall_all_expected_present():
    assert recall_at_k([2, 4], [2, 4, 9]) == 1.0


def test_recall_partial():
    assert recall_at_k([2, 4], [2]) == pytest.approx(0.5)


def test_recall_respects_k():
    # Page 2 is at rank 3; with k=1 it is outside the window.
    assert recall_at_k([2], [9, 8, 2], k=1) == 0.0
    assert recall_at_k([2], [9, 8, 2], k=3) == 1.0


def test_recall_empty_expected():
    assert recall_at_k([], [1, 2]) == 0.0


# -- mrr ------------------------------------------------------------------------

def test_mrr_first_rank():
    assert mrr([3], [3, 1, 2]) == 1.0


def test_mrr_second_rank():
    assert mrr([2], [1, 2]) == pytest.approx(0.5)


def test_mrr_missing():
    assert mrr([7], [1, 2, 3]) == 0.0


# -- keyword coverage -------------------------------------------------------------

def test_keyword_coverage_case_insensitive():
    assert keyword_coverage(["Metformin", "500 MG"], "Metformin 500 mg once daily") == 1.0


def test_keyword_coverage_partial():
    assert keyword_coverage(["metformin", "insulin"], "metformin only") == pytest.approx(0.5)


def test_keyword_coverage_empty_keywords():
    assert keyword_coverage([], "anything") == 0.0


# -- citation precision ------------------------------------------------------------

def test_citation_precision_full():
    assert citation_precision("See [p. 2] and [p. 3].", {2, 3}) == 1.0


def test_citation_precision_partial():
    assert citation_precision("See [p. 2] and [p. 9].", {2}) == pytest.approx(0.5)


def test_citation_precision_none_cited_returns_none():
    assert citation_precision("no citations", {1}) is None


# -- abstention ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "expected,got,ok",
    [
        (True, True, True),
        (False, False, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_abstention_correct(expected, got, ok):
    assert abstention_correct(expected, got) is ok
