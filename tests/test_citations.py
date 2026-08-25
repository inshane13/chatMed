"""Tests for the citation validator (Design 4 §3/§22)."""

import pytest

from citations import CitationReport, extract_page_refs, validate_citations

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def test_extract_page_refs_prompt_format():
    text = "The ALT was 72 U/L [p. 12] while creatinine stayed normal [p. 3]."
    assert extract_page_refs(text) == {12, 3}


def test_extract_page_refs_variants():
    text = "[p12] and [p. 7] and [page 4] and [P. 9]"
    assert extract_page_refs(text) == {12, 7, 4, 9}


def test_extract_ignores_bare_bracket_numbers():
    # Footnote-style refs must not produce false citation alarms.
    assert extract_page_refs("as shown in [1] and [2], see also [23]") == set()


def test_extract_empty_or_none():
    assert extract_page_refs("") == set()
    assert extract_page_refs("no citations here at all") == set()


def test_extract_deduplicates():
    assert extract_page_refs("[p. 5] again [p. 5]") == {5}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validate_splits_valid_and_invalid():
    report = validate_citations("a [p. 1] b [p. 2] c [p. 99]", retrieved_pages={1, 2})

    assert report.refs == {1, 2, 99}
    assert report.valid == {1, 2}
    assert report.invalid == {99}
    assert report.grounded_ratio == pytest.approx(2 / 3)


def test_validate_no_refs_gives_none_ratio():
    report = validate_citations("nothing cited", retrieved_pages={1})

    assert report.refs == set()
    assert report.grounded_ratio is None


def test_validate_all_valid():
    report = validate_citations("[p. 4] and [p. 5]", retrieved_pages={4, 5, 6})

    assert report.grounded_ratio == 1.0


def test_validate_handles_none_pages_iterable():
    report = validate_citations("[p. 2]", None)

    assert report.valid == set()
    assert report.invalid == {2}


# ---------------------------------------------------------------------------
# Report dataclass
# ---------------------------------------------------------------------------


def test_report_is_a_plain_dataclass():
    r = CitationReport()
    assert r.refs == set() and r.valid == set() and r.invalid == set()
