"""Multi-document citations, cited-source extraction, action-advice heuristic."""

from citations import (
    cited_sources,
    detect_action_advice,
    extract_doc_page_refs,
)
from tests.conftest import make_node

# -- extract_doc_page_refs ---------------------------------------------------

def test_extract_doc_refs_basic():
    text = "Sepsis protocol says [Sepsis Pathway, p. 3] and [Anticoagulation Notes, p. 12]."
    refs = extract_doc_page_refs(text)
    assert ("Sepsis Pathway", 3) in refs
    assert ("Anticoagulation Notes", 12) in refs


def test_extract_doc_refs_case_and_page_word():
    refs = extract_doc_page_refs("see [Guide, PAGE 4] please")
    assert refs == [("Guide", 4)]


def test_extract_doc_refs_empty():
    assert extract_doc_page_refs("") == []
    assert extract_doc_page_refs("no citations here [1]") == []


def test_plain_page_ref_not_double_counted_as_doc_ref():
    # [p. 2] has no title before the comma, so it is not a doc ref.
    assert extract_doc_page_refs("[p. 2]") == []


# -- cited_sources ------------------------------------------------------------

def _nodes():
    return [
        make_node("alpha body", doc="Alpha Doc.pdf", page=1, chunk=0),
        make_node("alpha p2", doc="Alpha Doc.pdf", page=2, chunk=0),
        make_node("beta p5", doc="Beta Report.pdf", page=5, chunk=0),
    ]


def test_cited_sources_doc_form_matches_by_title():
    answer = "Findings: [Alpha Doc.pdf, p. 2] confirms it."
    out = cited_sources(answer, _nodes())
    assert {"document": "Alpha Doc.pdf", "page": 2} in out


def test_cited_sources_fuzzy_title_match():
    answer = "[alpha doc, p. 1]"
    out = cited_sources(answer, _nodes())
    assert {"document": "Alpha Doc.pdf", "page": 1} in out


def test_cited_sources_ignores_unknown_title_or_page():
    answer = "[Unknown Doc, p. 9] [Alpha Doc.pdf, p. 99]"
    assert cited_sources(answer, _nodes()) == []


def test_cited_sources_bare_page_refs_map_to_all_docs_with_page():
    answer = "Evidence at [p. 2]."
    out = cited_sources(answer, _nodes())
    assert out == [{"document": "Alpha Doc.pdf", "page": 2}]


def test_cited_sources_ordered_unique():
    answer = (
        "[Beta Report.pdf, p. 5] then [Beta Report.pdf, p. 5] again "
        "and also [p. 1]."
    )
    out = cited_sources(answer, _nodes())
    docs = [(c["document"], c["page"]) for c in out]
    assert docs[0] == ("Beta Report.pdf", 5)
    assert docs.count(("Beta Report.pdf", 5)) == 1
    assert ("Alpha Doc.pdf", 1) in docs


def test_cited_sources_no_nodes_no_output():
    assert cited_sources("[Anything, p. 1]", []) == []


# -- detect_action_advice ------------------------------------------------------

def test_flags_directive_phrases():
    for phrase in [
        "you should take 500 mg twice daily",
        "You must stop taking warfarin immediately",
        "increase your dose to 10 units",
    ]:
        hits = detect_action_advice(f"Based on my analysis, {phrase}.")
        assert hits, phrase


def test_flags_take_with_dose():
    hits = detect_action_advice("Take 200 mg of ibuprofen.")
    assert len(hits) == 1
    assert "mg" in hits[0]


def test_clean_informational_text_not_flagged():
    clean = (
        "The document states that the recommended dose is 5 mg/kg every 8 hours "
        "(p. 3). Interpretation: this suggests close monitoring is expected. "
        "Consult your treating clinician before any changes."
    )
    assert detect_action_advice(clean) == []


def test_empty_text_safe():
    assert detect_action_advice("") == []
    assert detect_action_advice(None) == []


# -- prompt content (fact vs interpretation vs action; multi-doc format) ------

def test_qa_prompt_requests_interpretation_labels_and_multi_doc_cites():
    from rag_engine import DOCUMENT_QA_PROMPT

    assert 'Interpretation:' in DOCUMENT_QA_PROMPT
    assert '[Document title, p. X]' in DOCUMENT_QA_PROMPT
    assert 'Never give personalized medical instructions' in DOCUMENT_QA_PROMPT


def test_compare_prompt_requests_doc_attributed_citations():
    from rag_engine import DOCUMENT_COMPARE_PROMPT

    assert '[Document title, p. X]' in DOCUMENT_COMPARE_PROMPT
    assert 'Interpretation:' in DOCUMENT_COMPARE_PROMPT


# -- claim decomposition + numeric validation ---------------------------------

from citations import decompose_claims, validate_claims  # noqa: E402


def test_decompose_binds_refs_per_sentence():
    answer = "The bundle requires 30 mL/kg [p. 2]. Interpretation: timing is critical."
    claims = decompose_claims(answer)
    assert len(claims) == 2
    assert claims[0]["pages"] == [2]
    assert claims[1]["pages"] == []


def test_decompose_counts_doc_form_refs():
    answer = "Warfarin is held 5 days [Anticoag Notes, p. 1] before surgery."
    claims = decompose_claims(answer)
    assert claims[0]["pages"] == [1]


def test_validate_flags_uncited_numeric_claim():
    cited = "The dose listed is 500 mg [p. 1]."
    report = validate_claims(cited)
    assert report.total == 1
    assert report.cited == 1
    assert report.uncited_numeric == 0

    uncited = "The typical starting value is 12 mmol/L in these patients."
    report = validate_claims(uncited)
    assert report.total == 1
    assert report.cited == 0
    assert report.uncited_numeric == 1
    assert "mmol/L" in report.uncited_numeric_samples[0]


def test_validate_ignores_non_numeric_uncited_sentences():
    report = validate_claims("Interpretation: the pathway implies close monitoring.")
    assert report.uncited_numeric == 0
    assert report.has_findings is False


def test_validate_handles_empty_and_disclaimer_text():
    from rag_engine import DEFAULT_DISCLAIMER_TEXT

    empty = validate_claims("")
    assert empty.total == 0

    disclaimer = validate_claims(
        f"Answer body here.\n\n---\n\n{DEFAULT_DISCLAIMER_TEXT}"
    )
    # Disclaimer has no numeric clinical units -> nothing flagged.
    assert disclaimer.has_findings is False


def test_numeric_regex_units_matrix():
    positives = [
        "give 30 mL/kg", "value of 4.2 mmol/L", "hold for 5 days",
        "recheck within 48 hours", "BP target below 130 mmHg",
        "concentration 96%", "weight-based 5 mcg/kg",
    ]
    for text in positives:
        from citations import _NUMERIC_FACT_RE

        assert _NUMERIC_FACT_RE.search(text), text
    from citations import _NUMERIC_FACT_RE

    assert not _NUMERIC_FACT_RE.search("in 1966 the final was played")
    assert not _NUMERIC_FACT_RE.search("section three covers dosing")
