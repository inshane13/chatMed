"""Pure evaluation metrics for the RAG golden-set harness (no I/O).

Every function is deterministic and unit-tested; run_eval.py is a thin CLI
over these. Metrics follow the reviewer-requested set: Recall@K, MRR,
keyword coverage, citation precision, and abstention correctness.
"""

from typing import Iterable, Optional, Sequence, Set


def recall_at_k(expected_pages: Sequence[int], retrieved_pages: Iterable[int], k: Optional[int] = None) -> float:
    """Fraction of expected pages present among the top-k retrieved pages."""
    expected = {p for p in expected_pages if p is not None}
    if not expected:
        return 0.0
    retrieved_list = list(retrieved_pages)
    if k is not None:
        retrieved_list = retrieved_list[:k]
    hits = expected & set(retrieved_list)
    return len(hits) / len(expected)


def mrr(expected_pages: Sequence[int], ranked_pages: Sequence[int]) -> float:
    """1/rank of the first relevant page in the ranking; 0.0 when absent."""
    expected = {p for p in expected_pages if p is not None}
    for rank, page in enumerate(ranked_pages, start=1):
        if page in expected:
            return 1.0 / rank
    return 0.0


def keyword_coverage(keywords: Sequence[str], answer_text: str) -> float:
    """Fraction of case keywords found in the generated answer (case-insensitive)."""
    if not keywords:
        return 0.0
    haystack = (answer_text or "").lower()
    hits = sum(1 for kw in keywords if str(kw).lower() in haystack)
    return hits / len(keywords)


def citation_precision(answer_text: str, retrieved_pages: Set[int]) -> Optional[float]:
    """Fraction of cited pages backed by retrieval; None when nothing cited.

    Thin wrapper over citations.validate_citations so evals and production
    share one definition of a bad citation.
    """
    from citations import validate_citations

    report = validate_citations(answer_text or "", retrieved_pages or set())
    return report.grounded_ratio


def abstention_correct(expected_abstention: bool, abstained: bool) -> bool:
    """True when the abstain/no-abstain decision matches the golden label."""
    return bool(expected_abstention) == bool(abstained)
