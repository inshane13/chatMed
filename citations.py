"""Citation validation for document-grounded answers (Design 4 §3, §22).

The generation prompt asks the model to cite pages as ``[p. X]``; this module
closes the loop by checking every reference against the pages that were
actually retrieved, so unfaithful citations become visible instead of silent.

Only explicit page references are matched (``[p. 12]``, ``[p12]``,
``[page 7]``) - bare bracketed numbers like ``[1]`` are ignored because they
collide with footnote/reference-list notation and would produce false alarms.
"""

import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Set, Tuple

_PAGE_REF_RE = re.compile(r"\[\s*p(?:age)?\s*\.?\s*(\d{1,4})\s*\]", re.IGNORECASE)

# Multi-document citation form: [Title, p. 12] / [Title, page 3]
_DOC_PAGE_REF_RE = re.compile(
    r"\[([^\[\],]{1,120}),\s*p(?:age)?\s*\.?\s*(\d{1,4})\s*\]", re.IGNORECASE
)

# Sentence boundary: terminal punctuation + whitespace + a plausible starter
# (capital letter, digit, markdown bullet/heading). Lookbehinds keep the "."
# inside a "[p. N]" citation from being treated as a boundary.
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\[p)(?<!\[P)(?<=[.!?])\s+(?=[A-Z0-9\-*#\[])"
)

# A value with a clinical unit - the shape of a hard factual claim.
# '%' cannot sit inside a \b-delimited alternation (non-word char), so it
# gets its own branch.
_NUMERIC_FACT_RE = re.compile(
    r"(?:"
    r"\b\d+(?:[.,]\d+)?\s*%"
    r"|\b\d+(?:[.,]\d+)?\s*(?:"
    r"mg|mcg|µg|ug|g|kg|ml|mL|mmol(?:/L)?|meq|iu|units?|"
    r"mmhg|bpm|min|minutes?|hours?|hrs?|days?|weeks?"
    r")\b"
    r")\.?",
    re.IGNORECASE,
)

# Any bracketed group (page refs, doc-title refs, links) - masked during
# sentence splitting so their internal periods never create boundaries.
_BRACKET_GROUP_RE = re.compile(r"\[[^\[\]]*\]")


@dataclass
class CitationReport:
    """Outcome of validating one answer against its retrieved evidence."""

    refs: Set[int] = field(default_factory=set)
    valid: Set[int] = field(default_factory=set)
    invalid: Set[int] = field(default_factory=set)

    @property
    def grounded_ratio(self) -> Optional[float]:
        """Fraction of cited pages backed by retrieved evidence.

        ``None`` when the answer cites no pages at all (nothing to check).
        """
        if not self.refs:
            return None
        return len(self.valid) / len(self.refs)


def extract_page_refs(text: str) -> Set[int]:
    """All distinct page numbers referenced via [p. X] / [page X] notation."""
    if not text:
        return set()
    return {int(m.group(1)) for m in _PAGE_REF_RE.finditer(text)}


def validate_citations(answer_text: str, retrieved_pages: Iterable[int]) -> CitationReport:
    """Check which cited pages exist in the retrieved evidence."""
    available = set(retrieved_pages or ())
    refs = extract_page_refs(answer_text)
    return CitationReport(
        refs=refs,
        valid={r for r in refs if r in available},
        invalid={r for r in refs if r not in available},
    )


# ---------------------------------------------------------------------------
# Multi-document citations ([Title, p. N]) and cited-source ordering
# ---------------------------------------------------------------------------


def extract_doc_page_refs(text: str) -> List[Tuple[str, int]]:
    """All (title, page) pairs referenced via [Title, p. N] notation."""
    if not text:
        return []
    return [(m.group(1).strip(), int(m.group(2))) for m in _DOC_PAGE_REF_RE.finditer(text)]


def _match_document(title: str, known_titles: Set[str]) -> Optional[str]:
    """Exact lowercase match first, then containment either direction."""
    t = title.strip().lower()
    if t in known_titles:
        return t
    for known in known_titles:
        if t in known or known in t:
            return known
    return None


def cited_sources(answer_text: str, nodes: Iterable) -> List[dict]:
    """Ordered unique {document, page} entries the answer actually cites.

    Only pages present in the retrieved nodes can be cited; [Title, p. N]
    references are matched to retrieved documents by title, and bare
    [p. X] references map to every retrieved document having that page.
    """
    nodes = list(nodes or [])
    titles = {
        (n.metadata.get("document_name") or "Unknown").lower()
        for n in nodes
    }
    pages_by_doc: dict = {}
    for n in nodes:
        doc = n.metadata.get("document_name") or "Unknown"
        page = n.metadata.get("page_number")
        if isinstance(page, int):
            pages_by_doc.setdefault(doc, set()).add(page)

    ordered: List[dict] = []
    seen: Set[Tuple[str, int]] = set()

    def add(doc: str, page: int) -> None:
        key = (doc, page)
        if page not in pages_by_doc.get(doc, set()) or key in seen:
            return
        seen.add(key)
        ordered.append({"document": doc, "page": page})

    for title, page in extract_doc_page_refs(answer_text):
        matched = _match_document(title, titles)
        if matched is None:
            continue
        # Recover the original-cased document name.
        doc = next(d for d in pages_by_doc if d.lower() == matched)
        add(doc, page)

    for m in _PAGE_REF_RE.finditer(answer_text or ""):
        page = int(m.group(1))
        for doc in sorted(pages_by_doc):
            if page in pages_by_doc[doc]:
                add(doc, page)

    return ordered


# ---------------------------------------------------------------------------
# Action-advice heuristic (safety signal, not medical NLP)
# ---------------------------------------------------------------------------

_ACTION_PATTERNS = [
    re.compile(r"\byou should (?:take|stop|start|increase|decrease|avoid)\b", re.IGNORECASE),
    re.compile(r"\byou (?:must|need to) (?:take|stop|start)\b", re.IGNORECASE),
    re.compile(r"\bstop taking\b", re.IGNORECASE),
    re.compile(r"\bincrease your dose\b|\bdecrease your dose\b", re.IGNORECASE),
    re.compile(
        r"\btake \d+(?:\.\d+)?\s*(?:mg|mcg|ml|units?|tablets?|capsules?|drops?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:inject|administer) (?:\d+|the patient|yourself)\b", re.IGNORECASE),
]


def detect_action_advice(text: str) -> List[str]:
    """Matched snippets that read like direct clinical instructions.

    Deliberately conservative - used only as a review flag/badge, never to
    block answers. The dosage-caution prompt flow already warns users; this
    catches directive language appearing outside that flow.
    """
    if not text:
        return []
    hits: List[str] = []
    for pattern in _ACTION_PATTERNS:
        m = pattern.search(text)
        if m:
            hits.append(m.group(0))
    return hits


# ---------------------------------------------------------------------------
# Claim-level validation (deterministic heuristic, not NLP)
# ---------------------------------------------------------------------------


@dataclass
class ClaimReport:
    """Aggregate outcome of claim decomposition over one answer."""

    total: int = 0
    cited: int = 0
    uncited_numeric: int = 0
    uncited_numeric_samples: List[str] = field(default_factory=list)

    @property
    def has_findings(self) -> bool:
        return self.uncited_numeric > 0


def _claim_pages(sentence: str) -> Set[int]:
    """Page refs in a sentence from both [p. X] and [Title, p. X] forms."""
    pages = {int(m.group(1)) for m in _PAGE_REF_RE.finditer(sentence)}
    pages.update(
        int(m.group(2))
        for m in _DOC_PAGE_REF_RE.finditer(sentence)
    )
    return pages


def decompose_claims(answer_text: str) -> List[dict]:
    """Split an answer into sentences, binding page refs to each claim.

    Bracketed groups are masked before splitting (their internal periods are
    not sentence boundaries) and restored afterwards.
    """
    text = answer_text or ""
    stash: List[str] = []

    def _stash(m) -> str:
        stash.append(m.group(0))
        return f"\x00{len(stash) - 1}\x00"

    def _unstash(m) -> str:
        return stash[int(m.group(1))]

    masked = _BRACKET_GROUP_RE.sub(_stash, text)
    claims = []
    for part in _SENTENCE_SPLIT_RE.split(masked):
        restored = re.sub(r"\x00(\d+)\x00", _unstash, part).strip()
        if not restored:
            continue
        claims.append({"text": restored, "pages": sorted(_claim_pages(restored))})
    return claims


def validate_claims(answer_text: str) -> ClaimReport:
    """Flag numeric factual statements carrying no page citation.

    Heuristic only: sentence splitting + unit regex. Badge copy should say
    "may need review", never "hallucination" - LLM-as-judge belongs to a
    dedicated evals layer, not this cheap deterministic pass.
    """
    report = ClaimReport()
    for claim in decompose_claims(answer_text):
        report.total += 1
        if claim["pages"]:
            report.cited += 1
        elif _NUMERIC_FACT_RE.search(claim["text"]):
            report.uncited_numeric += 1
            if len(report.uncited_numeric_samples) < 3:
                report.uncited_numeric_samples.append(claim["text"][:120])
    return report
