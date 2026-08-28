"""Medical-relevance classification for uploaded documents.

Determines whether an uploaded document belongs to the medical/health
domain so the app can warn (while still indexing) obviously off-topic
files. Mirrors the query router's design: a small-LLM classification is
primary, with a keyword heuristic as the offline fallback.
"""

from __future__ import annotations

import re
from typing import Optional

import httpx

from observability import get_logger
from rag.config import RAGConfig

logger = get_logger("rag.relevance")

RELEVANCE_MEDICAL = "medical"
RELEVANCE_NON_MEDICAL = "non_medical"
RELEVANCE_UNKNOWN = "unknown"
KNOWN_RELEVANCE = (RELEVANCE_MEDICAL, RELEVANCE_NON_MEDICAL, RELEVANCE_UNKNOWN)

# Strong medical-domain vocabulary (word-boundary matched on lowercase text).
_MEDICAL_TERMS = [
    r"patient",
    r"disease",
    r"diagnos",
    r"treatment",
    r"medication",
    r"prescription",
    r"clinical",
    r"symptom",
    r"hospital",
    r"physician",
    r"doctor",
    r"surgery",
    r"surgical",
    r"therapy",
    r"therapeutic",
    r"patholog",
    r"oncology",
    r"cardiology",
    r"neurology",
    r"infection",
    r"antibiotic",
    r"vaccine",
    r"vaccination",
    r"glucose",
    r"hypertension",
    r"diabetes",
    r"cardiac",
    r"stroke",
    r"cancer",
    r"tumor",
    r"tumour",
    r"dosage",
    r"pediatric",
    r"geriatric",
    r"emergency department",
]

_MEDICAL_TERM_PATTERNS = [re.compile(rf"\b{term}\b", re.IGNORECASE) for term in _MEDICAL_TERMS]

_RELEVANCE_PROMPT = """Classify whether the uploaded document is relevant to medicine and healthcare.
Reply with EXACTLY one word, no punctuation:
medical
non_medical
unknown

- medical: document is about health, disease, treatment, medication, patient care, biology, or a related clinical topic.
- non_medical: document has nothing to do with health or medicine (e.g. mathematics, law, fiction, software).
- unknown: the sample is too small or ambiguous to tell.

Document sample:
{sample}"""


class RelevanceClassifier:
    """Document-domain classification with keyword fallback."""

    def __init__(self, config: RAGConfig):
        self._config = config

    def keyword_verdict(self, sample: str) -> str:
        """Deterministic offline classification: medical / non_medical / unknown."""
        text = sample or ""
        words = len(text.split())
        if words < 40:
            return RELEVANCE_UNKNOWN
        hits = sum(len(p.findall(text)) for p in _MEDICAL_TERM_PATTERNS)
        if hits >= max(3, int(words * 0.003)):
            return RELEVANCE_MEDICAL
        if hits == 0:
            return RELEVANCE_NON_MEDICAL
        return RELEVANCE_UNKNOWN

    async def _classify_llm(self, sample: str) -> Optional[str]:
        payload = {
            "model": self._config.router_llm_model,
            "messages": [
                {
                    "role": "user",
                    "content": _RELEVANCE_PROMPT.format(
                        sample=sample[: self._config.relevance_sample_chars]
                    ),
                }
            ],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 8},
        }
        try:
            if self._config.openai_configured:
                from rag.llm import client_for

                reply = await client_for(self._config).complete(payload)
                content = (reply.get("message") or {}).get("content", "") or ""
            else:
                async with httpx.AsyncClient(timeout=8.0) as client:
                    response = await client.post(
                        f"{self._config.ollama_base_url}/api/chat", json=payload
                    )
                    response.raise_for_status()
                    content = (response.json().get("message") or {}).get("content", "") or ""
        except Exception as e:
            logger.warning(f"Relevance LLM call failed ({e}); using keyword verdict")
            return None
        tokens = content.strip().strip(".,!?;:\"'").lower().split()
        if not tokens:
            return None
        label = tokens[0]
        return label if label in KNOWN_RELEVANCE else None

    async def classify(self, sample: str) -> str:
        """LLM-first classification with the keyword heuristic as fallback."""
        if not self._config.relevance_check:
            return RELEVANCE_UNKNOWN
        llm_verdict = await self._classify_llm(sample)
        if llm_verdict is not None:
            return llm_verdict
        return self.keyword_verdict(sample)
