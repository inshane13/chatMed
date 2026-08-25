"""chatMed RAG pipeline package.

Dependency flow is strictly downward, one direction, no cycles:

    constants <- config <- redaction/prompts <- ingestor/retriever/generator <- engine

Public surface is explicit: everything previously importable from the
``rag_engine`` compatibility module is re-exported here.
"""

from observability import setup_logging

# Historical behavior: importing the pipeline configured logging exactly once,
# before any submodule logger materializes its first record.
setup_logging()

from rag.config import RAGConfig  # noqa: E402
from rag.constants import (  # noqa: E402
    CHUNK_TYPE_KEY,
    CHUNK_TYPE_TABLE,
    CHUNK_TYPE_TEXT,
    DEFAULT_DISCLAIMER_TEXT,
    DOSAGE_CAUTION_BLOCK,
    EMERGENCY_MESSAGE,
    KNOWN_TASKS,
    OWNER_ID_KEY,
    SAFETY_DOSAGE,
    SAFETY_EMERGENCY,
    SAFETY_NORMAL,
    SECTION_ABSTRACT,
    SECTION_BODY_CONTENT,
    SECTION_DIAGNOSIS,
    SECTION_DISCLAIMER,
    SECTION_LAB_RESULTS,
    SECTION_METHODS,
    SECTION_RESULTS,
    SECTION_TAIL_REFERENCE,
    SECTION_TREATMENT_DOSAGE,
    SECTION_TYPE_KEY,
    SHARED_OWNER_ID,
    TASK_CHITCHAT,
    TASK_COMPARE,
    TASK_EXTRACT,
    TASK_QA,
    TASK_SUMMARIZE,
)
from rag.engine import RAGEngine  # noqa: E402
from rag.generator import Generator, StreamEvent  # noqa: E402
from rag.ingestor import Ingestor  # noqa: E402
from rag.prompts import (  # noqa: E402
    CHITCHAT_SYSTEM_PROMPT,
    DOCUMENT_COMPARE_PROMPT,
    DOCUMENT_EXTRACT_PROMPT,
    DOCUMENT_QA_PROMPT,
    DOCUMENT_SUMMARIZE_PROMPT,
    ROUTER_SYSTEM_PROMPT,
    TASK_PROMPTS,
    UNTRUSTED_CONTEXT_RULE,
)
from rag.redaction import (  # noqa: E402
    _merge_spans,
    get_phi_analyzer,
    redact_phi,
    redact_with_presidio,
)
from rag.retriever import Retriever, is_low_confidence, top_retrieval_score  # noqa: E402

__all__ = [
    "CHUNK_TYPE_KEY",
    "CHUNK_TYPE_TABLE",
    "CHUNK_TYPE_TEXT",
    "DEFAULT_DISCLAIMER_TEXT",
    "DOSAGE_CAUTION_BLOCK",
    "DOCUMENT_COMPARE_PROMPT",
    "DOCUMENT_EXTRACT_PROMPT",
    "DOCUMENT_QA_PROMPT",
    "DOCUMENT_SUMMARIZE_PROMPT",
    "EMERGENCY_MESSAGE",
    "CHITCHAT_SYSTEM_PROMPT",
    "Generator",
    "Ingestor",
    "KNOWN_TASKS",
    "OWNER_ID_KEY",
    "RAGConfig",
    "RAGEngine",
    "Retriever",
    "ROUTER_SYSTEM_PROMPT",
    "SAFETY_DOSAGE",
    "SAFETY_EMERGENCY",
    "SAFETY_NORMAL",
    "SECTION_ABSTRACT",
    "SECTION_BODY_CONTENT",
    "SECTION_DIAGNOSIS",
    "SECTION_DISCLAIMER",
    "SECTION_LAB_RESULTS",
    "SECTION_METHODS",
    "SECTION_RESULTS",
    "SECTION_TAIL_REFERENCE",
    "SECTION_TREATMENT_DOSAGE",
    "SECTION_TYPE_KEY",
    "SHARED_OWNER_ID",
    "StreamEvent",
    "TASK_CHITCHAT",
    "TASK_COMPARE",
    "TASK_EXTRACT",
    "TASK_PROMPTS",
    "TASK_QA",
    "TASK_SUMMARIZE",
    "UNTRUSTED_CONTEXT_RULE",
    "_merge_spans",
    "get_phi_analyzer",
    "is_low_confidence",
    "redact_phi",
    "redact_with_presidio",
    "top_retrieval_score",
]
