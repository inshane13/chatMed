"""RAGConfig: validated, environment-driven pipeline configuration."""

import os
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

from observability import get_logger
from rag.constants import DEFAULT_DISCLAIMER_TEXT

load_dotenv()

logger = get_logger("rag.config")


class RAGConfig(BaseModel):
    """Configuration for RAG components with validation."""

    # Ollama
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama server URL")
    embedding_model: str = Field(default="nomic-embed-text", description="Embedding model name")
    llm_model: str = Field(default="deepseek-r1:14b", description="Primary LLM (qa/summarize/extract)")
    llm_reasoning_model: str = Field(
        default="deepseek-r1:14b",
        description="Reasoning LLM used for compare/synthesis tasks",
    )
    router_mode: str = Field(default="hybrid", description="Query routing mode: 'rules' or 'hybrid'")
    router_llm_model: str = Field(
        default="qwen2.5:3b", description="Small LLM used for router fallback and chitchat replies"
    )
    llm_temperature: float = Field(default=0.5, ge=0.0, le=2.0, description="LLM temperature")
    num_ctx: int = Field(default=32768, gt=0, description="LLM context window size")
    num_predict: int = Field(default=2048, gt=0, description="Maximum tokens to generate per response")
    top_p: float = Field(default=0.9, ge=0.0, le=1.0, description="Nucleus sampling probability")

    # Qdrant
    qdrant_host: str = Field(
        default="localhost", description="Qdrant host (resolved from QDRANT_HOST)"
    )
    qdrant_port: int = Field(
        default=6333, ge=1, le=65535, description="Qdrant port (resolved from QDRANT_PORT)"
    )
    qdrant_url_override: Optional[str] = Field(default=None, description="Explicit Qdrant URL override (QDRANT_URL)")
    qdrant_api_key: Optional[str] = Field(default=None, description="Qdrant API key")
    collection_name: str = Field(
        default="enterprise_kb", description="Qdrant collection name"
    )

    # Retrieval
    initial_k: int = Field(default=20, gt=0, description="Initial retrieval count")
    final_k: int = Field(
        default=5, gt=0, description="Final retrieval count after re-ranking"
    )
    summarize_top_k: int = Field(
        default=24, gt=0, description="Retrieval count for summarize tasks"
    )
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0, description="Dense vs sparse weight for hybrid search")
    min_chunk_chars: int = Field(default=40, ge=0, description="Drop chunks shorter than this after parsing")
    min_rerank_score: Optional[float] = Field(
        default=None, description="Optional minimum FlashRank score to keep a node"
    )
    abstention_score: Optional[float] = Field(
        default=None,
        description="Abstain with an explicit insufficient-evidence message when the top rerank score is below this",
    )
    whole_doc_char_budget: Optional[int] = Field(
        default=None, gt=0, description="Max chars for whole-document context; default derives from num_ctx"
    )

    # Chunking (applied by the ingestion node parser when supported)
    chunk_size: int = Field(default=1500, gt=0, description="Target chunk size for parsed nodes")
    chunk_overlap: int = Field(default=200, ge=0, description="Overlap between consecutive chunks")

    # Ingestion noise filtering
    header_footer_max_chars: int = Field(
        default=120,
        gt=0,
        description="Chunks this size or smaller are header/footer candidates",
    )
    header_footer_repeat_pages: int = Field(
        default=3,
        ge=1,
        description="Pages a repeated short chunk spans before being dropped",
    )

    # Generation / conversation
    history_turns: int = Field(
        default=6,
        gt=0,
        description="Prior conversation turns (user+assistant pairs) to include",
    )

    # Retrieval cache (per session)
    cache_maxsize: int = Field(default=64, gt=0, description="Max cached retrieval results per session")

    # Reranking
    reranker_model: str = Field(default="ms-marco-MiniLM-L-12-v2", description="Reranker model name")

    # Concurrency & timeouts
    max_concurrent_requests: int = Field(default=3, gt=0, description="Maximum concurrent requests")
    request_timeout: int = Field(default=120, gt=0, description="Qdrant request timeout in seconds")
    generation_timeout: int = Field(default=90, gt=0, description="Deadline for the whole streaming generation")
    summarize_timeout_seconds: int = Field(
        default=300,
        gt=0,
        description=(
            "Deadline for summarize-task generations; exhaustive long-document "
            "synthesis on 14b-class local models needs minutes, not seconds"
        ),
    )

    # Resilience
    ollama_max_retries: int = Field(
        default=1, ge=0, description="Max retries on transient Ollama failures before fallback"
    )
    ollama_retry_backoff: float = Field(
        default=0.8, ge=0.0, description="Backoff sleep duration in seconds between retries"
    )

    # Medical-genre behaviour
    safety_router: bool = Field(default=True, description="Route dosage/emergency queries before generation")
    phi_redaction: bool = Field(default=False, description="Regex-redact SSN/phone/MRN/DOB during ingestion")
    disclaimer_text: str = Field(default=DEFAULT_DISCLAIMER_TEXT, description="Disclaimer appended to answers")
    default_doc_type: str = Field(default="general", description="doc_type metadata when not otherwise specified")

    @field_validator("ollama_base_url", "qdrant_url_override")
    @classmethod
    def validate_urls(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if not v.startswith(("http://", "https://")):
            raise ValueError(f"URL must start with http:// or https://, got: {v}")
        return v

    @field_validator("router_mode")
    @classmethod
    def validate_router_mode(cls, v: str) -> str:
        if v not in ("rules", "hybrid"):
            raise ValueError("router_mode must be 'rules' or 'hybrid'")
        return v

    @property
    def qdrant_url(self) -> str:
        if self.qdrant_url_override:
            return self.qdrant_url_override
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @field_validator("collection_name")
    @classmethod
    def validate_collection_name(cls, v: str) -> str:
        if not v or not v.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Collection name must contain only alphanumeric characters, underscores, and hyphens")
        if len(v) > 100:
            raise ValueError("Collection name must be less than 100 characters")
        return v

    @model_validator(mode="after")
    def check_retrieval_counts(self) -> "RAGConfig":
        if self.initial_k < self.final_k:
            raise ValueError("initial_k must be >= final_k")
        return self

    @classmethod
    def from_env(cls) -> "RAGConfig":
        qdrant_host = os.getenv("QDRANT_HOST")
        qdrant_url_override = None
        if not qdrant_host:
            qdrant_url_override = os.getenv("QDRANT_URL")
        try:
            return cls(
                ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
                llm_model=os.getenv("OLLAMA_LLM_MODEL", "deepseek-r1:14b"),
                llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.5")),
                num_ctx=int(os.getenv("NUM_CTX", "32768")),
                num_predict=int(os.getenv("NUM_PREDICT", "2048")),
                top_p=float(os.getenv("TOP_P", "0.9")),
                qdrant_host=qdrant_host or "localhost",
                qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
                qdrant_url_override=qdrant_url_override,
                qdrant_api_key=os.getenv("QDRANT_API_KEY"),
                collection_name=os.getenv("QDRANT_COLLECTION_NAME", "enterprise_kb"),
                initial_k=int(os.getenv("INITIAL_K", "20")),
                final_k=int(os.getenv("FINAL_K", "5")),
                hybrid_alpha=float(os.getenv("HYBRID_ALPHA", "0.5")),
                min_chunk_chars=int(os.getenv("MIN_CHUNK_CHARS", "40")),
                chunk_size=int(os.getenv("CHUNK_SIZE", "1500")),
                chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
                min_rerank_score=(
                    float(os.getenv("MIN_RERANK_SCORE")) if os.getenv("MIN_RERANK_SCORE") else None
                ),
                abstention_score=(
                    float(os.getenv("ABSTENTION_SCORE")) if os.getenv("ABSTENTION_SCORE") else None
                ),
                whole_doc_char_budget=(
                    int(os.getenv("WHOLE_DOC_CHAR_BUDGET")) if os.getenv("WHOLE_DOC_CHAR_BUDGET") else None
                ),
                header_footer_max_chars=int(os.getenv("HEADER_FOOTER_MAX_CHARS", "120")),
                header_footer_repeat_pages=int(os.getenv("HEADER_FOOTER_REPEAT_PAGES", "3")),
                history_turns=int(os.getenv("HISTORY_TURNS", "6")),
                cache_maxsize=int(os.getenv("CACHE_MAXSIZE", "64")),
                reranker_model=os.getenv("RERANKER_MODEL", "ms-marco-MiniLM-L-12-v2"),
                max_concurrent_requests=int(os.getenv("MAX_CONCURRENT_REQUESTS", "3")),
                request_timeout=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "120")),
                generation_timeout=int(os.getenv("GENERATION_TIMEOUT_SECONDS", "90")),
                summarize_timeout_seconds=int(
                    os.getenv("SUMMARIZE_TIMEOUT_SECONDS", "300")
                ),
                ollama_max_retries=int(os.getenv("OLLAMA_MAX_RETRIES", "1")),
                ollama_retry_backoff=float(os.getenv("OLLAMA_RETRY_BACKOFF", "0.8")),
                llm_reasoning_model=os.getenv(
                    "OLLAMA_LLM_REASONING_MODEL", os.getenv("OLLAMA_LLM_MODEL", "deepseek-r1:14b")
                ),
                router_mode=os.getenv("ROUTER_MODE", "hybrid"),
                router_llm_model=os.getenv("ROUTER_LLM_MODEL", "qwen2.5:3b"),
                safety_router=_env_bool("SAFETY_ROUTER", True),
                phi_redaction=_env_bool("PHI_REDACTION", False),
                disclaimer_text=os.getenv("MEDICAL_DISCLAIMER_TEXT", DEFAULT_DISCLAIMER_TEXT),
                default_doc_type=os.getenv("DOC_TYPE", "general"),
                summarize_top_k=int(os.getenv("SUMMARIZE_TOP_K", "24")),
            )
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            raise


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")
