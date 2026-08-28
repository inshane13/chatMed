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

    # LLM provider (ollama | openai)
    # ``ollama`` uses the native /api/chat endpoint (default, zero-config dev).
    # ``openai`` targets any OpenAI-compatible /chat/completions endpoint.
    # ``llm_base_url`` must be the full OpenAI-compatible base (SDK-style):
    #   - Azure OpenAI:            https://<resource>.openai.azure.com/openai/v1/
    #   - Foundry Models server:   https://<resource>.services.ai.azure.com/models
    # api key comes from AZURE_AI_FOUNDRY_API_KEY / AZURE_OPENAI_API_KEY /
    # LLM_API_KEY (legacy GITHUB_MODELS_TOKEN kept as a fallback).
    llm_provider: str = Field(default="ollama", description="LLM provider: 'ollama' or 'openai'")
    llm_base_url: Optional[str] = Field(
        default=None,
        description="OpenAI-compatible base URL (LLM_BASE_URL / AZURE_AI_FOUNDRY_BASE_URL)",
    )
    llm_api_key: Optional[str] = Field(
        default=None,
        description="API key for openai provider (AZURE_AI_FOUNDRY_API_KEY / LLM_API_KEY)",
    )
    llm_fallback_provider: Optional[str] = Field(
        default=None, description="Secondary provider when the primary is unreachable ('ollama')"
    )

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

    # Embedding provider (ollama | local | openai)
    # - ``ollama``: default, uses OllamaEmbedding over the Ollama server.
    # - ``local``: free offline ONNX via fastembed (all-MiniLM-L6-v2) - the
    #   zero-token-cost path used on the Azure/cloud stack.
    # - ``openai``: OpenAI-compatible /embeddings (Azure OpenAI / Foundry).
    embedding_provider: str = Field(default="ollama", description="Embedding provider: 'ollama', 'local', or 'openai'")
    embedding_local_model: str = Field(
        default="all-MiniLM-L6-v2", description="Fastembed ONNX model for the 'local' provider"
    )
    embedding_openai_model: str = Field(
        default="text-embedding-3-small", description="Model name for the 'openai' embedding provider"
    )

    # Object storage backend (local | azure_blob)
    # ``local``: DATA_DIR/uploads (default, zero-config). ``azure_blob``:
    # Azure Blob Storage behind a connection string; raw PDFs stay immutable
    # as the source of truth and are served via presigned/SAS URLs.
    storage_provider: str = Field(default="local", description="Storage backend: 'local' or 'azure_blob'")
    azure_storage_connection_string: Optional[str] = Field(
        default=None, description="Azure Blob Storage connection string (AZURE_STORAGE_CONNECTION_STRING)"
    )
    azure_storage_account: Optional[str] = Field(
        default=None, description="Azure storage account name (AZURE_STORAGE_ACCOUNT)"
    )
    azure_storage_container: str = Field(
        default="medassist", description="Blob container holding uploaded documents (AZURE_STORAGE_CONTAINER)"
    )

    # Database backend (sqlite | cosmos)
    # ``sqlite`` is the running default. ``cosmos`` activates when a
    # connection string is configured (managed-metadata path on the free tier).
    db_provider: str = Field(default="sqlite", description="Persistent store backend: 'sqlite' or 'cosmos'")
    cosmos_connection_string: Optional[str] = Field(
        default=None, description="Azure Cosmos DB connection string (COSMOS_CONNECTION_STRING)"
    )
    cosmos_database: Optional[str] = Field(
        default=None, description="Cosmos database name (COSMOS_DATABASE)"
    )

    # OCR provider (docling | azure_di)
    # ``docling`` uses local layout parsing + OCR (default, free and unlimited).
    # ``azure_di`` routes scanned pages through Azure AI Document Intelligence
    # (free F0 tier ~500 pages/month) - pages are counted against the budget.
    ocr_provider: str = Field(default="docling", description="OCR provider: 'docling' or 'azure_di'")
    azure_doc_intelligence_endpoint: Optional[str] = Field(
        default=None, description="Azure AI Document Intelligence endpoint (AZURE_DOC_INTELLIGENCE_ENDPOINT)"
    )
    azure_doc_intelligence_key: Optional[str] = Field(
        default=None, description="Azure AI Document Intelligence key (AZURE_DOC_INTELLIGENCE_KEY)"
    )
    ocr_page_budget: int = Field(
        default=500, gt=0, description="Monthly page budget for the azure_di OCR provider"
    )

    # Auth mode (guest | entra | header)
    # ``guest``: anonymous sessions isolated per browser (dev default).
    # ``entra``: production - unauthenticated sessions are refused.
    # ``header``: trust an upstream gateway identity header (Azure Static Web
    # Apps built-in auth / App Gateway), mapping it to the owner id.
    auth_mode: str = Field(default="guest", description="Auth mode: 'guest', 'entra', or 'header'")
    entra_authority: Optional[str] = Field(
        default=None, description="Entra External ID authority URL (ENTRA_AUTHORITY)"
    )
    entra_client_id: Optional[str] = Field(
        default=None, description="Entra application client id (ENTRA_CLIENT_ID)"
    )
    auth_proxy_header: str = Field(
        default="X-MS-CLIENT-PRINCIPAL-NAME", description="Trusted upstream identity header for auth_mode=header"
    )

    # Queue / background jobs driver (local | azure)
    # ``local``: in-process thread-safe job broker (dev default).
    # ``azure``: cloud queue (Azure Storage Queue / Service Bus) for the
    # async ingestion worker on the managed stack.
    queue_driver: str = Field(default="local", description="Job queue driver: 'local' or 'azure'")
    azure_queue_connection_string: Optional[str] = Field(
        default=None, description="Azure Storage Queue connection string (AZURE_QUEUE_CONNECTION_STRING)"
    )

    # Free-tier / cost caps (enforced by usage.py)
    max_doc_pages: int = Field(default=15, gt=0, description="Hard cap on pages per uploaded PDF")
    daily_query_cap: int = Field(default=10, ge=0, description="Max AI queries per user per day (0 = unlimited)")
    storage_cap_gb: float = Field(default=2.0, ge=0.0, description="Max stored bytes per user in GB (0 = unlimited)")
    monthly_ai_budget_tokens: int = Field(
        default=200_000, ge=0, description="Monthly per-user LLM token budget (0 = unlimited)"
    )
    max_uploads_parallel: int = Field(default=2, gt=0, description="Max documents processed concurrently per user")
    app_env: str = Field(default="development", description="Runtime environment: 'development' or 'production'")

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

    # Document relevance check (attach-time medical-domain classification)
    relevance_check: bool = Field(
        default=True,
        description="Warn when an uploaded document is not medically relevant",
    )
    relevance_sample_chars: int = Field(
        default=2000, ge=100, description="Max sample chars fed to the relevance classifier"
    )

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

    @field_validator(
        "llm_provider",
        "embedding_provider",
        "storage_provider",
        "db_provider",
        "ocr_provider",
        "auth_mode",
        "queue_driver",
    )
    @classmethod
    def validate_choice(cls, v: str, info) -> str:
        allowed = {
            "llm_provider": ("ollama", "openai"),
            "embedding_provider": ("ollama", "local", "openai"),
            "storage_provider": ("local", "azure_blob"),
            "db_provider": ("sqlite", "cosmos"),
            "ocr_provider": ("docling", "azure_di"),
            "auth_mode": ("guest", "entra", "header"),
            "queue_driver": ("local", "azure"),
        }
        field = info.field_name or ""
        if v not in allowed.get(field, ()):
            raise ValueError(f"{field} must be one of {allowed.get(field)}, got: {v!r}")
        return v

    @property
    def openai_configured(self) -> bool:
        """True when the openai provider has a token (Foundry / Azure OpenAI)."""
        return self.llm_provider == "openai" and bool(self.llm_api_key)

    @property
    def effective_llm_base_url(self) -> str:
        """Resolved OpenAI-compatible base URL (``LLM_BASE_URL`` must be explicit).

        No implicit default: the former GitHub Models endpoint
        (``https://models.github.ai/inference``) was retired 2026-07-30, so a
        missing base URL fails loudly in the OpenAI-compatible clients instead
        of silently pointing at a dead service.
        """
        return (self.llm_base_url or "").rstrip("/")

    @property
    def storage_is_azure(self) -> bool:
        return self.storage_provider == "azure_blob" and bool(self.azure_storage_connection_string)

    @property
    def ocr_is_azure_di(self) -> bool:
        return self.ocr_provider == "azure_di" and bool(
            self.azure_doc_intelligence_endpoint and self.azure_doc_intelligence_key
        )

    @property
    def steady_auth_required(self) -> bool:
        """Production auth must never fall back to anonymous sessions."""
        return self.app_env == "production" or self.auth_mode in ("entra", "header")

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
            # Foundry / Azure OpenAI share the openai provider; their env vars
            # double as the model-name sources when the provider is openai.
            github_token = (
                os.getenv("AZURE_AI_FOUNDRY_API_KEY")
                or os.getenv("AZURE_OPENAI_API_KEY")
                or os.getenv("LLM_API_KEY")
                or os.getenv("GITHUB_MODELS_TOKEN")
            )
            llm_provider = os.getenv("LLM_PROVIDER", "ollama")
            if llm_provider == "openai":
                llm_model = os.getenv(
                    "GITHUB_MODELS_MODEL", os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
                )
                router_llm_model = os.getenv(
                    "GITHUB_MODELS_ROUTER_MODEL",
                    os.getenv("OPENAI_ROUTER_MODEL", "Phi-3.5-mini-instruct"),
                )
                llm_reasoning_model = os.getenv(
                    "GITHUB_MODELS_REASONING_MODEL",
                    os.getenv("OPENAI_REASONING_MODEL", "gpt-4o-mini"),
                )
            else:
                llm_model = os.getenv("OLLAMA_LLM_MODEL", "deepseek-r1:14b")
                router_llm_model = os.getenv("ROUTER_LLM_MODEL", "qwen2.5:3b")
                llm_reasoning_model = os.getenv(
                    "OLLAMA_LLM_REASONING_MODEL", os.getenv("OLLAMA_LLM_MODEL", "deepseek-r1:14b")
                )
            return cls(
                llm_provider=llm_provider,
                llm_base_url=(
                    os.getenv("LLM_BASE_URL")
                    or os.getenv("AZURE_AI_FOUNDRY_BASE_URL")
                    or os.getenv("GITHUB_MODELS_BASE_URL")
                    or (
                        f"{os.getenv('AZURE_OPENAI_ENDPOINT').rstrip('/')}/openai/v1"
                        if os.getenv("AZURE_OPENAI_ENDPOINT")
                        else None
                    )
                ),
                llm_api_key=github_token,
                llm_fallback_provider=os.getenv("LLM_FALLBACK_PROVIDER"),
                ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                embedding_provider=os.getenv("EMBEDDING_PROVIDER", "ollama"),
                embedding_local_model=os.getenv(
                    "EMBEDDING_LOCAL_MODEL", "all-MiniLM-L6-v2"
                ),
                embedding_openai_model=os.getenv(
                    "EMBEDDING_OPENAI_MODEL", "text-embedding-3-small"
                ),
                storage_provider=os.getenv("STORAGE_PROVIDER", "local"),
                azure_storage_connection_string=os.getenv("AZURE_STORAGE_CONNECTION_STRING"),
                azure_storage_account=os.getenv("AZURE_STORAGE_ACCOUNT"),
                azure_storage_container=os.getenv("AZURE_STORAGE_CONTAINER", "medassist"),
                db_provider=os.getenv("DB_PROVIDER", "sqlite"),
                cosmos_connection_string=os.getenv("COSMOS_CONNECTION_STRING"),
                cosmos_database=os.getenv("COSMOS_DATABASE"),
                ocr_provider=os.getenv("OCR_PROVIDER", "docling"),
                azure_doc_intelligence_endpoint=os.getenv("AZURE_DOC_INTELLIGENCE_ENDPOINT"),
                azure_doc_intelligence_key=os.getenv("AZURE_DOC_INTELLIGENCE_KEY"),
                ocr_page_budget=int(os.getenv("OCR_PAGE_BUDGET", "500")),
                auth_mode=os.getenv("AUTH_MODE", "guest"),
                entra_authority=os.getenv("ENTRA_AUTHORITY"),
                entra_client_id=os.getenv("ENTRA_CLIENT_ID"),
                auth_proxy_header=os.getenv(
                    "AUTH_PROXY_HEADER", "X-MS-CLIENT-PRINCIPAL-NAME"
                ),
                queue_driver=os.getenv("QUEUE_DRIVER", "local"),
                azure_queue_connection_string=os.getenv("AZURE_QUEUE_CONNECTION_STRING"),
                max_doc_pages=int(os.getenv("MAX_DOC_PAGES", "15")),
                daily_query_cap=int(os.getenv("DAILY_QUERY_CAP", "10")),
                storage_cap_gb=float(os.getenv("STORAGE_CAP_GB", "2.0")),
                monthly_ai_budget_tokens=int(os.getenv("MONTHLY_AI_BUDGET_TOKENS", "200000")),
                max_uploads_parallel=int(os.getenv("MAX_UPLOADS_PARALLEL", "2")),
                app_env=os.getenv("APP_ENV", "development"),
                embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
                llm_model=llm_model,
                router_llm_model=router_llm_model,
                llm_reasoning_model=llm_reasoning_model,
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
                router_mode=os.getenv("ROUTER_MODE", "hybrid"),
                safety_router=_env_bool("SAFETY_ROUTER", True),
                phi_redaction=_env_bool("PHI_REDACTION", False),
                disclaimer_text=os.getenv("MEDICAL_DISCLAIMER_TEXT", DEFAULT_DISCLAIMER_TEXT),
                default_doc_type=os.getenv("DOC_TYPE", "general"),
                summarize_top_k=int(os.getenv("SUMMARIZE_TOP_K", "24")),
                relevance_check=_env_bool("DOC_RELEVANCE_CHECK", True),
                relevance_sample_chars=int(
                    os.getenv("RELEVANCE_SAMPLE_CHARS", "2000")
                ),
            )
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            raise


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")
