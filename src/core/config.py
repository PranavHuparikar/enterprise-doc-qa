"""
config.py — Centralised settings via pydantic-settings.

Reads environment variables (and .env file) into a typed Settings object.
All other modules call get_settings() — never os.environ directly.

Design rule: every field has a sensible default so the system boots
with Ollama + ChromaDB even when no .env is present.

Why the custom DotEnvSettingsSource?
pydantic-settings v2 treats list[str] / set[str] fields as "complex" and
calls json.loads() on their env-var values BEFORE any field_validator runs.
This means SUPPORTED_LANGUAGES=en,hi,ta crashes with JSONDecodeError because
comma-separated strings are not valid JSON.

The fix: subclass DotEnvSettingsSource, override decode_complex_value() to
try comma-splitting when json.loads() fails. This runs at the right layer —
before pydantic touches the data — and is transparent to all callers.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


# ── Custom dotenv source ──────────────────────────────────────────────────────

class _CSVAwareDotEnvSource(DotEnvSettingsSource):
    """
    Extends DotEnvSettingsSource so that list[str] / set[str] fields can be
    written as comma-separated values in .env files:

        SUPPORTED_LANGUAGES=en,hi,ta,te     ← human-friendly
        API_CORS_ORIGINS=http://localhost:3000,http://localhost:8501

    Both the above and standard JSON arrays still work:

        SUPPORTED_LANGUAGES=["en","hi","ta"]  ← also valid

    How it works:
    decode_complex_value() is called by the base class whenever a field's
    type is a collection (list, set, dict). Normally it just calls
    json.loads(). We catch JSONDecodeError and fall back to comma-splitting,
    which handles the plain-text format users actually write in .env files.
    """

    def decode_complex_value(
        self, field_name: str, field_info: Any, value: Any
    ) -> Any:
        if not isinstance(value, str):
            return super().decode_complex_value(field_name, field_info, value)

        stripped = value.strip()

        # Fast path: looks like JSON — let the base class handle it normally
        if stripped.startswith(("[", "{")):
            return super().decode_complex_value(field_name, field_info, value)

        # Slow path: try JSON first; on failure treat as comma-separated list
        try:
            return super().decode_complex_value(field_name, field_info, value)
        except Exception:
            return [item.strip() for item in stripped.split(",") if item.strip()]


class _CSVAwareEnvSource(EnvSettingsSource):
    """Same CSV-splitting logic for raw environment variables.

    Needed in Docker / CI where values arrive via environment variables
    (not from a .env file) — e.g. when docker compose passes .env as env vars
    to the container. Without this, SUPPORTED_LANGUAGES=en,hi,ta fails because
    EnvSettingsSource calls json.loads() and the bare CSV string is not JSON.
    """

    def decode_complex_value(
        self, field_name: str, field_info: Any, value: Any
    ) -> Any:
        if not isinstance(value, str):
            return super().decode_complex_value(field_name, field_info, value)
        stripped = value.strip()
        if stripped.startswith(("[", "{")):
            return super().decode_complex_value(field_name, field_info, value)
        try:
            return super().decode_complex_value(field_name, field_info, value)
        except Exception:
            return [item.strip() for item in stripped.split(",") if item.strip()]


# ── Settings ──────────────────────────────────────────────────────────────────

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ───────────────────────────────────────────────────────
    app_name: str = "Enterprise Document Q&A Agent"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"

    # ── LLM Provider ─────────────────────────────────────────────
    # "ollama" → local free, "openai" → GPT-4o-mini cloud
    # Switching providers requires only a .env change, no code change.
    llm_provider: str = "ollama"
    llm_model: str = "llama3.1:8b"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048

    # ── Ollama ────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"

    # ── OpenAI ────────────────────────────────────────────────────
    # Used when llm_provider="openai".
    # Also used for Vision API (Tier 4 image extraction) regardless of
    # llm_provider — Vision requires GPT-4o, not available via Ollama.
    openai_api_key: Optional[str] = None

    # Model used exclusively for Vision (Tier 4 image/handwriting extraction).
    # gpt-4o-mini keeps cost low; switch to gpt-4o for better handwriting accuracy.
    vision_model: str = "gpt-4o-mini"

    # ── Embeddings ────────────────────────────────────────────────
    # BAAI/bge-m3  → 1024 dims, multilingual (100+ languages, default)
    # all-MiniLM-L6-v2 → 384 dims, English only, lighter/faster fallback
    # WARNING: changing this requires re-ingesting all documents —
    # vectors produced by different models are incompatible.
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    # Batch size: BGE-M3 is heavier than MiniLM, so 16 avoids OOM on CPU.
    # Increase to 32+ if running on GPU.
    embedding_batch_size: int = 16

    # ── Vector Store ──────────────────────────────────────────────
    # "pinecone" → cloud, free tier, production-grade (default)
    # "chroma"   → local, no account needed, dev/offline fallback
    vector_store_type: str = "chroma"

    # ── Pinecone ──────────────────────────────────────────────────
    # Required when vector_store_type="pinecone".
    # Index must be created with dimension=1024, metric=cosine.
    pinecone_api_key: Optional[str] = None
    pinecone_index_name: str = "enterprise-rag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # ── ChromaDB ──────────────────────────────────────────────────
    # Used when vector_store_type="chroma".
    chroma_collection_name: str = "enterprise_docs"
    chroma_persist_dir: Path = Path("./chroma_db")

    # ── Chunking ──────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 128

    # ── Retrieval ─────────────────────────────────────────────────
    retrieval_top_k: int = 5
    retrieval_score_threshold: float = 0.3

    # ── Agent ─────────────────────────────────────────────────────
    agent_max_iterations: int = 5

    # ── API ───────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_cors_origins: list[str] = Field(default=["*"])

    # ── Security ──────────────────────────────────────────────────
    # Set API_KEY in .env to require X-API-Key header on every request.
    # Leave empty (default) to disable auth — for local dev only.
    # In production, use a secrets manager; never commit the key to git.
    api_key: Optional[str] = None
    # Requests per minute per API key (or per IP when auth is disabled).
    rate_limit_per_minute: int = 60
    # Stricter limits for expensive endpoints (eval, ingest, report).
    rate_limit_heavy_per_minute: int = 10

    # ── Audit Logging ─────────────────────────────────────────────
    # Every query is logged (query_hash, latency, faithfulness, cache_hit).
    # No raw query text is stored — only a hash — for privacy.
    enable_audit_log: bool = True
    audit_db_path: Path = Path("./data/audit.db")

    # ── File Handling ─────────────────────────────────────────────
    max_file_size_mb: float = 50.0
    upload_dir: Path = Path("./uploads")
    allowed_extensions: set[str] = {".pdf", ".txt", ".md", ".docx"}

    # ── Multilingual / Translation ────────────────────────────────
    # BCP-47 codes of languages the pipeline will detect and translate.
    # "en" is always a no-op (pass-through, no API call).
    # Accepts comma-separated in .env: SUPPORTED_LANGUAGES=en,hi,ta,te
    supported_languages: list[str] = Field(
        default=["en", "hi", "ta", "te", "ml", "kn", "bn", "mr", "gu", "pa", "or"]
    )

    # ── OCR (Tier 3 — scanned / garbled PDF fallback) ─────────────
    # Tesseract language string: installed packs joined with "+".
    # On Linux:   apt-get install tesseract-ocr-hin tesseract-ocr-tam ...
    # On Windows: download .traineddata files from Tesseract GitHub.
    tesseract_languages: str = "eng+hin+tam+tel+mal+kan+ben+mar+guj+pan+ori"

    # Pages with fewer chars than this are assumed scanned → OCR.
    ocr_chars_threshold: int = 100

    # Pages where more than this fraction of chars are non-ASCII are
    # assumed garbled (wrong font encoding) → OCR.
    ocr_garbled_threshold: float = 0.30

    # ── Reranking ─────────────────────────────────────────────────
    # Cross-encoder reranking: retrieve reranker_candidate_k chunks,
    # rerank with cross-encoder, return top retrieval_top_k.
    # reranker_type: "cross_encoder" (local, free) | "llm" (GPT-4 quality, costs tokens)
    enable_reranking: bool = True
    reranker_type: str = "cross_encoder"
    reranker_candidate_k: int = 20

    # ── Semantic Cache ────────────────────────────────────────────
    # Two-tier cache: exact hash (O(1)) + semantic similarity (cosine).
    # TTL: entries expire after this many seconds.
    # Threshold: 0.92 means queries must be 92% similar to be a cache hit.
    enable_semantic_cache: bool = True
    cache_similarity_threshold: float = 0.92
    cache_ttl_seconds: int = 3600
    cache_max_entries: int = 500

    # ── Query Optimization ────────────────────────────────────────
    # When enabled, classifies the query and applies a retrieval strategy:
    #   adaptive   → auto-selects based on query type (recommended)
    #   hyde       → generate hypothetical doc, embed that
    #   multi_query → rephrase N times, merge results
    #   decompose  → split into sub-questions, answer each
    enable_query_optimization: bool = False
    query_optimization_strategy: str = "adaptive"

    # ── Guardrails ────────────────────────────────────────────────
    # Input: prompt injection detection, length validation.
    # Output: PII redaction (email, phone, Aadhaar, PAN), confidence flag.
    enable_guardrails: bool = True

    # ── Faithfulness / Quality Control (Level 2) ──────────────────
    # After answer generation, score how grounded the answer is in
    # retrieved context. Costs one extra LLM call per query.
    # Disable to save ~0.2s and a small token cost.
    enable_faithfulness_check: bool = True
    faithfulness_threshold: float = 0.6

    # ── Validators ────────────────────────────────────────────────

    @field_validator("upload_dir", "chroma_persist_dir", mode="after")
    @classmethod
    def _ensure_dir(cls, v: Path) -> Path:
        """Create directories on startup so the app never crashes on missing dirs."""
        v.mkdir(parents=True, exist_ok=True)
        return v

    # ── Custom source wiring ───────────────────────────────────────

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        **kwargs: Any,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """
        Replace the default DotEnvSettingsSource with our CSV-aware subclass.
        Priority order (highest → lowest): init → env vars → .env file → secrets.

        **kwargs absorbs the 'file_secret_settings' / 'secrets_dir' parameter
        whose name changed between pydantic-settings 2.x minor versions.
        """
        secret_source = next(iter(kwargs.values()), None)
        sources: tuple = (
            init_settings,
            _CSVAwareEnvSource(settings_cls),
            _CSVAwareDotEnvSource(settings_cls),
        )
        if secret_source is not None:
            sources = sources + (secret_source,)
        return sources


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Singleton settings factory.
    lru_cache ensures .env is read exactly once — not on every request.
    """
    return Settings()
