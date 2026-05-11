"""
main.py — FastAPI application layer.

Endpoints:
  GET    /health                  — liveness + readiness check
  GET    /stats                   — vector store statistics
  GET    /sources                 — list ingested documents (registry-backed)
  DELETE /sources/{name}          — remove a document
  POST   /ingest                  — upload + ingest synchronously
  POST   /ingest/async            — upload + ingest in background, returns job_id
  GET    /ingest/status/{job_id}  — poll background ingestion job
  POST   /query                   — full answer, returned when complete
  POST   /query/stream            — same agent, tokens streamed as SSE
  POST   /report                  — generate structured report from documents
  GET    /report/download         — same report, returned as PDF file
  GET    /cache/stats             — semantic cache statistics
  POST   /cache/clear             — clear the semantic cache
  POST   /eval/generate           — auto-generate RAGAS eval dataset from docs
  POST   /eval/run                — run RAGAS evaluation on generated dataset
  GET    /debug/search            — raw retrieval scores (no threshold filter)
  GET    /tuner/params            — current values of all tunable parameters
  PATCH  /tuner/params            — apply runtime parameter overrides (no restart)
"""

import asyncio
import io
import json
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Literal, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Request, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from slowapi.errors import RateLimitExceeded
from slowapi import _rate_limit_exceeded_handler

from fastapi.responses import Response as FastAPIResponse

from src.improvements.enhanced_graph import run_enhanced_agent, get_cache
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.vector_store import VectorStore
from src.retrieval.embeddings import MODEL_DIMENSIONS
from src.core.config import get_settings
from src.core.logger import get_logger
from src.core.audit import get_audit_logger, AuditRecord
from src.core.circuit_breaker import get_all_statuses as get_breaker_statuses
from src.core.metrics import (
    record_query, metrics_response, init_app_info,
    HTTP_REQUESTS_TOTAL, HTTP_REQUEST_DURATION_SECONDS,
    INGEST_DOCUMENTS_TOTAL, INGEST_CHUNKS_TOTAL, INGEST_DURATION_SECONDS,
    VECTOR_STORE_SIZE, CACHE_SIZE,
)
from src.api.auth import verify_api_key, limiter

logger = get_logger(__name__)
settings = get_settings()

# ── Sources registry (fast local alternative to Pinecone zero-vector scan) ────
_REGISTRY_PATH = Path("./data/sources_registry.json")


def _load_registry() -> list[str]:
    if _REGISTRY_PATH.exists():
        try:
            return json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def _save_registry(sources: list[str]) -> None:
    _REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    _REGISTRY_PATH.write_text(
        json.dumps(sorted(set(sources))), encoding="utf-8"
    )


def _register_source(name: str) -> None:
    existing = _load_registry()
    if name not in existing:
        _save_registry(existing + [name])


def _unregister_source(name: str) -> None:
    _save_registry([s for s in _load_registry() if s != name])


# ── Background job registry ───────────────────────────────────────────────────
_ingest_jobs: dict[str, dict] = {}


# ── Lifespan: pre-warm embedding model on startup ─────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Startup: pre-warming BGE-M3 embedding model…")
    init_app_info(version=settings.app_version)
    loop = asyncio.get_event_loop()
    try:
        await loop.run_in_executor(
            None,
            lambda: vector_store.embedding_model.encode_single("warmup query"),
        )
        logger.info("BGE-M3 pre-warmed successfully")
    except Exception as e:
        logger.warning(f"BGE-M3 pre-warm failed (will lazy-load): {e}")
    yield
    logger.info("API shutting down")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Production-grade RAG + Agentic AI Q&A system. "
        "Upload documents, ask questions, get cited answers. "
        "Supports streaming responses, structured report generation, "
        "semantic caching, cross-encoder reranking, and RAGAS evaluation."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ── Shared singletons ─────────────────────────────────────────────────────────
pipeline = IngestionPipeline()
vector_store = VectorStore()


# ── Middleware ────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_and_record_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    start = time.time()
    logger.info(f"[{request_id}] {request.method} {request.url.path}")
    response = await call_next(request)
    duration_s = time.time() - start
    logger.info(f"[{request_id}] {response.status_code} — {duration_s*1000:.1f}ms")

    # Skip /metrics itself to avoid self-referential noise
    path = request.url.path
    if path != "/metrics":
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            endpoint=path,
            status_code=str(response.status_code),
        ).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(endpoint=path).observe(duration_s)

    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error. Please try again."},
    )


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class PipelineOptions(BaseModel):
    """Per-request pipeline controls — override .env defaults per call."""
    enable_reranking: bool = Field(
        default=True, description="Enable cross-encoder or LLM reranking"
    )
    reranker_type: Literal["cross_encoder", "llm"] = Field(
        default="cross_encoder",
        description="cross_encoder: local, fast. llm: GPT-quality, costs tokens.",
    )
    enable_cache: bool = Field(
        default=True, description="Check/populate semantic cache"
    )
    enable_query_optimization: bool = Field(
        default=False, description="Apply HyDE/multi-query/decompose before retrieval"
    )
    query_strategy: Literal["adaptive", "hyde", "multi_query", "decompose"] = Field(
        default="adaptive",
        description="Query optimization strategy when enable_query_optimization=True",
    )
    enable_guardrails: bool = Field(
        default=True, description="Input injection detection + output PII redaction"
    )
    enable_contextual_compression: bool = Field(
        default=False, description="LLM-based chunk compression to extract only relevant excerpts"
    )


class QueryRequest(BaseModel):
    query: str = Field(
        ..., min_length=3, max_length=1000,
        description="The question to ask the document Q&A agent",
        json_schema_extra={"example": "What are the key findings in the report?"},
    )
    source_filter: Optional[str] = Field(
        None, description="Restrict retrieval to a specific document",
    )
    pipeline: PipelineOptions = Field(
        default_factory=PipelineOptions,
        description="Per-request pipeline controls",
    )
    session_id: Optional[str] = Field(
        None,
        description=(
            "Session identifier for conversational memory. "
            "Omit to start a new session; reuse across turns for follow-up questions."
        ),
    )


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    iterations: int
    query: str
    processing_time_ms: float
    cache_hit: bool = False
    cache_age_minutes: Optional[float] = None
    warnings: list[str] = []
    chunk_scores: list[dict] = []
    faithfulness_score: float = -1.0
    session_id: str = ""
    query_type: str = ""


class URLIngestRequest(BaseModel):
    url: str = Field(
        ...,
        description="HTTP/HTTPS URL of the web page to ingest",
        json_schema_extra={"example": "https://example.com/article"},
    )


class IngestResponse(BaseModel):
    file_name: str
    success: bool
    chunks_stored: int
    error: str = ""


class HealthResponse(BaseModel):
    status: str
    version: str
    vector_store_chunks: int
    ingested_sources: list[str]
    vector_store_backend: str
    embedding_model: str
    embedding_model_ready: bool
    circuit_breakers: list[dict] = []
    audit_summary: dict = {}


class ReportRequest(BaseModel):
    source: Optional[str] = Field(
        None,
        description="Specific document filename. If omitted, all ingested documents are used.",
        json_schema_extra={"example": "annual_report_2024.pdf"},
    )
    report_type: Literal["financial", "summary", "general"] = Field(
        "financial",
        description="Type of report to generate.",
    )


class ReportResponse(BaseModel):
    report: str
    source: str
    report_type: str
    sections_found: list[str]
    language_detected: str
    chunks_used: int
    processing_time_ms: float


# ── Report prompts ────────────────────────────────────────────────────────────

_REPORT_PROMPTS: dict[str, str] = {
    "financial": """You are a senior financial analyst. Analyze the document content below and produce a comprehensive financial report.

DOCUMENT CONTEXT:
{context}

Generate a structured report in **English** using these exact section headers (use markdown):

# Executive Summary
# Revenue & Income Analysis
# Expense Breakdown
# Profit & Loss Summary
# Key Financial Ratios
# Year-over-Year Comparison
# Risk Factors
# Key Highlights & Observations

RULES:
- Base every statement strictly on the provided content — do not invent figures.
- If data for a section is absent, write exactly: *Data not available in document.*
- Include specific numbers, percentages, currency values, and dates wherever present.
- Always write in English even if the source document is in another language.
- Use markdown tables for financial figures where appropriate.""",

    "summary": """You are a professional document analyst. Read the content below and produce a clear summary report.

DOCUMENT CONTEXT:
{context}

Generate a structured report in **English** using these exact section headers:

# Document Overview
# Key Points
# Important Dates & Numbers
# Conclusions

RULES:
- Capture all significant information from the content.
- Use bullet points for lists of items.
- Always write in English even if the source document is in another language.
- If a section has no relevant data, write: *Not found in document.*""",

    "general": """You are a professional document analyst. Read the content below and produce a clear general report.

DOCUMENT CONTEXT:
{context}

Generate a structured report in **English** using these exact section headers:

# Overview
# Main Topics
# Key Information
# Summary

RULES:
- Cover all major themes and topics present in the content.
- Always write in English even if the source document is in another language.
- If a section has no relevant data, write: *Not found in document.*""",
}

_REPORT_TEMPERATURES: dict[str, float] = {
    "financial": 0.1,
    "summary":   0.3,
    "general":   0.3,
}

_LANG_NAMES: dict[str, str] = {
    "en": "English", "hi": "Hindi",    "ta": "Tamil",
    "te": "Telugu",  "ml": "Malayalam", "kn": "Kannada",
    "bn": "Bengali", "mr": "Marathi",  "gu": "Gujarati",
    "pa": "Punjabi", "or": "Odia",     "ur": "Urdu",
}


# ── System endpoints ──────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    stats = vector_store.get_stats()
    sources = _load_registry() or stats.get("sources", [])

    # Check embedding model readiness with a cheap probe encode
    embedding_ready = False
    try:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: vector_store.embedding_model.encode_single("health check"),
        )
        embedding_ready = True
    except Exception as e:
        logger.warning(f"Health: embedding model not ready — {e}")

    overall_status = "healthy" if embedding_ready else "degraded"

    return HealthResponse(
        status=overall_status,
        version=settings.app_version,
        vector_store_chunks=stats["total_chunks"],
        ingested_sources=sources,
        vector_store_backend=stats.get("backend", settings.vector_store_type),
        embedding_model=settings.embedding_model,
        embedding_model_ready=embedding_ready,
        circuit_breakers=get_breaker_statuses(),
        audit_summary=get_audit_logger().summary(),
    )


@app.get("/metrics", tags=["System"], include_in_schema=False)
async def prometheus_metrics():
    """
    Prometheus scrape endpoint.

    Exposes all registered metrics in the Prometheus text format.
    Scrape interval recommended: 15s.
    Configure in prometheus.yml:
        - job_name: 'docqa'
          static_configs:
            - targets: ['api:8000']

    INTERVIEW: Why exclude from OpenAPI schema (include_in_schema=False)?
    The /metrics endpoint returns Prometheus text format, not JSON.
    Including it in Swagger would confuse API consumers — it's an
    infrastructure endpoint for Prometheus, not a user-facing API.
    """
    # Update gauges with current state (point-in-time snapshot)
    try:
        stats = vector_store.get_stats()
        VECTOR_STORE_SIZE.set(stats.get("total_chunks", 0))
    except Exception:
        pass
    try:
        cache_stats = get_cache().get_stats()
        CACHE_SIZE.set(cache_stats.get("total_entries", 0))
    except Exception:
        pass

    body, content_type = metrics_response()
    return FastAPIResponse(content=body, media_type=content_type)


@app.get("/stats", tags=["System"])
async def get_stats():
    return vector_store.get_stats()


@app.get("/debug/search", tags=["System"])
async def debug_search(
    q: str = Query(..., description="Query string to test retrieval"),
    top_k: int = Query(10, description="Number of raw results to return"),
):
    """
    Returns raw retrieval results WITHOUT applying the score threshold.
    Use to diagnose why a query returns no results — compare scores against
    RETRIEVAL_SCORE_THRESHOLD in .env. NOT for production use.
    """
    query_embedding = vector_store.embedding_model.encode_single(q)
    raw = vector_store._backend.query(
        query_embedding=query_embedding,
        top_k=top_k,
        filter_dict=None,
    )
    results = [
        {
            "score": round(score, 4),
            "passes_threshold": score >= settings.retrieval_score_threshold,
            "source": meta.get("source", "unknown"),
            "chunk_index": meta.get("chunk_index", 0),
            "content_preview": content[:300] + ("…" if len(content) > 300 else ""),
        }
        for content, meta, score in raw
    ]
    return {
        "query": q,
        "threshold": settings.retrieval_score_threshold,
        "total_raw_results": len(results),
        "passing_threshold": sum(1 for r in results if r["passes_threshold"]),
        "results": results,
    }


# ── Cache endpoints ───────────────────────────────────────────────────────────

@app.get("/cache/stats", tags=["Cache"])
async def cache_stats():
    """Return semantic cache statistics: hit rate, exact/semantic hits, misses."""
    return get_cache().get_stats()


@app.post("/cache/clear", tags=["Cache"])
async def cache_clear():
    """Clear all cached query-answer pairs."""
    get_cache().invalidate_all()
    logger.info("Semantic cache cleared via API")
    return {"message": "Cache cleared", "entries_removed": "all"}


# ── Document endpoints ────────────────────────────────────────────────────────

@app.get("/sources", tags=["Documents"])
async def list_sources():
    """List ingested document names from local registry (fast, no DB query)."""
    sources = _load_registry()
    if not sources:
        # fallback to vector store if registry is empty
        sources = pipeline.get_ingested_sources()
    return {"sources": sources, "count": len(sources)}


@app.delete("/sources/{source_name:path}", tags=["Documents"])
async def delete_source(source_name: str):
    success = pipeline.delete_source(source_name)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Source '{source_name}' not found or could not be deleted",
        )
    _unregister_source(source_name)
    get_cache().invalidate_all()
    logger.info(f"Source deleted: {source_name} — cache invalidated")
    return {"message": f"Source '{source_name}' deleted successfully"}


@app.post("/ingest", response_model=IngestResponse, tags=["Documents"],
          dependencies=[Depends(verify_api_key)])
@limiter.limit(f"{settings.rate_limit_heavy_per_minute}/minute")
async def ingest_document(request: Request, file: UploadFile = File(...)):
    """Synchronous ingestion — blocks until complete. For large files use /ingest/async."""
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=(
                f"File type '{file_ext}' not supported. "
                f"Allowed: {sorted(settings.allowed_extensions)}"
            ),
        )

    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_file_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {size_mb:.1f} MB. Max: {settings.max_file_size_mb} MB",
        )

    save_path = settings.upload_dir / file.filename
    with open(save_path, "wb") as f:
        f.write(content)
    logger.info(f"Saved upload: {save_path} ({size_mb:.2f} MB)")

    ingest_start = time.time()
    result = pipeline.ingest_file(save_path)
    ingest_elapsed = time.time() - ingest_start
    if result.success:
        _register_source(result.file_name)
        get_cache().invalidate_all()
        logger.info(f"Ingestion done: {result.file_name} → {result.chunks_stored} chunks — cache invalidated")

    INGEST_DOCUMENTS_TOTAL.labels(
        source_type="file",
        status="success" if result.success else "error",
    ).inc()
    if result.success:
        INGEST_CHUNKS_TOTAL.inc(result.chunks_stored)
    INGEST_DURATION_SECONDS.labels(source_type="file").observe(ingest_elapsed)

    return IngestResponse(
        file_name=result.file_name,
        success=result.success,
        chunks_stored=result.chunks_stored,
        error=result.error,
    )


@app.post("/ingest/async", tags=["Documents"],
          dependencies=[Depends(verify_api_key)])
@limiter.limit(f"{settings.rate_limit_heavy_per_minute}/minute")
async def ingest_document_async(
    request: Request,
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """
    Non-blocking ingestion — returns a job_id immediately.
    Poll GET /ingest/status/{job_id} for progress.

    When CELERY_BROKER_URL or REDIS_URL is configured the task is dispatched
    to a Celery worker (durable, retryable, visible in Flower).
    Otherwise falls back to FastAPI BackgroundTasks (in-process, simpler).

    INTERVIEW: Why Celery over BackgroundTasks?
    BackgroundTasks run in the API process — if the pod restarts the task is
    lost with no retry. Celery pushes the task to Redis so it survives pod
    restarts, supports automatic retries, and is observable via Flower.
    Large PDFs can take minutes; Celery lets the API stay responsive.
    """
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"File type '{file_ext}' not supported.",
        )

    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_file_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {size_mb:.1f} MB. Max: {settings.max_file_size_mb} MB",
        )

    job_id = str(uuid.uuid4())[:8]
    save_path = settings.upload_dir / file.filename
    with open(save_path, "wb") as f:
        f.write(content)

    _ingest_jobs[job_id] = {
        "status": "pending",
        "file_name": file.filename,
        "chunks_stored": 0,
        "error": "",
        "started_at": time.time(),
        "backend": "celery" if settings.celery_broker_url else "background",
    }

    use_celery = bool(settings.celery_broker_url)
    if use_celery:
        try:
            from src.workers.tasks import ingest_document_task
            task = ingest_document_task.apply_async(
                kwargs={"file_path": str(save_path), "job_id": job_id},
                task_id=job_id,
            )
            _ingest_jobs[job_id]["celery_task_id"] = task.id
            logger.info(
                f"Celery ingestion dispatched: job_id={job_id} "
                f"task_id={task.id} file={file.filename}"
            )
        except Exception as e:
            logger.warning(f"Celery dispatch failed ({e}), falling back to BackgroundTasks")
            background_tasks.add_task(_run_ingestion_background, job_id, save_path)
    else:
        background_tasks.add_task(_run_ingestion_background, job_id, save_path)
        logger.info(f"Background ingestion started: job_id={job_id} file={file.filename}")

    return {"job_id": job_id, "status": "pending", "file_name": file.filename}


@app.get("/ingest/status/{job_id}", tags=["Documents"])
async def ingest_status(job_id: str):
    """
    Poll status of a background ingestion job.

    When the job was dispatched to Celery, also queries Celery for the
    live task state (PENDING / STARTED / SUCCESS / FAILURE / RETRY).
    """
    job = _ingest_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    elapsed = round(time.time() - job.get("started_at", time.time()), 1)

    # Enrich with live Celery state if available
    celery_task_id = job.get("celery_task_id")
    if celery_task_id and job.get("status") not in ("done", "failed"):
        try:
            from celery.result import AsyncResult
            from src.workers.celery_app import celery_app
            result = AsyncResult(celery_task_id, app=celery_app)
            celery_state = result.state  # PENDING/STARTED/SUCCESS/FAILURE/RETRY

            if celery_state == "SUCCESS" and result.result:
                task_result = result.result
                job.update({
                    "status": "done" if task_result.get("success") else "failed",
                    "chunks_stored": task_result.get("chunks_stored", 0),
                    "error": task_result.get("error", ""),
                })
            elif celery_state == "FAILURE":
                job.update({"status": "failed", "error": str(result.result)})
            elif celery_state in ("STARTED", "RETRY"):
                job["status"] = "running"
            # PENDING → leave as-is
        except Exception as e:
            logger.debug("Celery state fetch failed: %s", e)

    return {**job, "elapsed_seconds": elapsed}


def _run_ingestion_background(job_id: str, file_path: Path) -> None:
    """Background task: run full ingestion pipeline, update job registry."""
    _ingest_jobs[job_id]["status"] = "running"
    try:
        result = pipeline.ingest_file(file_path)
        if result.success:
            _register_source(result.file_name)
            get_cache().invalidate_all()
        _ingest_jobs[job_id].update({
            "status": "done" if result.success else "failed",
            "chunks_stored": result.chunks_stored,
            "error": result.error,
        })
        logger.info(
            f"Background ingestion {job_id}: "
            f"{'done' if result.success else 'failed'} — "
            f"{result.chunks_stored} chunks"
        )
    except Exception as e:
        logger.exception(f"Background ingestion {job_id} crashed: {e}")
        _ingest_jobs[job_id].update({"status": "failed", "error": str(e)})


@app.post("/ingest/url", tags=["Documents"],
          dependencies=[Depends(verify_api_key)])
@limiter.limit(f"{settings.rate_limit_heavy_per_minute}/minute")
async def ingest_url(request: Request, body: URLIngestRequest):
    """
    Fetch a web page and ingest it into the document knowledge base.

    The URL is fetched, stripped of HTML noise, converted to Markdown,
    then run through the standard chunking → embedding → storage pipeline.

    Returns the same IngestResponse as /ingest.

    INTERVIEW: This uses the url_loader module which produces a RawDocument
    identical in structure to what the PDF loader produces. The ingestion
    pipeline is completely unaware of the source — it just receives text.
    """
    loop = asyncio.get_event_loop()

    try:
        raw_doc = await loop.run_in_executor(
            None,
            lambda: _fetch_url_document(body.url),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"URL fetch failed: {e}")

    result = await loop.run_in_executor(
        None,
        lambda: pipeline.ingest_raw_text(
            text=raw_doc.content,
            source_name=raw_doc.source_name,
            metadata=raw_doc.metadata,
        ),
    )

    if result.success:
        _register_source(result.file_name)
        get_cache().invalidate_all()
        logger.info(f"URL ingested: {body.url} → {result.chunks_stored} chunks")

    return IngestResponse(
        file_name=result.file_name,
        success=result.success,
        chunks_stored=result.chunks_stored,
        error=result.error,
    )


def _fetch_url_document(url: str):
    """Thin wrapper to keep import inside background thread."""
    from src.ingestion.url_loader import load_url
    return load_url(url)


def _run_online_ragas(query: str, agent_result: dict) -> None:
    """
    Run online RAGAS evaluation on a sampled live query.

    Called in a background executor for sample_rate % of queries.
    Results are appended to the audit log so they appear in /audit/recent.

    Metrics computed:
    - faithfulness: is the answer grounded in retrieved context?
    - answer_relevance: does the answer address the question?
    """
    try:
        from src.improvements.evaluation.evaluator import RAGEvaluator, EvalSample
        evaluator = RAGEvaluator()

        answer = agent_result.get("answer", "")
        context = " ".join(
            c.get("content_preview", "") for c in agent_result.get("chunk_scores", [])
        )
        if not answer or not context:
            return

        sample = EvalSample(
            question=query,
            ground_truth_answer=answer,
            ground_truth_context=context,
        )
        result = evaluator.evaluate_sample(
            sample=sample,
            generated_answer=answer,
            retrieved_context=context,
        )

        logger.info(
            "Online RAGAS | faithfulness=%.3f | relevance=%.3f | query='%s'",
            result.faithfulness_score,
            result.answer_relevance_score,
            query[:60],
        )

        # Write to audit log for trend monitoring
        get_audit_logger().log(AuditRecord(
            query=f"[RAGAS_SAMPLE] {query}",
            latency_ms=0,
            faithfulness_score=result.faithfulness_score,
            cache_hit=False,
            retrieval_chunks=0,
            warning_count=0,
            error="",
        ))
    except Exception as e:
        logger.warning("Online RAGAS evaluation failed: %s", e)


# ── Query endpoints ───────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse, tags=["Query"],
          dependencies=[Depends(verify_api_key)])
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
async def query_documents(request: Request, body: QueryRequest):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    start = time.time()
    logger.info(f"Query: '{body.query[:80]}'")

    pipeline_opts = body.pipeline.model_dump()
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: run_enhanced_agent(
            body.query,
            pipeline_options=pipeline_opts,
            session_id=body.session_id,
        ),
    )
    elapsed_ms = (time.time() - start) * 1000
    logger.info(
        f"Query done in {elapsed_ms:.0f}ms | "
        f"cache_hit={result.get('cache_hit')} | "
        f"faithfulness={result.get('faithfulness_score')}"
    )

    # Prometheus metrics
    top_score = result.get("chunk_scores", [{}])[0].get("score") if result.get("chunk_scores") else None
    record_query(
        query_type=result.get("query_type", "unknown"),
        cache_hit=result.get("cache_hit", False),
        duration_seconds=elapsed_ms / 1000,
        faithfulness=result.get("faithfulness_score", -1.0),
        iterations=result.get("iterations", 0),
        top_score=top_score,
        error=result.get("error") or None,
    )

    # Online RAGAS sampling — run evaluation on a sample of live queries
    import random
    if settings.online_eval_sample_rate > 0 and random.random() < settings.online_eval_sample_rate:
        loop.run_in_executor(None, lambda: _run_online_ragas(body.query, result))

    # Audit log — non-blocking, never fails the request
    get_audit_logger().log(AuditRecord(
        query=body.query,
        latency_ms=elapsed_ms,
        api_key=request.headers.get("X-API-Key"),
        faithfulness_score=result.get("faithfulness_score", -1.0),
        cache_hit=result.get("cache_hit", False),
        retrieval_chunks=len(result.get("chunk_scores", [])),
        warning_count=len(result.get("warnings", [])),
        error=result.get("error", ""),
    ))

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        iterations=result["iterations"],
        query=body.query,
        processing_time_ms=round(elapsed_ms, 1),
        cache_hit=result.get("cache_hit", False),
        cache_age_minutes=result.get("cache_age_minutes"),
        warnings=result.get("warnings", []),
        chunk_scores=result.get("chunk_scores", []),
        faithfulness_score=result.get("faithfulness_score", -1.0),
        session_id=result.get("session_id", body.session_id or ""),
        query_type=result.get("query_type", ""),
    )


@app.post("/query/stream", tags=["Query"])
async def query_documents_stream(request: QueryRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    async def event_generator() -> AsyncGenerator[str, None]:
        logger.info(f"Stream query: '{request.query[:80]}'")
        try:
            pipeline_opts = request.pipeline.model_dump()
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: run_enhanced_agent(request.query, pipeline_options=pipeline_opts),
            )

            answer: str = result.get("answer", "")
            sources: list[str] = result.get("sources", [])
            iterations: int = result.get("iterations", 0)
            error: str = result.get("error", "")

            if error and not answer:
                yield _sse({"type": "error", "content": error})
                return

            words = answer.split(" ")
            for i, word in enumerate(words):
                token = word if i == len(words) - 1 else word + " "
                yield _sse({"type": "token", "content": token})
                await asyncio.sleep(0.02)

            yield _sse({"type": "sources", "sources": sources, "iterations": iterations})
            yield _sse({
                "type": "metadata",
                "cache_hit": result.get("cache_hit", False),
                "cache_age_minutes": result.get("cache_age_minutes"),
                "faithfulness_score": result.get("faithfulness_score", -1.0),
                "warnings": result.get("warnings", []),
                "chunk_scores": result.get("chunk_scores", []),
            })
            yield _sse({"type": "done"})

        except Exception as e:
            logger.exception(f"Streaming agent error: {e}")
            yield _sse({"type": "error", "content": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ── Evaluation endpoints ──────────────────────────────────────────────────────

@app.get("/audit/recent", tags=["System"])
async def audit_recent(
    limit: int = Query(50, ge=1, le=500),
    _auth=Depends(verify_api_key),
):
    """
    Return the most recent query audit records.
    Useful for monitoring latency, faithfulness trends, and error rates.
    Query text is stored as a hash only — no PII.
    """
    return {
        "records": get_audit_logger().recent(limit=limit),
        "summary": get_audit_logger().summary(),
    }


@app.post("/eval/generate", tags=["Evaluation"],
          dependencies=[Depends(verify_api_key)])
@limiter.limit(f"{settings.rate_limit_heavy_per_minute}/minute")
async def generate_eval_dataset(
    request: Request,
    max_questions: int = Query(10, ge=1, le=50, description="Max Q&A pairs to generate"),
    max_chunks: int = Query(5, ge=1, le=20, description="Max document chunks to sample"),
):
    """
    Auto-generate a RAGAS evaluation dataset from ingested documents.
    Uses GPT-4o-mini to synthesise ground-truth Q&A pairs from stored chunks.

    INTERVIEW: Why synthetic eval data?
    Human annotation is expensive. Synthetic LLM-generated Q&A is a
    fast alternative to build an initial benchmark. In production,
    you'd mix synthetic with human-reviewed pairs.
    """
    try:
        from src.improvements.evaluation.evaluator import RAGEvaluator
        evaluator = RAGEvaluator()

        # Fetch sample chunks from vector store for dataset generation
        backend = vector_store._backend
        sample_chunks: list[str] = []

        if hasattr(backend, "_get_collection"):
            collection = backend._get_collection()
            results = collection.get(limit=max_chunks * 3, include=["documents"])
            sample_chunks = [d for d in (results.get("documents") or []) if d][:max_chunks * 3]
        elif hasattr(backend, "_get_index"):
            index = backend._get_index()
            dim = MODEL_DIMENSIONS.get(settings.embedding_model, 1024)
            results = index.query(
                vector=[0.0] * dim, top_k=max_chunks * 3, include_metadata=True
            )
            for match in results.get("matches", []):
                text = (match.get("metadata") or {}).get("text", "")
                if text:
                    sample_chunks.append(text)

        if not sample_chunks:
            raise HTTPException(status_code=404, detail="No document chunks found. Ingest documents first.")

        loop = asyncio.get_event_loop()
        dataset = await loop.run_in_executor(
            None,
            lambda: evaluator.generate_eval_dataset(
                document_chunks=sample_chunks,
                n_questions_per_chunk=2,
                max_chunks=max_chunks,
            ),
        )

        return {
            "generated": len(dataset),
            "dataset": [
                {
                    "question": s.question,
                    "ground_truth_answer": s.ground_truth_answer,
                    "ground_truth_context": s.ground_truth_context[:200],
                }
                for s in dataset
            ],
        }

    except ImportError as e:
        raise HTTPException(status_code=500, detail=f"Evaluator import failed: {e}")


@app.post("/eval/run", tags=["Evaluation"],
          dependencies=[Depends(verify_api_key)])
@limiter.limit(f"{settings.rate_limit_heavy_per_minute}/minute")
async def run_evaluation(
    request: Request,
    max_questions: int = Query(5, ge=1, le=20, description="Number of Q&A pairs to evaluate"),
):
    """
    Run RAGAS evaluation: generate eval dataset, then measure faithfulness,
    answer relevance, and context recall.

    INTERVIEW: What do these metrics mean?
    - Faithfulness (0-1): Is the answer grounded in retrieved context?
    - Answer Relevance (0-1): Does the answer address the question?
    - Context Recall (0-1): Did retrieval find the right chunks?
    Overall = 0.4 * faithfulness + 0.3 * relevance + 0.3 * recall
    """
    try:
        from src.improvements.evaluation.evaluator import RAGEvaluator
        evaluator = RAGEvaluator()

        # Generate dataset first
        gen_resp = await generate_eval_dataset(
            request=request, max_questions=max_questions, max_chunks=max_questions
        )
        dataset_raw = gen_resp.get("dataset", []) if isinstance(gen_resp, dict) else []

        if not dataset_raw:
            raise HTTPException(status_code=404, detail="Could not generate eval dataset")

        from src.improvements.evaluation.evaluator import EvalSample

        # Run each sample through the RAG pipeline
        eval_results = []
        for item in dataset_raw[:max_questions]:
            try:
                result = run_enhanced_agent(item["question"])
                answer = result.get("answer", "")
                retrieved_context = " ".join(
                    c.get("content_preview", "") for c in result.get("chunk_scores", [])
                )

                sample = EvalSample(
                    question=item["question"],
                    ground_truth_answer=item["ground_truth_answer"],
                    ground_truth_context=item["ground_truth_context"],
                )

                loop = asyncio.get_event_loop()
                eval_result = await loop.run_in_executor(
                    None,
                    lambda s=sample, a=answer, c=retrieved_context: evaluator.evaluate_sample(
                        sample=s, generated_answer=a, retrieved_context=c
                    ),
                )
                eval_results.append({
                    "question": item["question"],
                    "faithfulness": round(eval_result.faithfulness_score, 3),
                    "answer_relevance": round(eval_result.answer_relevance_score, 3),
                    "context_recall": round(eval_result.context_recall_score, 3),
                    "overall": round(eval_result.overall_score, 3),
                })
            except Exception as e:
                logger.warning(f"Eval sample failed: {e}")
                continue

        if not eval_results:
            raise HTTPException(status_code=500, detail="All evaluation samples failed")

        avg_faithfulness = sum(r["faithfulness"] for r in eval_results) / len(eval_results)
        avg_relevance = sum(r["answer_relevance"] for r in eval_results) / len(eval_results)
        avg_recall = sum(r["context_recall"] for r in eval_results) / len(eval_results)
        avg_overall = sum(r["overall"] for r in eval_results) / len(eval_results)

        return {
            "samples_evaluated": len(eval_results),
            "aggregate": {
                "faithfulness": round(avg_faithfulness, 3),
                "answer_relevance": round(avg_relevance, 3),
                "context_recall": round(avg_recall, 3),
                "overall_score": round(avg_overall, 3),
            },
            "per_sample": eval_results,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Evaluation run failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Report endpoints ──────────────────────────────────────────────────────────

@app.post("/report", response_model=ReportResponse, tags=["Report"],
          dependencies=[Depends(verify_api_key)])
@limiter.limit(f"{settings.rate_limit_heavy_per_minute}/minute")
async def generate_report(request: Request, body: ReportRequest):
    """
    Generate a structured report from ingested document(s).
    Uses the full document (all chunks) unlike /query which uses top-k.
    """
    start = time.time()

    if body.source:
        available = _load_registry() or vector_store.list_sources()
        if body.source not in available:
            raise HTTPException(
                status_code=404,
                detail=f"Source '{body.source}' not found. Available: {available}",
            )

    loop = asyncio.get_event_loop()
    chunks = await loop.run_in_executor(
        None, lambda: _fetch_all_chunk_texts(body.source)
    )

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No document chunks found. Please ingest documents first.",
        )

    logger.info(
        f"Report [{body.report_type}] — source='{body.source or 'all'}' "
        f"— {len(chunks)} chunks"
    )

    language_detected = _detect_doc_language(chunks)
    context = _build_context(chunks, max_chars=100_000)

    report_text = await loop.run_in_executor(
        None,
        lambda: _call_llm_for_report(context, body.report_type),
    )

    sections_found = _extract_sections(report_text)
    source_label = body.source or "All documents"
    elapsed_ms = (time.time() - start) * 1000

    return ReportResponse(
        report=report_text,
        source=source_label,
        report_type=body.report_type,
        sections_found=sections_found,
        language_detected=language_detected,
        chunks_used=len(chunks),
        processing_time_ms=round(elapsed_ms, 1),
    )


@app.get("/report/download", tags=["Report"])
async def download_report(
    source: Optional[str] = Query(None),
    report_type: str = Query("financial"),
):
    """Generate a report and return it as a downloadable PDF."""
    if report_type not in _REPORT_PROMPTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid report_type '{report_type}'. Choose: financial, summary, general",
        )

    if source:
        available = _load_registry() or vector_store.list_sources()
        if source not in available:
            raise HTTPException(
                status_code=404,
                detail=f"Source '{source}' not found. Available: {available}",
            )

    loop = asyncio.get_event_loop()
    chunks = await loop.run_in_executor(None, lambda: _fetch_all_chunk_texts(source))

    if not chunks:
        raise HTTPException(
            status_code=404, detail="No document chunks found. Ingest documents first."
        )

    context = _build_context(chunks, max_chars=100_000)
    report_text = await loop.run_in_executor(
        None, lambda: _call_llm_for_report(context, report_type)
    )

    source_label = source or "all_documents"
    title = f"{report_type.title()} Report — {source_label}"
    pdf_bytes = _markdown_to_pdf(report_text, title=title)

    safe_name = re.sub(r"[^\w\-.]", "_", source_label.replace(".pdf", ""))
    filename = f"{safe_name}_{report_type}_report.pdf"

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ── Report helpers ────────────────────────────────────────────────────────────

def _fetch_all_chunk_texts(source: Optional[str]) -> list[str]:
    backend = vector_store._backend

    if hasattr(backend, "_get_collection"):
        collection = backend._get_collection()
        if collection.count() == 0:
            return []
        where = {"source": source} if source else None
        results = collection.get(where=where, include=["documents"])
        return [d for d in (results.get("documents") or []) if d]

    if hasattr(backend, "_get_index"):
        index = backend._get_index()
        stats = index.describe_index_stats()
        total = stats.get("total_vector_count", 0)
        if total == 0:
            return []
        dim = MODEL_DIMENSIONS.get(settings.embedding_model, 1024)
        filter_dict = {"source": {"$eq": source}} if source else None
        results = index.query(
            vector=[0.0] * dim,
            top_k=min(total, 10_000),
            include_metadata=True,
            filter=filter_dict,
        )
        return [
            (match.get("metadata") or {}).get("text", "")
            for match in results.get("matches", [])
            if (match.get("metadata") or {}).get("text")
        ]

    return []


def _build_context(chunks: list[str], max_chars: int = 100_000) -> str:
    full = "\n\n---\n\n".join(chunks)
    if len(full) > max_chars:
        logger.warning(
            f"Context truncated from {len(full):,} to {max_chars:,} chars ({len(chunks)} chunks)"
        )
        return full[:max_chars] + "\n\n[... content truncated ...]"
    return full


def _call_llm_for_report(context: str, report_type: str) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage

    temperature = _REPORT_TEMPERATURES.get(report_type, 0.3)
    prompt = _REPORT_PROMPTS[report_type].format(context=context)

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=temperature,
            api_key=settings.openai_api_key,
            max_tokens=4096,
        )
    elif settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        llm = ChatOllama(
            model=settings.llm_model,
            temperature=temperature,
            base_url=settings.ollama_base_url,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")

    messages = [
        SystemMessage(content="You are an expert document analyst and report writer. Always respond in English."),
        HumanMessage(content=prompt),
    ]
    return llm.invoke(messages).content.strip()


def _detect_doc_language(chunks: list[str]) -> str:
    try:
        from langdetect import detect
        sample = " ".join(chunks[:5])[:2000]
        code = detect(sample)
        return _LANG_NAMES.get(code, code.title())
    except Exception:
        return "English"


def _extract_sections(report_text: str) -> list[str]:
    lines = report_text.splitlines()
    found = []
    for i, line in enumerate(lines):
        match = re.match(r"^#{1,3}\s+(.+)$", line)
        if not match:
            continue
        header = match.group(1).strip()
        snippet = " ".join(lines[i + 1: i + 5])
        if "not available" not in snippet.lower() and "not found" not in snippet.lower():
            found.append(header)
    return found


def _markdown_to_pdf(markdown_text: str, title: str = "Report") -> bytes:
    try:
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.lib import colors
    except ImportError:
        raise ImportError("reportlab not installed. Run: pip install reportlab")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
        title=title,
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("ReportTitle", parent=styles["Title"], fontSize=20, spaceAfter=16, textColor=colors.HexColor("#1a1a2e"))
    h1_style    = ParagraphStyle("ReportH1",    parent=styles["Heading1"], fontSize=14, spaceBefore=14, spaceAfter=6, textColor=colors.HexColor("#2c3e50"))
    h2_style    = ParagraphStyle("ReportH2",    parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#34495e"))
    body_style  = ParagraphStyle("ReportBody",  parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=4)
    code_style  = ParagraphStyle("ReportCode",  parent=styles["Code"], fontSize=8, leading=12, fontName="Courier")

    story = [
        Paragraph(title, title_style),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#7B61FF")),
        Spacer(1, 0.4 * cm),
    ]

    def _clean(text: str) -> str:
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
        text = re.sub(r"`(.+?)`", r"\1", text)
        text = text.replace("&", "&amp;").replace("<b>", "\x00b\x00").replace("</b>", "\x00/b\x00")
        text = text.replace("<i>", "\x00i\x00").replace("</i>", "\x00/i\x00")
        text = text.replace("<", "&lt;").replace(">", "&gt;")
        text = text.replace("\x00b\x00", "<b>").replace("\x00/b\x00", "</b>")
        text = text.replace("\x00i\x00", "<i>").replace("\x00/i\x00", "</i>")
        return text

    for line in markdown_text.splitlines():
        s = line.strip()
        if not s:
            story.append(Spacer(1, 0.2 * cm))
        elif s.startswith("# "):
            story.append(Paragraph(_clean(s[2:]), h1_style))
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
        elif s.startswith("## ") or s.startswith("### "):
            story.append(Paragraph(_clean(s.lstrip("#").strip()), h2_style))
        elif s.startswith("|"):
            story.append(Paragraph(s.replace("|", " | "), code_style))
        elif s.startswith("- ") or s.startswith("* "):
            story.append(Paragraph("• " + _clean(s[2:]), body_style))
        elif re.match(r"^\d+\.\s", s):
            story.append(Paragraph(_clean(s), body_style))
        else:
            story.append(Paragraph(_clean(s), body_style))

    doc.build(story)
    return buffer.getvalue()


# ── SSE helper ────────────────────────────────────────────────────────────────

def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# ── Tuner endpoints ───────────────────────────────────────────────────────────

import threading as _threading

_TUNABLE_PARAMS = {
    "hybrid_alpha":                 {"type": float, "min": 0.0, "max": 1.0},
    "retrieval_top_k":              {"type": int,   "min": 3,   "max": 15},
    "reranker_candidate_k":         {"type": int,   "min": 5,   "max": 30},
    "enable_contextual_compression": {"type": bool},
    "enable_crag":                  {"type": bool},
}
_tuner_lock = _threading.Lock()


class TunerParamUpdate(BaseModel):
    params: dict


@app.get("/tuner/params", tags=["tuner"])
async def get_tuner_params():
    """Return current values of all tunable parameters."""
    return {name: getattr(settings, name) for name in _TUNABLE_PARAMS}


@app.patch("/tuner/params", tags=["tuner"])
async def update_tuner_params(body: TunerParamUpdate):
    """
    Apply runtime parameter overrides without server restart.
    All modules share the same cached Settings singleton, so changes
    take effect on the next request.
    """
    with _tuner_lock:
        updated = {}
        for name, value in body.params.items():
            if name not in _TUNABLE_PARAMS:
                raise HTTPException(status_code=400, detail=f"Unknown tunable param: {name}")
            meta = _TUNABLE_PARAMS[name]
            typed = meta["type"](value)
            if "min" in meta and typed < meta["min"]:
                raise HTTPException(status_code=400, detail=f"{name} must be >= {meta['min']}")
            if "max" in meta and typed > meta["max"]:
                raise HTTPException(status_code=400, detail=f"{name} must be <= {meta['max']}")
            setattr(settings, name, typed)
            updated[name] = typed
    return {
        "updated": updated,
        "current": {name: getattr(settings, name) for name in _TUNABLE_PARAMS},
    }
