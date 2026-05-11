"""
metrics.py — Prometheus metrics for the Enterprise Document Q&A Agent.

Exposes a /metrics endpoint (scraped by Prometheus every 15s).
All metrics are registered as module-level singletons — importing this
module is safe from any number of modules; the registry is shared.

Metric naming follows Prometheus conventions:
  - snake_case
  - {namespace}_{subsystem}_{name}_{unit}
  - _total suffix for counters
  - _seconds suffix for latency
  - _bytes suffix for sizes

INTERVIEW TALKING POINT:
"Prometheus pulls metrics by scraping /metrics at a fixed interval.
Push-based alternatives (StatsD, Datadog Agent) require a sidecar.
Prometheus pull is simpler for Kubernetes — the pod exposes /metrics
and Prometheus discovers it via ServiceMonitor CRDs."
"""

from __future__ import annotations

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    Info,
    REGISTRY,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

# ── Application info ──────────────────────────────────────────────────────────

APP_INFO = Info(
    "docqa_app",
    "Enterprise Document Q&A Agent build information",
)


# ── HTTP request metrics ──────────────────────────────────────────────────────

HTTP_REQUESTS_TOTAL = Counter(
    "docqa_http_requests_total",
    "Total HTTP requests handled",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "docqa_http_request_duration_seconds",
    "HTTP request latency",
    ["endpoint"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
)


# ── Query pipeline metrics ────────────────────────────────────────────────────

QUERY_TOTAL = Counter(
    "docqa_query_total",
    "Total queries processed",
    ["query_type", "cache_hit"],
)

QUERY_DURATION_SECONDS = Histogram(
    "docqa_query_duration_seconds",
    "End-to-end query latency",
    ["query_type"],
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0],
)

QUERY_ERRORS_TOTAL = Counter(
    "docqa_query_errors_total",
    "Total query errors",
    ["error_type"],
)

FAITHFULNESS_SCORE = Histogram(
    "docqa_faithfulness_score",
    "Distribution of faithfulness scores (LLM-as-judge, 0–1)",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

RETRIEVAL_SCORE = Histogram(
    "docqa_retrieval_score",
    "Distribution of top-chunk retrieval similarity scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

AGENT_ITERATIONS = Histogram(
    "docqa_agent_iterations",
    "Number of LangGraph iterations per query",
    buckets=[1, 2, 3, 4, 5],
)

CRAG_CHUNKS_DROPPED_TOTAL = Counter(
    "docqa_crag_chunks_dropped_total",
    "Chunks dropped by CRAG relevance grading",
)

CRAG_WEB_FALLBACK_TOTAL = Counter(
    "docqa_crag_web_fallback_total",
    "Times CRAG triggered web search fallback",
)


# ── Cache metrics ─────────────────────────────────────────────────────────────

CACHE_HITS_TOTAL = Counter(
    "docqa_cache_hits_total",
    "Semantic cache hits",
    ["hit_type"],  # "exact" | "semantic"
)

CACHE_MISSES_TOTAL = Counter(
    "docqa_cache_misses_total",
    "Semantic cache misses",
)

CACHE_SIZE = Gauge(
    "docqa_cache_size_entries",
    "Current number of entries in the semantic cache",
)


# ── Ingestion metrics ─────────────────────────────────────────────────────────

INGEST_DOCUMENTS_TOTAL = Counter(
    "docqa_ingest_documents_total",
    "Total documents ingested",
    ["source_type", "status"],  # source_type: "file"|"url", status: "success"|"error"
)

INGEST_CHUNKS_TOTAL = Counter(
    "docqa_ingest_chunks_total",
    "Total chunks stored across all ingestions",
)

INGEST_CHUNKS_SKIPPED_TOTAL = Counter(
    "docqa_ingest_chunks_skipped_total",
    "Chunks skipped by incremental ingestion (already in store)",
)

INGEST_DURATION_SECONDS = Histogram(
    "docqa_ingest_duration_seconds",
    "Document ingestion duration",
    ["source_type"],
    buckets=[1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0],
)


# ── Vector store metrics ──────────────────────────────────────────────────────

VECTOR_STORE_SIZE = Gauge(
    "docqa_vector_store_chunks_total",
    "Total chunks currently in the vector store",
)

EMBEDDING_CACHE_HITS_TOTAL = Counter(
    "docqa_embedding_cache_hits_total",
    "Embedding cache hits (content hash → cached vector)",
)

EMBEDDING_ENCODE_DURATION_SECONDS = Histogram(
    "docqa_embedding_encode_duration_seconds",
    "Time to encode a batch of chunks",
    buckets=[0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
)


# ── System metrics ────────────────────────────────────────────────────────────

ACTIVE_SESSIONS = Gauge(
    "docqa_active_sessions",
    "Number of active conversation sessions in memory",
)


# ── Helper: record a completed query ─────────────────────────────────────────

def record_query(
    query_type: str,
    cache_hit: bool,
    duration_seconds: float,
    faithfulness: float,
    iterations: int,
    top_score: float | None = None,
    error: str | None = None,
) -> None:
    """Convenience function to record all metrics for one completed query."""
    hit_label = "true" if cache_hit else "false"
    QUERY_TOTAL.labels(query_type=query_type, cache_hit=hit_label).inc()
    QUERY_DURATION_SECONDS.labels(query_type=query_type).observe(duration_seconds)
    AGENT_ITERATIONS.observe(iterations)

    if faithfulness >= 0:
        FAITHFULNESS_SCORE.observe(faithfulness)

    if top_score is not None:
        RETRIEVAL_SCORE.observe(top_score)

    if error:
        QUERY_ERRORS_TOTAL.labels(error_type=type(error).__name__).inc()


def metrics_response() -> tuple[bytes, str]:
    """Return (body, content_type) suitable for a FastAPI Response."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def init_app_info(version: str, env: str = "production") -> None:
    """Call once at startup to set build-info labels."""
    APP_INFO.info({"version": version, "environment": env})
