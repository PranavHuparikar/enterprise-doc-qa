"""
tasks.py — Celery task definitions for document ingestion.

Tasks defined here:
  ingest_document_task   — ingest a saved file from disk
  ingest_url_task        — fetch a URL and ingest its content

Both tasks:
  - Are idempotent (safe to retry; incremental ingestion skips duplicates)
  - Update the sources registry on success
  - Invalidate the semantic cache after new content is added
  - Emit structured log lines readable by Prometheus log-scraping

INTERVIEW TALKING POINT:
"Celery tasks are decorated with @celery_app.task(bind=True) so we have
access to self.retry(). On transient failures (network blip, LLM timeout)
we retry up to 3 times with 30-second backoff. On permanent failures
(corrupt PDF, unsupported format) we raise a non-retriable exception.
Flower shows all task states: PENDING → STARTED → SUCCESS / FAILURE."
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

from src.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


# ── Helpers (lazy-imported to avoid circular imports at module load time) ──────

def _get_pipeline():
    from src.ingestion.pipeline import IngestionPipeline
    return IngestionPipeline()


def _get_cache():
    from src.improvements.enhanced_graph import get_cache
    return get_cache()


def _register_source(name: str) -> None:
    registry_path = Path("./data/sources_registry.json")
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        if registry_path.exists():
            sources = json.loads(registry_path.read_text(encoding="utf-8"))
        else:
            sources = []
        if name not in sources:
            sources = sorted(set(sources + [name]))
            registry_path.write_text(json.dumps(sources), encoding="utf-8")
    except Exception as e:
        logger.warning("Could not update sources registry: %s", e)


# ── Tasks ──────────────────────────────────────────────────────────────────────

@celery_app.task(
    bind=True,
    name="docqa.ingest_document",
    max_retries=3,
    default_retry_delay=30,
    acks_late=True,
)
def ingest_document_task(
    self,
    file_path: str,
    job_id: Optional[str] = None,
) -> dict:
    """
    Ingest a document file that has already been saved to disk.

    Args:
        file_path: Absolute path to the file.
        job_id:    Optional job identifier for status tracking.

    Returns:
        dict with keys: file_name, success, chunks_stored, error
    """
    start = time.time()
    path = Path(file_path)
    logger.info(
        "Celery task STARTED | task_id=%s | job_id=%s | file=%s",
        self.request.id, job_id, path.name,
    )

    try:
        pipeline = _get_pipeline()
        result = pipeline.ingest_file(path)

        if result.success:
            _register_source(result.file_name)
            try:
                _get_cache().invalidate_all()
            except Exception as e:
                logger.warning("Cache invalidation failed: %s", e)

        elapsed = round(time.time() - start, 2)
        outcome = "SUCCESS" if result.success else "FAILURE"
        logger.info(
            "Celery task %s | task_id=%s | job_id=%s | file=%s | "
            "chunks=%d | elapsed=%.2fs",
            outcome, self.request.id, job_id, path.name,
            result.chunks_stored, elapsed,
        )

        return {
            "file_name": result.file_name,
            "success": result.success,
            "chunks_stored": result.chunks_stored,
            "error": result.error,
            "elapsed_seconds": elapsed,
        }

    except Exception as exc:
        elapsed = round(time.time() - start, 2)
        logger.exception(
            "Celery task ERROR | task_id=%s | job_id=%s | file=%s | elapsed=%.2fs | exc=%s",
            self.request.id, job_id, path.name, elapsed, exc,
        )
        # Retry on transient errors; give up on permanent ones
        if _is_transient_error(exc):
            raise self.retry(exc=exc)
        return {
            "file_name": path.name,
            "success": False,
            "chunks_stored": 0,
            "error": str(exc),
            "elapsed_seconds": elapsed,
        }


@celery_app.task(
    bind=True,
    name="docqa.ingest_url",
    max_retries=3,
    default_retry_delay=30,
    acks_late=True,
)
def ingest_url_task(self, url: str, job_id: Optional[str] = None) -> dict:
    """
    Fetch a web page and ingest its content.

    Args:
        url:    HTTP/HTTPS URL to fetch.
        job_id: Optional job identifier for status tracking.

    Returns:
        dict with keys: file_name, success, chunks_stored, error
    """
    start = time.time()
    logger.info(
        "Celery task STARTED (url) | task_id=%s | job_id=%s | url=%s",
        self.request.id, job_id, url[:100],
    )

    try:
        from src.ingestion.url_loader import load_url
        raw_doc = load_url(url)

        pipeline = _get_pipeline()
        result = pipeline.ingest_raw_text(
            text=raw_doc.content,
            source_name=raw_doc.source_name,
            metadata=raw_doc.metadata,
        )

        if result.success:
            _register_source(result.file_name)
            try:
                _get_cache().invalidate_all()
            except Exception as e:
                logger.warning("Cache invalidation failed: %s", e)

        elapsed = round(time.time() - start, 2)
        outcome = "SUCCESS" if result.success else "FAILURE"
        logger.info(
            "Celery task %s (url) | task_id=%s | url=%s | chunks=%d | elapsed=%.2fs",
            outcome, self.request.id, url[:60], result.chunks_stored, elapsed,
        )

        return {
            "file_name": result.file_name,
            "success": result.success,
            "chunks_stored": result.chunks_stored,
            "error": result.error,
            "elapsed_seconds": elapsed,
        }

    except ValueError as exc:
        # Non-retriable: bad URL, non-HTML content, 4xx response
        logger.error(
            "Celery task PERMANENT_FAILURE (url) | task_id=%s | url=%s | exc=%s",
            self.request.id, url[:60], exc,
        )
        return {
            "file_name": url,
            "success": False,
            "chunks_stored": 0,
            "error": str(exc),
            "elapsed_seconds": round(time.time() - start, 2),
        }

    except Exception as exc:
        elapsed = round(time.time() - start, 2)
        logger.exception(
            "Celery task ERROR (url) | task_id=%s | url=%s | elapsed=%.2fs | exc=%s",
            self.request.id, url[:60], elapsed, exc,
        )
        if _is_transient_error(exc):
            raise self.retry(exc=exc)
        return {
            "file_name": url,
            "success": False,
            "chunks_stored": 0,
            "error": str(exc),
            "elapsed_seconds": elapsed,
        }


def _is_transient_error(exc: Exception) -> bool:
    """
    Classify whether an exception is transient (worth retrying).

    Transient: network errors, timeouts, temporary LLM API failures.
    Permanent: corrupt file, unsupported format, invalid URL, auth errors.
    """
    transient_types = (
        ConnectionError,
        TimeoutError,
        OSError,
    )
    if isinstance(exc, transient_types):
        return True

    msg = str(exc).lower()
    transient_keywords = (
        "timeout", "connection", "rate limit", "429", "503", "502",
        "service unavailable", "network", "temporary",
    )
    return any(kw in msg for kw in transient_keywords)
