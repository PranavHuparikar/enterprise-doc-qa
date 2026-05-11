"""
celery_app.py — Celery application factory.

Creates the shared Celery app used by both the FastAPI server (to dispatch
tasks) and the worker process (to execute them).

Usage:
  # Start worker:
  celery -A src.workers.celery_app worker --loglevel=info --concurrency=2

  # Start Flower monitor:
  celery -A src.workers.celery_app flower --port=5555

Broker & backend selection:
  CELERY_BROKER_URL / CELERY_RESULT_BACKEND if set, otherwise falls back
  to REDIS_URL (same Redis instance as memory + cache).

  If neither is configured, the in-process "eager" mode is used so the
  system boots without Redis — tasks run synchronously inside the API process.

INTERVIEW TALKING POINT:
"FastAPI's BackgroundTasks run in the same process as the API. If the pod
crashes or restarts, the task is lost — no retry, no visibility. Celery
moves the task to a durable message queue (Redis in our case). The task
survives pod restarts, can be retried automatically on failure, and is
visible in Flower for monitoring. For large PDF ingestion (minutes per doc)
this is essential in production."
"""

from __future__ import annotations

from celery import Celery

from src.core.config import get_settings


def _make_celery() -> Celery:
    settings = get_settings()

    # Only use explicit Celery broker/backend settings — never auto-promote
    # REDIS_URL (used for cache and memory) into a Celery broker. That would
    # activate Celery's 20-retry connection loop whenever Redis isn't running.
    broker = settings.celery_broker_url or ""
    backend = settings.celery_result_backend or settings.celery_broker_url or ""

    app = Celery(
        "docqa_workers",
        broker=broker or None,
        backend=backend or None,
        include=["src.workers.tasks"],
    )

    app.conf.update(
        # Serialization
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",

        # Reliability
        task_acks_late=True,          # ack after execution, not on receive
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1, # prevent over-fetching large tasks

        # Retries
        task_max_retries=3,
        task_default_retry_delay=30,  # seconds between retries

        # Result expiry
        result_expires=86400,         # 24 hours

        # Timezone
        timezone="UTC",
        enable_utc=True,
    )

    # When no broker is configured, run tasks synchronously (dev/test mode)
    if not broker:
        app.conf.update(
            task_always_eager=True,
            task_eager_propagates=True,
        )

    return app


celery_app = _make_celery()
