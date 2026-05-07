"""
logger.py — Centralised logging configuration.

Outputs structured JSON when DEBUG=false (production) so logs can be
ingested by Datadog, CloudWatch, Loki, or any JSON-aware aggregator.
Outputs human-readable format when DEBUG=true for local development.

All modules call get_logger(__name__) — never logging.getLogger directly.

INTERVIEW TALKING POINT:
"Structured logging was a deliberate production decision. In dev I want
readable timestamps; in prod I want every log line as a JSON object so
I can run queries like: logs where level='ERROR' and service='enhanced_graph'.
python-json-logger adds the JSON formatter with zero changes to call sites."
"""

import logging
import sys
from functools import lru_cache


def _configure_root_logger(log_level: str, debug: bool) -> None:
    """Set up the root logger once. JSON in production, plain text in debug."""
    level = getattr(logging, log_level.upper(), logging.INFO)

    root = logging.getLogger()
    if root.handlers:
        return  # Already configured — don't add duplicate handlers

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)

    if not debug:
        # ── Production: structured JSON ──────────────────────────────────────
        try:
            from pythonjsonlogger.jsonlogger import JsonFormatter
            formatter = JsonFormatter(
                fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
                rename_fields={"levelname": "level", "asctime": "timestamp", "name": "logger"},
            )
        except ImportError:
            # python-json-logger not installed yet — fall back to plain text
            formatter = logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
    else:
        # ── Development: human-readable ──────────────────────────────────────
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.setLevel(level)


@lru_cache(maxsize=1)
def _get_log_config() -> tuple[str, bool]:
    from src.core.config import get_settings
    s = get_settings()
    return s.log_level, s.debug


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger, configuring the root logger on first call."""
    log_level, debug = _get_log_config()
    _configure_root_logger(log_level, debug)
    return logging.getLogger(name)
