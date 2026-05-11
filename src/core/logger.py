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
from pathlib import Path

_LOG_FILE = Path(__file__).parent.parent.parent / "logs" / "app.log"


def _configure_root_logger(log_level: str, debug: bool) -> None:
    """Set up the root logger once. JSON in production, plain text in debug."""
    level = getattr(logging, log_level.upper(), logging.INFO)

    root = logging.getLogger()
    if root.handlers:
        return  # Already configured — don't add duplicate handlers

    plain_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── Stdout handler ───────────────────────────────────────────────────────
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)

    if not debug:
        try:
            from pythonjsonlogger.jsonlogger import JsonFormatter
            stream_handler.setFormatter(JsonFormatter(
                fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
                rename_fields={"levelname": "level", "asctime": "timestamp", "name": "logger"},
            ))
        except ImportError:
            stream_handler.setFormatter(plain_formatter)
    else:
        stream_handler.setFormatter(plain_formatter)

    root.addHandler(stream_handler)

    # ── File handler — always plain text so the log agent can grep it ────────
    try:
        _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(plain_formatter)
        root.addHandler(file_handler)
    except OSError:
        pass  # Read-only filesystem or permission error — skip file logging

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
