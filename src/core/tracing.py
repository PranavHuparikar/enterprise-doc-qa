"""
tracing.py — LLM run tracing via LangSmith (cloud) or Langfuse (self-hosted).

Tracing records every LLM call, tool call, and node execution in the agent
graph: inputs, outputs, latency, token counts, errors. This is the primary
debugging tool for "why did the agent return a wrong/slow answer?"

Two backends, selected by environment variables:

  LangSmith (cloud, free tier):
    LANGCHAIN_TRACING_V2=true
    LANGCHAIN_API_KEY=<your_key>
    LANGCHAIN_PROJECT=enterprise-doc-qa
    → Traces appear at smith.langchain.com

  Langfuse (self-hosted, free):
    LANGFUSE_HOST=http://localhost:3000
    LANGFUSE_PUBLIC_KEY=<key>
    LANGFUSE_SECRET_KEY=<key>
    → Traces appear at your Langfuse instance

Both can be active simultaneously (e.g., LangSmith for prod team visibility,
Langfuse for local dev). If neither is configured, tracing is a no-op.

INTERVIEW TALKING POINT:
"LangSmith and Langfuse trace at the callback level — they hook into
LangChain's callback system. Every LLM call, retrieval, and tool execution
is automatically recorded without changing the application code. In production,
this is how we debug a slow or wrong answer: open the trace, see which node
took 8 seconds, which tool returned irrelevant chunks, which LLM call produced
the hallucinated sentence."
"""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def get_callbacks(session_id: Optional[str] = None) -> list:
    """
    Return a list of LangChain callbacks for the current trace configuration.

    Pass the returned list as `callbacks=` to any LangChain LLM, chain, or agent.

    Args:
        session_id: Optional session identifier. Used as the trace name /
                    conversation thread ID in the tracing backend.

    Returns:
        List of callback handlers (empty if no tracing configured).
    """
    callbacks = []

    # ── LangSmith ─────────────────────────────────────────────────────────────
    if os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true":
        try:
            from langsmith import Client
            from langchain_core.tracers import LangChainTracer
            client = Client()
            project = os.getenv("LANGCHAIN_PROJECT", "enterprise-doc-qa")
            tracer = LangChainTracer(
                project_name=project,
                client=client,
            )
            callbacks.append(tracer)
            logger.debug("LangSmith tracing enabled (project=%s)", project)
        except ImportError:
            logger.warning("langsmith not installed — skipping LangSmith tracing")
        except Exception as e:
            logger.warning("LangSmith tracing init failed: %s", e)

    # ── Langfuse ──────────────────────────────────────────────────────────────
    langfuse_host = os.getenv("LANGFUSE_HOST", "")
    langfuse_pub = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_sec = os.getenv("LANGFUSE_SECRET_KEY", "")

    if langfuse_host and langfuse_pub and langfuse_sec:
        try:
            from langfuse.callback import CallbackHandler as LangfuseCallback
            handler = LangfuseCallback(
                host=langfuse_host,
                public_key=langfuse_pub,
                secret_key=langfuse_sec,
                session_id=session_id or "",
                trace_name="docqa-agent",
            )
            callbacks.append(handler)
            logger.debug("Langfuse tracing enabled (host=%s)", langfuse_host)
        except ImportError:
            logger.warning("langfuse not installed — skipping Langfuse tracing")
        except Exception as e:
            logger.warning("Langfuse tracing init failed: %s", e)

    if not callbacks:
        logger.debug("No tracing backend configured (LangSmith or Langfuse)")

    return callbacks


def is_tracing_enabled() -> bool:
    """Return True if at least one tracing backend is configured."""
    langsmith = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    langfuse = bool(
        os.getenv("LANGFUSE_HOST")
        and os.getenv("LANGFUSE_PUBLIC_KEY")
        and os.getenv("LANGFUSE_SECRET_KEY")
    )
    return langsmith or langfuse
