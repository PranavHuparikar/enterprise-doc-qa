"""
conversation_memory.py — Session-scoped rolling Q&A history.

Stores the last N (question, answer) pairs per session_id in an
in-memory dict. Each turn, the agent injects this history into
the system prompt so the LLM can resolve follow-up questions like
"what about the next section?" or "compare that to the previous answer."

Design decisions:
- In-memory only: no DB persistence. Sessions are ephemeral; restart
  clears them. For persistence, swap _store for Redis with TTL.
- Thread-safe: _store is a plain dict; GIL makes reads/writes atomic
  for CPython. For multi-process deployments, use Redis instead.
- get_memory() returns a singleton so all FastAPI workers in one
  process share the same store (avoids cold sessions on every request).
"""

from __future__ import annotations

import logging
from collections import deque
from functools import lru_cache
from threading import Lock

from src.core.config import get_settings

logger = logging.getLogger(__name__)


class ConversationMemory:
    """Rolling window conversation store, keyed by session_id."""

    def __init__(self, window_size: int) -> None:
        self._window = window_size
        # session_id → deque[(question, answer)]
        self._store: dict[str, deque[tuple[str, str]]] = {}
        self._lock = Lock()

    # ── Public API ────────────────────────────────────────────────

    def get_history(self, session_id: str) -> list[tuple[str, str]]:
        """Return the rolling window for this session (oldest first)."""
        with self._lock:
            return list(self._store.get(session_id, []))

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        """Append a completed Q&A pair to this session's history."""
        with self._lock:
            if session_id not in self._store:
                self._store[session_id] = deque(maxlen=self._window)
            self._store[session_id].append((question, answer))
        logger.debug(
            "Memory updated | session=%s | turns=%d",
            session_id,
            len(self._store[session_id]),
        )

    def clear_session(self, session_id: str) -> None:
        """Discard all history for a session (e.g., on user logout)."""
        with self._lock:
            self._store.pop(session_id, None)

    def format_for_prompt(self, session_id: str) -> str:
        """
        Return a formatted string to embed in the system prompt.

        Example output:
            Previous conversation:
            Q: What is the revenue for FY2023?
            A: The revenue for FY2023 was ₹4,200 crore (Source 1: annual_report.pdf).

            Q: How does that compare to FY2022?
            A: FY2022 revenue was ₹3,800 crore, so FY2023 grew by 10.5%.
        """
        history = self.get_history(session_id)
        if not history:
            return ""
        lines = ["Previous conversation:"]
        for question, answer in history:
            lines.append(f"Q: {question}")
            lines.append(f"A: {answer}")
            lines.append("")
        return "\n".join(lines).rstrip()


@lru_cache(maxsize=1)
def get_memory():
    """
    Return the appropriate memory backend based on config.

    USE_REDIS_MEMORY=true → RedisConversationMemory (multi-replica safe)
    USE_REDIS_MEMORY=false → ConversationMemory (in-memory, single-replica)

    Both expose the same API: get_history(), add_turn(), format_for_prompt().
    """
    settings = get_settings()
    if settings.use_redis_memory:
        from src.improvements.memory.redis_memory import RedisConversationMemory
        logger.info("Conversation memory backend: Redis (%s)", settings.redis_url)
        return RedisConversationMemory(
            window_size=settings.conversation_window_size,
            redis_url=settings.redis_url,
        )
    logger.info("Conversation memory backend: in-memory")
    return ConversationMemory(window_size=settings.conversation_window_size)
