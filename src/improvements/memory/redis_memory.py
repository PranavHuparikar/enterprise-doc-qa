"""
redis_memory.py — Redis-backed conversation memory.

Drop-in replacement for the in-memory ConversationMemory when
USE_REDIS_MEMORY=true. Stores Q&A history in Redis lists so that:

  - History survives API pod restarts
  - Multiple API replicas share the same session state
  - TTL-based expiry automatically cleans up stale sessions

Redis key schema:
    docqa:session:<session_id>   → Redis list of JSON-encoded (q, a) pairs
    Each list is LPUSH'd (newest first) and LTRIM'd to window_size.

INTERVIEW TALKING POINT:
"In-memory conversation state is fine for one replica in dev.
In production with multiple replicas behind a load balancer, request N
from the same user might hit replica A while request N+1 hits replica B.
Replica B has no memory of the prior turn. Redis is the standard solution —
it's shared state that all replicas can read and write."
"""

from __future__ import annotations

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)

_SESSION_PREFIX = "docqa:session:"
_DEFAULT_TTL_SECONDS = 3600 * 4  # 4 hours of inactivity → session expires


class RedisConversationMemory:
    """
    Redis-backed conversation store with TTL-based session expiry.

    API is identical to ConversationMemory so callers can swap
    without knowing which backend is in use.
    """

    def __init__(self, window_size: int, redis_url: str) -> None:
        self._window = window_size
        self._redis_url = redis_url
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            import redis
            self._client = redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=3,
                socket_timeout=3,
            )
            self._client.ping()  # fail-fast if Redis unreachable
            logger.info("Redis conversation memory connected: %s", self._redis_url)
        except Exception as e:
            logger.error(
                "Redis connection failed: %s. Conversation history will not be persisted.", e
            )
            self._client = None
        return self._client

    def _key(self, session_id: str) -> str:
        return f"{_SESSION_PREFIX}{session_id}"

    def get_history(self, session_id: str) -> list[tuple[str, str]]:
        """Return the rolling window for this session (oldest first)."""
        client = self._get_client()
        if client is None:
            return []
        try:
            raw_items = client.lrange(self._key(session_id), 0, self._window - 1)
            # Items are stored newest-first (LPUSH); reverse to get oldest-first
            pairs = []
            for item in reversed(raw_items):
                pair = json.loads(item)
                pairs.append((pair["q"], pair["a"]))
            return pairs
        except Exception as e:
            logger.warning("Redis get_history failed for session %s: %s", session_id, e)
            return []

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        """Append a completed Q&A pair, trim to window, reset TTL."""
        client = self._get_client()
        if client is None:
            return
        try:
            key = self._key(session_id)
            encoded = json.dumps({"q": question, "a": answer})
            pipe = client.pipeline()
            pipe.lpush(key, encoded)
            pipe.ltrim(key, 0, self._window - 1)
            pipe.expire(key, _DEFAULT_TTL_SECONDS)
            pipe.execute()
            logger.debug("Redis memory updated | session=%s", session_id)
        except Exception as e:
            logger.warning("Redis add_turn failed for session %s: %s", session_id, e)

    def clear_session(self, session_id: str) -> None:
        """Delete all history for this session."""
        client = self._get_client()
        if client is None:
            return
        try:
            client.delete(self._key(session_id))
        except Exception as e:
            logger.warning("Redis clear_session failed for session %s: %s", session_id, e)

    def format_for_prompt(self, session_id: str) -> str:
        """Same format as ConversationMemory.format_for_prompt()."""
        history = self.get_history(session_id)
        if not history:
            return ""
        lines = ["Previous conversation:"]
        for question, answer in history:
            lines.append(f"Q: {question}")
            lines.append(f"A: {answer}")
            lines.append("")
        return "\n".join(lines).rstrip()
