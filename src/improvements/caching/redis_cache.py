"""
redis_cache.py — Redis-backed semantic cache.

Drop-in replacement for the in-memory SemanticCache when USE_REDIS_CACHE=true.
Stores (query_hash → answer) in Redis with configurable TTL.

Two-tier lookup (same as in-memory cache):
  Tier 1: Exact hash match — O(1), instant
  Tier 2: Semantic similarity — cosine(query_embedding, stored_embeddings)
           Embeddings stored as JSON arrays in Redis hashes

Redis key schema:
  docqa:cache:exact:<query_hash>       → JSON answer blob
  docqa:cache:vectors                  → Redis hash {hash → JSON embedding}
  docqa:cache:meta:<hash>              → JSON metadata (query, timestamp)

INTERVIEW TALKING POINT:
"In-memory cache is lost on every restart and is not shared across
replicas. Redis cache survives restarts and is shared — replica A populates
it, replica B hits it. The semantic similarity tier stores embeddings in Redis
as JSON; we load all embeddings on each cache check (fine at <500 entries),
or use a vector-capable Redis module like Redis Vector Search at scale."
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_EXACT_PREFIX = "docqa:cache:exact:"
_VECTORS_KEY = "docqa:cache:vectors"
_META_PREFIX = "docqa:cache:meta:"


@dataclass
class RedisCacheEntry:
    """Drop-in compatible with SemanticCache.CacheEntry."""
    answer: str
    sources: list[str]
    age_minutes: float


class RedisSemanticCache:
    """
    Redis-backed semantic cache with TTL.
    API matches the in-memory SemanticCache used by enhanced_graph.py.
    """

    def __init__(
        self,
        redis_url: str,
        similarity_threshold: float,
        ttl_seconds: int,
        max_entries: int,
    ) -> None:
        self._redis_url = redis_url
        self._threshold = similarity_threshold
        self._ttl = ttl_seconds
        self._max_entries = max_entries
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
            self._client.ping()
            logger.info("Redis semantic cache connected: %s", self._redis_url)
        except Exception as e:
            logger.error("Redis cache connection failed: %s", e)
            self._client = None
        return self._client

    def get_exact(self, query_hash: str) -> Optional[dict]:
        """Return cached answer for exact hash match, or None."""
        client = self._get_client()
        if client is None:
            return None
        try:
            raw = client.get(f"{_EXACT_PREFIX}{query_hash}")
            if raw:
                data = json.loads(raw)
                # Check TTL manually (Redis TTL handles expiry, but we also
                # want to return age to the caller)
                age = time.time() - data.get("timestamp", 0)
                data["cache_age_minutes"] = round(age / 60, 1)
                return data
        except Exception as e:
            logger.warning("Redis exact cache get failed: %s", e)
        return None

    def get_semantic(self, query_embedding: list[float]) -> Optional[dict]:
        """Return the closest cached answer above the similarity threshold, or None."""
        client = self._get_client()
        if client is None:
            return None
        try:
            raw_vectors = client.hgetall(_VECTORS_KEY)
            if not raw_vectors:
                return None

            q_vec = np.array(query_embedding, dtype=np.float32)
            q_norm = np.linalg.norm(q_vec)
            if q_norm == 0:
                return None

            best_score = -1.0
            best_hash = None
            for h, vec_json in raw_vectors.items():
                stored = np.array(json.loads(vec_json), dtype=np.float32)
                norm = np.linalg.norm(stored)
                if norm == 0:
                    continue
                score = float(np.dot(q_vec, stored) / (q_norm * norm))
                if score > best_score:
                    best_score = score
                    best_hash = h

            if best_score >= self._threshold and best_hash:
                result = self.get_exact(best_hash)
                if result:
                    result["semantic_score"] = round(best_score, 4)
                    return result
        except Exception as e:
            logger.warning("Redis semantic cache get failed: %s", e)
        return None

    def get(self, query: str) -> Optional[RedisCacheEntry]:
        """
        Drop-in replacement for SemanticCache.get(query).
        Tier 1: exact hash match; Tier 2: embedding similarity.
        Returns RedisCacheEntry (compatible with CacheEntry interface) or None.
        """
        query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()

        data = self.get_exact(query_hash)
        if data:
            return RedisCacheEntry(
                answer=data.get("answer", ""),
                sources=data.get("sources", []),
                age_minutes=data.get("cache_age_minutes", 0.0),
            )

        try:
            from src.retrieval.embeddings import get_embedding_model
            embedding = get_embedding_model().encode_single(query)
            data = self.get_semantic(embedding)
            if data:
                return RedisCacheEntry(
                    answer=data.get("answer", ""),
                    sources=data.get("sources", []),
                    age_minutes=data.get("cache_age_minutes", 0.0),
                )
        except Exception as e:
            logger.warning("Redis semantic lookup failed: %s", e)

        return None

    def set(self, query: str, answer: str, sources: list[str]) -> None:
        """
        Drop-in replacement for SemanticCache.set(query, answer, sources).
        Hashes and embeds the query internally before storing.
        """
        query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()
        try:
            from src.retrieval.embeddings import get_embedding_model
            embedding = get_embedding_model().encode_single(query)
        except Exception as e:
            logger.warning("Redis cache: embedding failed, storing without semantic tier: %s", e)
            embedding = []
        self._store_raw(query_hash, embedding, {"answer": answer, "sources": sources})

    def _store_raw(self, query_hash: str, query_embedding: list[float], answer_data: dict) -> None:
        """Store a query result in both exact and semantic cache tiers."""
        client = self._get_client()
        if client is None:
            return
        try:
            data = {**answer_data, "timestamp": time.time()}
            pipe = client.pipeline()
            pipe.setex(
                f"{_EXACT_PREFIX}{query_hash}",
                self._ttl,
                json.dumps(data),
            )
            pipe.hset(_VECTORS_KEY, query_hash, json.dumps(query_embedding))
            pipe.expire(_VECTORS_KEY, self._ttl)
            pipe.execute()

            # Enforce max_entries: trim oldest if over limit
            count = client.hlen(_VECTORS_KEY)
            if count > self._max_entries:
                # Remove random 10% of oldest (simple eviction)
                to_remove = list(client.hkeys(_VECTORS_KEY))[: count - self._max_entries]
                if to_remove:
                    client.hdel(_VECTORS_KEY, *to_remove)
                    for h in to_remove:
                        client.delete(f"{_EXACT_PREFIX}{h}")

            logger.debug("Redis cache SET | hash=%s", query_hash[:12])
        except Exception as e:
            logger.warning("Redis cache set failed: %s", e)

    def invalidate_all(self) -> None:
        """Clear all cache entries (called after document ingest)."""
        client = self._get_client()
        if client is None:
            return
        try:
            keys = client.keys("docqa:cache:*")
            if keys:
                client.delete(*keys)
            logger.info("Redis cache invalidated (%d keys removed)", len(keys))
        except Exception as e:
            logger.warning("Redis cache invalidate_all failed: %s", e)

    def get_stats(self) -> dict:
        client = self._get_client()
        if client is None:
            return {"backend": "redis", "connected": False}
        try:
            total = client.hlen(_VECTORS_KEY)
            return {
                "backend": "redis",
                "connected": True,
                "total_entries": total,
                "redis_url": self._redis_url,
            }
        except Exception:
            return {"backend": "redis", "connected": False}
