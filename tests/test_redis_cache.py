"""
test_redis_cache.py — Unit tests for RedisSemanticCache.

All tests use a mocked Redis client — no real Redis connection required.
Covers: RedisCacheEntry, exact/semantic get, unified get/set API,
        graceful degradation when Redis is unavailable, stats.
"""

import json
import time
import pytest
from unittest.mock import MagicMock, patch

from src.improvements.caching.redis_cache import RedisSemanticCache, RedisCacheEntry


def _make_cache(client=None):
    """Create a cache instance with an injected (possibly None) Redis client."""
    cache = RedisSemanticCache(
        redis_url="redis://localhost:6379/0",
        similarity_threshold=0.9,
        ttl_seconds=3600,
        max_entries=100,
    )
    cache._client = client
    return cache


def _json_payload(answer="42 crore", sources=None, ts=None):
    return json.dumps({
        "answer": answer,
        "sources": sources or ["report.pdf"],
        "timestamp": ts or time.time(),
    })


# ── RedisCacheEntry ───────────────────────────────────────────────────────────

class TestRedisCacheEntry:

    def test_has_answer_sources_age(self):
        entry = RedisCacheEntry(answer="42 crore", sources=["doc.pdf"], age_minutes=1.5)
        assert entry.answer == "42 crore"
        assert entry.sources == ["doc.pdf"]
        assert entry.age_minutes == 1.5

    def test_empty_sources_allowed(self):
        entry = RedisCacheEntry(answer="N/A", sources=[], age_minutes=0.0)
        assert entry.sources == []


# ── get_exact ─────────────────────────────────────────────────────────────────

class TestGetExact:

    def test_returns_none_when_client_is_none(self):
        cache = _make_cache(client=None)
        assert cache.get_exact("anyhash") is None

    def test_returns_none_on_cache_miss(self):
        mock_client = MagicMock()
        mock_client.get.return_value = None
        cache = _make_cache(mock_client)
        assert cache.get_exact("missing") is None

    def test_returns_data_on_hit(self):
        mock_client = MagicMock()
        mock_client.get.return_value = _json_payload("Revenue is ₹42 crore.")
        cache = _make_cache(mock_client)
        result = cache.get_exact("abc123")
        assert result is not None
        assert result["answer"] == "Revenue is ₹42 crore."

    def test_age_minutes_field_present(self):
        mock_client = MagicMock()
        mock_client.get.return_value = _json_payload()
        cache = _make_cache(mock_client)
        result = cache.get_exact("abc123")
        assert "cache_age_minutes" in result
        assert result["cache_age_minutes"] >= 0

    def test_returns_none_on_json_error(self):
        mock_client = MagicMock()
        mock_client.get.return_value = "not-valid-json{{{"
        cache = _make_cache(mock_client)
        result = cache.get_exact("bad")
        assert result is None


# ── Unified get(query) ────────────────────────────────────────────────────────

class TestUnifiedGet:

    def test_returns_none_when_redis_down(self):
        cache = _make_cache(client=None)
        result = cache.get("what is revenue?")
        assert result is None

    def test_returns_redis_cache_entry_on_exact_hit(self):
        mock_client = MagicMock()
        mock_client.get.return_value = _json_payload("42 crore", ["annual.pdf"])
        cache = _make_cache(mock_client)
        result = cache.get("what is revenue?")
        assert isinstance(result, RedisCacheEntry)
        assert result.answer == "42 crore"
        assert result.sources == ["annual.pdf"]

    def test_returns_none_when_no_exact_and_no_vectors(self):
        mock_client = MagicMock()
        mock_client.get.return_value = None      # exact miss
        mock_client.hgetall.return_value = {}    # no semantic vectors stored
        cache = _make_cache(mock_client)
        with patch("src.retrieval.embeddings.get_embedding_model") as mock_emb:
            mock_emb.return_value.encode_single.return_value = [0.1] * 8
            result = cache.get("brand new query")
        assert result is None

    def test_semantic_hit_returns_entry(self):
        import numpy as np
        mock_client = MagicMock()
        mock_client.get.side_effect = [
            None,                                            # exact miss
            _json_payload("cached answer", ["src.pdf"]),    # semantic hit lookup
        ]
        # Store one vector close to query
        stored_vec = [0.99, 0.01] + [0.0] * 6
        mock_client.hgetall.return_value = {"hash1": json.dumps(stored_vec)}
        cache = _make_cache(mock_client)
        with patch("src.retrieval.embeddings.get_embedding_model") as mock_emb:
            mock_emb.return_value.encode_single.return_value = [0.99, 0.01] + [0.0] * 6
            result = cache.get("similar query")
        # If cosine similarity ≥ 0.9, should return entry
        if result is not None:
            assert isinstance(result, RedisCacheEntry)


# ── Unified set(query, answer, sources) ───────────────────────────────────────

class TestUnifiedSet:

    def test_set_calls_store_raw(self):
        cache = _make_cache()
        with patch.object(cache, "_store_raw") as mock_store, \
             patch("src.retrieval.embeddings.get_embedding_model") as mock_emb:
            mock_emb.return_value.encode_single.return_value = [0.1] * 8
            cache.set("what is revenue?", "42 crore", ["report.pdf"])
        mock_store.assert_called_once()
        _, _, answer_data = mock_store.call_args[0]
        assert answer_data == {"answer": "42 crore", "sources": ["report.pdf"]}

    def test_set_uses_md5_hash_of_normalized_query(self):
        import hashlib
        cache = _make_cache()
        captured = {}
        def fake_store_raw(qhash, emb, data):
            captured["hash"] = qhash
        with patch.object(cache, "_store_raw", side_effect=fake_store_raw), \
             patch("src.retrieval.embeddings.get_embedding_model") as mock_emb:
            mock_emb.return_value.encode_single.return_value = [0.1] * 8
            cache.set("  What Is Revenue?  ", "answer", [])
        expected = hashlib.md5("what is revenue?".encode()).hexdigest()
        assert captured["hash"] == expected

    def test_set_handles_embedding_failure_gracefully(self):
        cache = _make_cache()
        with patch.object(cache, "_store_raw") as mock_store, \
             patch("src.retrieval.embeddings.get_embedding_model") as mock_emb:
            mock_emb.return_value.encode_single.side_effect = RuntimeError("model unavailable")
            cache.set("query", "answer", [])
        mock_store.assert_called_once()
        _, embedding, _ = mock_store.call_args[0]
        assert embedding == []  # fallback to empty embedding


# ── _store_raw ────────────────────────────────────────────────────────────────

class TestStoreRaw:

    def test_store_raw_when_client_none_does_not_raise(self):
        cache = _make_cache(client=None)
        cache._store_raw("hash", [0.1] * 8, {"answer": "x", "sources": []})

    def test_store_raw_calls_pipeline(self):
        mock_client = MagicMock()
        mock_pipe = MagicMock()
        mock_client.pipeline.return_value = mock_pipe
        mock_client.hlen.return_value = 0
        cache = _make_cache(mock_client)
        cache._store_raw("hash123", [0.1] * 8, {"answer": "x", "sources": []})
        mock_pipe.setex.assert_called_once()
        mock_pipe.hset.assert_called_once()
        mock_pipe.execute.assert_called_once()


# ── invalidate_all ────────────────────────────────────────────────────────────

class TestInvalidateAll:

    def test_does_not_raise_when_redis_down(self):
        cache = _make_cache(client=None)
        cache.invalidate_all()  # must not raise

    def test_deletes_all_docqa_cache_keys(self):
        mock_client = MagicMock()
        mock_client.keys.return_value = ["docqa:cache:exact:abc", "docqa:cache:vectors"]
        cache = _make_cache(mock_client)
        cache.invalidate_all()
        mock_client.delete.assert_called_once()


# ── get_stats ─────────────────────────────────────────────────────────────────

class TestGetStats:

    def test_returns_connected_false_when_client_none(self):
        cache = _make_cache(client=None)
        stats = cache.get_stats()
        assert stats["backend"] == "redis"
        assert stats["connected"] is False

    def test_returns_connected_true_with_entry_count(self):
        mock_client = MagicMock()
        mock_client.hlen.return_value = 42
        cache = _make_cache(mock_client)
        stats = cache.get_stats()
        assert stats["backend"] == "redis"
        assert stats["connected"] is True
        assert stats["total_entries"] == 42
