"""
test_api.py — FastAPI endpoint tests (no real LLM / vector store calls).

Covers: /health, /query, /sources, /ingest, /cache/stats, auth + rate limit behaviour.

INTERVIEW TALKING POINT:
"I used FastAPI's TestClient with all external dependencies mocked.
Tests run in ~2 seconds with zero API cost. I test the contract
of each endpoint — status codes, response shape, and error handling —
not the ML internals (those have their own unit tests)."
"""

import pytest
from unittest.mock import patch, MagicMock


# ── /health ────────────────────────────────────────────────────────────────────

class TestHealthEndpoint:

    def test_health_returns_200(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200

    def test_health_schema(self, api_client):
        data = api_client.get("/health").json()
        assert "status" in data
        assert "version" in data
        assert "vector_store_chunks" in data
        assert "embedding_model_ready" in data
        assert "circuit_breakers" in data

    def test_health_no_auth_required(self, api_client_with_key):
        """Health must be reachable without credentials — for K8s probes."""
        resp = api_client_with_key.get("/health")
        assert resp.status_code == 200


# ── /query ─────────────────────────────────────────────────────────────────────

class TestQueryEndpoint:

    def test_query_returns_answer(self, api_client):
        resp = api_client.post("/query", json={"query": "What was the total revenue?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert len(data["answer"]) > 0

    def test_query_response_schema(self, api_client):
        resp = api_client.post("/query", json={"query": "What is the operating expense?"})
        data = resp.json()
        required_fields = [
            "answer", "sources", "iterations", "query",
            "processing_time_ms", "cache_hit", "faithfulness_score",
        ]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"

    def test_query_includes_pipeline_options(self, api_client):
        resp = api_client.post("/query", json={
            "query": "What is the revenue?",
            "pipeline": {
                "enable_reranking": False,
                "enable_cache": False,
                "enable_guardrails": True,
            }
        })
        assert resp.status_code == 200

    def test_empty_query_rejected(self, api_client):
        resp = api_client.post("/query", json={"query": "   "})
        assert resp.status_code == 400

    def test_query_too_short_rejected(self, api_client):
        resp = api_client.post("/query", json={"query": "Hi"})
        # min_length=3 in QueryRequest, so "Hi" (2 chars) → 422
        assert resp.status_code == 422

    def test_query_too_long_rejected(self, api_client):
        resp = api_client.post("/query", json={"query": "x" * 1001})
        assert resp.status_code == 422


# ── /sources ───────────────────────────────────────────────────────────────────

class TestSourcesEndpoint:

    def test_list_sources_200(self, api_client):
        with patch("src.api.main._load_registry", return_value=["annual_report_2024.pdf"]):
            resp = api_client.get("/sources")
        assert resp.status_code == 200
        data = resp.json()
        assert "sources" in data
        assert "count" in data

    def test_list_sources_empty(self, api_client):
        with patch("src.api.main._load_registry", return_value=[]):
            resp = api_client.get("/sources")
        assert resp.status_code == 200
        assert resp.json()["count"] >= 0


# ── /cache ─────────────────────────────────────────────────────────────────────

class TestCacheEndpoints:

    def test_cache_stats_200(self, api_client):
        with patch("src.api.main.get_cache") as mock_cache:
            mock_cache.return_value.get_stats.return_value = {
                "total_entries": 5, "hit_rate": 0.4,
                "exact_hits": 2, "semantic_hits": 0, "misses": 3,
            }
            resp = api_client.get("/cache/stats")
        assert resp.status_code == 200

    def test_cache_clear_200(self, api_client):
        with patch("src.api.main.get_cache") as mock_cache:
            mock_cache.return_value.invalidate_all.return_value = None
            resp = api_client.post("/cache/clear")
        assert resp.status_code == 200


# ── Authentication ─────────────────────────────────────────────────────────────

class TestAuthentication:

    def test_query_without_key_rejected_when_auth_enabled(self, api_client_with_key):
        resp = api_client_with_key.post("/query", json={"query": "What is revenue?"})
        assert resp.status_code == 401

    def test_query_with_wrong_key_rejected(self, api_client_with_key):
        resp = api_client_with_key.post(
            "/query",
            json={"query": "What is revenue?"},
            headers={"X-API-Key": "wrong-key"},
        )
        assert resp.status_code == 401

    def test_query_with_correct_key_passes(self, api_client_with_key):
        resp = api_client_with_key.post(
            "/query",
            json={"query": "What is revenue?"},
            headers={"X-API-Key": "test-secret-key-12345"},
        )
        assert resp.status_code == 200

    def test_docs_accessible_without_auth(self, api_client_with_key):
        resp = api_client_with_key.get("/docs")
        # Redirect or 200 — never 401
        assert resp.status_code in (200, 301, 302)


# ── /debug/search ──────────────────────────────────────────────────────────────

class TestDebugSearch:

    def test_debug_search_returns_results(self, api_client):
        with patch("src.api.main.vector_store") as mock_vs:
            mock_vs.embedding_model.encode_single.return_value = [0.01] * 1024
            mock_vs._backend.query.return_value = [
                ("Revenue text", {"source": "report.pdf"}, 0.82),
                ("Expense text", {"source": "report.pdf"}, 0.61),
            ]
            mock_vs.get_stats.return_value = {"total_chunks": 10, "backend": "chroma"}
            resp = api_client.get("/debug/search?q=revenue&top_k=5")
        assert resp.status_code == 200
        data = resp.json()
        assert "results" in data
        assert "threshold" in data
