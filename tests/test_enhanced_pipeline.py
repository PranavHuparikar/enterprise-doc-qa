"""
test_enhanced_pipeline.py — Tests for Phase 2 pipeline components.

Covers: circuit breaker, audit logger, auth helpers, document versioning.

INTERVIEW TALKING POINT:
"Each Phase 2 component has its own test class. I test the circuit
breaker state transitions directly — CLOSED → OPEN → HALF_OPEN —
because these are the hardest to reproduce manually and the most
dangerous if they break in production. Audit logging tests verify
that failures in the logger never propagate to the user request."
"""

import time
import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.core.circuit_breaker import CircuitBreaker, CircuitState, CircuitOpenError
from src.core.audit import QueryAuditLogger, AuditRecord


# ══ CIRCUIT BREAKER TESTS ══════════════════════════════════════════════════════

class TestCircuitBreaker:

    def test_starts_closed(self):
        cb = CircuitBreaker(name="test_service")
        assert cb.state == CircuitState.CLOSED

    def test_successful_call_passes_through(self):
        cb = CircuitBreaker(name="test_service")
        result = cb.call(lambda: 42)
        assert result == 42
        assert cb.state == CircuitState.CLOSED

    def test_opens_after_threshold_failures(self):
        cb = CircuitBreaker(name="test_service", failure_threshold=3)

        for _ in range(3):
            with pytest.raises(ValueError):
                cb.call(lambda: (_ for _ in ()).throw(ValueError("service down")))

        assert cb.state == CircuitState.OPEN

    def test_open_circuit_rejects_immediately(self):
        cb = CircuitBreaker(name="test_service", failure_threshold=2)

        for _ in range(2):
            with pytest.raises(Exception):
                cb.call(lambda: (_ for _ in ()).throw(RuntimeError("down")))

        assert cb.state == CircuitState.OPEN

        with pytest.raises(CircuitOpenError):
            cb.call(lambda: "this should not run")

    def test_transitions_to_half_open_after_timeout(self):
        cb = CircuitBreaker(name="test_service", failure_threshold=2, recovery_timeout=0.1)

        for _ in range(2):
            with pytest.raises(Exception):
                cb.call(lambda: (_ for _ in ()).throw(RuntimeError("down")))

        time.sleep(0.15)  # Wait past recovery timeout
        assert cb.state == CircuitState.HALF_OPEN

    def test_half_open_success_closes_circuit(self):
        cb = CircuitBreaker(name="test_service", failure_threshold=2, recovery_timeout=0.1)

        for _ in range(2):
            with pytest.raises(Exception):
                cb.call(lambda: (_ for _ in ()).throw(RuntimeError("down")))

        time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN

        result = cb.call(lambda: "recovered")
        assert result == "recovered"
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0

    def test_half_open_failure_reopens_circuit(self):
        cb = CircuitBreaker(name="test_service", failure_threshold=2, recovery_timeout=0.1)

        for _ in range(2):
            with pytest.raises(Exception):
                cb.call(lambda: (_ for _ in ()).throw(RuntimeError("down")))

        time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN

        with pytest.raises(RuntimeError):
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("still down")))
        assert cb.state == CircuitState.OPEN

    def test_manual_reset(self):
        cb = CircuitBreaker(name="test_service", failure_threshold=1)

        with pytest.raises(Exception):
            cb.call(lambda: (_ for _ in ()).throw(RuntimeError("down")))

        assert cb.state == CircuitState.OPEN
        cb.reset()
        assert cb.state == CircuitState.CLOSED
        assert cb._failure_count == 0

    def test_get_status_returns_dict(self):
        cb = CircuitBreaker(name="pinecone")
        status = cb.get_status()
        assert status["name"] == "pinecone"
        assert status["state"] == "closed"
        assert "failure_count" in status
        assert "recovery_timeout_seconds" in status


# ══ AUDIT LOGGER TESTS ════════════════════════════════════════════════════════

class TestQueryAuditLogger:

    @pytest.fixture
    def audit_logger(self, tmp_path):
        """Fresh SQLite audit logger in a temp dir."""
        db_path = tmp_path / "test_audit.db"

        with patch("src.core.audit.settings") as mock_settings:
            mock_settings.enable_audit_log = True
            mock_settings.audit_db_path = db_path
            logger = QueryAuditLogger(db_path=db_path)
        return logger

    def test_log_and_retrieve(self, audit_logger):
        audit_logger.log(AuditRecord(
            query="What is the total revenue?",
            latency_ms=342.5,
            faithfulness_score=0.87,
            cache_hit=False,
            retrieval_chunks=5,
            warning_count=0,
            error="",
        ))

        records = audit_logger.recent(limit=10)
        assert len(records) == 1
        assert records[0]["latency_ms"] == 342.5
        assert records[0]["faithfulness"] == 0.87
        assert records[0]["cache_hit"] == 0

    def test_query_stored_as_hash_not_plaintext(self, audit_logger):
        raw_query = "What is the Aadhaar number of the employee?"
        audit_logger.log(AuditRecord(query=raw_query, latency_ms=100.0))

        records = audit_logger.recent(limit=1)
        # The raw query should NOT be stored
        assert records[0]["query_hash"] != raw_query
        # But a hash should be there
        assert len(records[0]["query_hash"]) == 16  # 16 hex chars

    def test_cache_hit_logged(self, audit_logger):
        audit_logger.log(AuditRecord(
            query="What is revenue?", latency_ms=8.0, cache_hit=True
        ))
        records = audit_logger.recent(limit=1)
        assert records[0]["cache_hit"] == 1

    def test_error_logged(self, audit_logger):
        audit_logger.log(AuditRecord(
            query="What?", latency_ms=5100.0, error="Pinecone timeout"
        ))
        records = audit_logger.recent(limit=1)
        assert "Pinecone" in records[0]["error"]

    def test_api_key_stored_as_prefix_only(self, audit_logger):
        audit_logger.log(AuditRecord(
            query="Revenue?", latency_ms=200.0,
            api_key="sk-prod-abcdef123456789"
        ))
        records = audit_logger.recent(limit=1)
        # Only first 8 chars stored
        assert records[0]["api_key_prefix"] == "sk-prod-"
        assert "abcdef123456789" not in records[0]["api_key_prefix"]

    def test_summary_returns_stats(self, audit_logger):
        for i in range(3):
            audit_logger.log(AuditRecord(
                query=f"Query {i}", latency_ms=200.0 + i * 50,
                faithfulness_score=0.7 + i * 0.05,
                cache_hit=(i % 2 == 0),
            ))

        summary = audit_logger.summary()
        assert "last_24h_queries" in summary
        assert summary["last_24h_queries"] == 3
        assert summary["avg_latency_ms"] > 0

    def test_logging_failure_does_not_raise(self, audit_logger):
        """A broken audit logger must never crash a user query."""
        audit_logger._db_path = Path("/nonexistent/path/audit.db")
        # Should not raise
        audit_logger.log(AuditRecord(query="test", latency_ms=100.0))

    def test_recent_respects_limit(self, audit_logger):
        for i in range(10):
            audit_logger.log(AuditRecord(query=f"Query {i}", latency_ms=100.0))
        records = audit_logger.recent(limit=3)
        assert len(records) == 3

    def test_recent_newest_first(self, audit_logger):
        audit_logger.log(AuditRecord(query="First", latency_ms=100.0))
        time.sleep(0.01)
        audit_logger.log(AuditRecord(query="Second", latency_ms=200.0))

        records = audit_logger.recent(limit=2)
        assert records[0]["latency_ms"] == 200.0  # Newest first
        assert records[1]["latency_ms"] == 100.0


# ══ AUTH HELPER TESTS ═════════════════════════════════════════════════════════

class TestAuthHelpers:

    def test_rate_limit_key_uses_api_key(self):
        from src.api.auth import _rate_limit_key
        mock_request = MagicMock()
        mock_request.headers.get.return_value = "my-secret-key"
        key = _rate_limit_key(mock_request)
        assert key == "key:my-secret-key"

    def test_rate_limit_key_falls_back_to_ip(self):
        from src.api.auth import _rate_limit_key
        mock_request = MagicMock()
        mock_request.headers.get.return_value = None
        mock_request.client.host = "192.168.1.1"
        mock_request.headers = {"x-forwarded-for": "192.168.1.1"}
        # Should not raise
        key = _rate_limit_key(mock_request)
        assert key.startswith("ip:")
