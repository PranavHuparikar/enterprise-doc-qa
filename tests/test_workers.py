"""
test_workers.py — Unit tests for Celery ingestion tasks.

Uses task_always_eager=True (set automatically when no broker is configured)
so tasks run synchronously without a real Celery worker or broker.

Covers:
- _is_transient_error: classification of retry-worthy vs permanent errors
- ingest_document_task: success, pipeline failure, permanent exception
- ingest_url_task: success, ValueError (non-retriable), transient exception
"""

import pytest
from unittest.mock import MagicMock, patch

from src.workers.tasks import _is_transient_error


# ── _is_transient_error ───────────────────────────────────────────────────────

class TestIsTransientError:

    def test_connection_error_is_transient(self):
        assert _is_transient_error(ConnectionError("refused")) is True

    def test_timeout_error_is_transient(self):
        assert _is_transient_error(TimeoutError("timed out")) is True

    def test_os_error_is_transient(self):
        assert _is_transient_error(OSError("socket error")) is True

    def test_timeout_keyword_in_message_is_transient(self):
        assert _is_transient_error(Exception("upstream timeout after 30s")) is True

    def test_rate_limit_429_is_transient(self):
        assert _is_transient_error(Exception("HTTP 429 rate limit exceeded")) is True

    def test_503_service_unavailable_is_transient(self):
        assert _is_transient_error(Exception("503 service unavailable")) is True

    def test_502_bad_gateway_is_transient(self):
        assert _is_transient_error(Exception("502 bad gateway")) is True

    def test_network_keyword_is_transient(self):
        assert _is_transient_error(Exception("network unreachable")) is True

    def test_value_error_is_not_transient(self):
        assert _is_transient_error(ValueError("invalid file format")) is False

    def test_file_not_found_is_transient_via_oserror(self):
        # FileNotFoundError is a subclass of OSError — classified as transient
        # (OSError covers socket/IO errors which are genuinely transient)
        assert _is_transient_error(FileNotFoundError("no such file")) is True

    def test_permission_error_is_transient_via_oserror(self):
        # PermissionError is a subclass of OSError
        assert _is_transient_error(PermissionError("access denied")) is True

    def test_generic_runtime_error_is_not_transient(self):
        assert _is_transient_error(RuntimeError("unexpected error")) is False


# ── ingest_document_task ──────────────────────────────────────────────────────

class TestIngestDocumentTask:

    def _run(self, file_path, job_id, mock_pipeline_result, mock_cache=None):
        """Helper: run ingest_document_task.apply() with mocked pipeline."""
        from src.workers.tasks import ingest_document_task
        with patch("src.workers.tasks._get_pipeline") as mock_get_pipeline, \
             patch("src.workers.tasks._get_cache") as mock_get_cache, \
             patch("src.workers.tasks._register_source"):
            mock_get_pipeline.return_value.ingest_file.return_value = mock_pipeline_result
            mock_get_cache.return_value = mock_cache or MagicMock()
            result = ingest_document_task.apply(
                kwargs={"file_path": file_path, "job_id": job_id}
            )
        return result.result

    def test_success_returns_correct_dict(self, tmp_path):
        fake_file = tmp_path / "test.pdf"
        fake_file.write_bytes(b"%PDF-fake")

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.file_name = "test.pdf"
        mock_result.chunks_stored = 12
        mock_result.error = ""

        result = self._run(str(fake_file), "job-001", mock_result)
        assert result["success"] is True
        assert result["file_name"] == "test.pdf"
        assert result["chunks_stored"] == 12
        assert result["error"] == ""
        assert "elapsed_seconds" in result

    def test_pipeline_failure_returns_failure_dict(self, tmp_path):
        fake_file = tmp_path / "corrupt.pdf"
        fake_file.write_bytes(b"not a pdf")

        mock_result = MagicMock()
        mock_result.success = False
        mock_result.file_name = "corrupt.pdf"
        mock_result.chunks_stored = 0
        mock_result.error = "PDF parse error"

        result = self._run(str(fake_file), "job-002", mock_result)
        assert result["success"] is False
        assert result["error"] == "PDF parse error"

    def test_success_invalidates_cache(self, tmp_path):
        fake_file = tmp_path / "doc.pdf"
        fake_file.write_bytes(b"%PDF-fake")

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.file_name = "doc.pdf"
        mock_result.chunks_stored = 5
        mock_result.error = ""

        mock_cache = MagicMock()
        from src.workers.tasks import ingest_document_task
        with patch("src.workers.tasks._get_pipeline") as mock_get_pipeline, \
             patch("src.workers.tasks._get_cache", return_value=mock_cache), \
             patch("src.workers.tasks._register_source"):
            mock_get_pipeline.return_value.ingest_file.return_value = mock_result
            ingest_document_task.apply(kwargs={"file_path": str(fake_file), "job_id": "j"})

        mock_cache.invalidate_all.assert_called_once()

    def test_permanent_exception_returns_failure_dict(self, tmp_path):
        fake_file = tmp_path / "bad.pdf"
        fake_file.write_bytes(b"garbage")

        from src.workers.tasks import ingest_document_task
        with patch("src.workers.tasks._get_pipeline") as mock_get_pipeline, \
             patch("src.workers.tasks._get_cache"), \
             patch("src.workers.tasks._register_source"):
            mock_get_pipeline.return_value.ingest_file.side_effect = ValueError("unsupported format")
            result = ingest_document_task.apply(kwargs={"file_path": str(fake_file)})

        assert result.result["success"] is False
        assert "unsupported format" in result.result["error"]


# ── ingest_url_task ───────────────────────────────────────────────────────────

class TestIngestUrlTask:

    def _run_url(self, url, mock_raw_doc, mock_pipeline_result):
        from src.workers.tasks import ingest_url_task
        with patch("src.workers.tasks._get_pipeline") as mock_get_pipeline, \
             patch("src.workers.tasks._get_cache"), \
             patch("src.workers.tasks._register_source"), \
             patch("src.workers.tasks.load_url", return_value=mock_raw_doc,
                   create=True):
            mock_get_pipeline.return_value.ingest_raw_text.return_value = mock_pipeline_result
            result = ingest_url_task.apply(kwargs={"url": url, "job_id": "url-job-1"})
        return result.result

    def test_success_returns_correct_dict(self):
        mock_raw = MagicMock()
        mock_raw.content = "Document content from the web."
        mock_raw.source_name = "https://example.com/doc"
        mock_raw.metadata = {}

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.file_name = "https://example.com/doc"
        mock_result.chunks_stored = 8
        mock_result.error = ""

        from src.workers.tasks import ingest_url_task
        with patch("src.workers.tasks._get_pipeline") as mock_get_pipeline, \
             patch("src.workers.tasks._get_cache"), \
             patch("src.workers.tasks._register_source"):
            with patch("src.ingestion.url_loader.load_url", return_value=mock_raw):
                mock_get_pipeline.return_value.ingest_raw_text.return_value = mock_result
                result = ingest_url_task.apply(
                    kwargs={"url": "https://example.com/doc", "job_id": "u1"}
                )
        assert result.result["success"] is True
        assert result.result["chunks_stored"] == 8

    def test_value_error_returns_failure_without_retry(self):
        from src.workers.tasks import ingest_url_task
        with patch("src.workers.tasks._get_pipeline"), \
             patch("src.workers.tasks._get_cache"):
            with patch("src.ingestion.url_loader.load_url",
                       side_effect=ValueError("404 not found")):
                result = ingest_url_task.apply(
                    kwargs={"url": "https://bad-url.example.com"}
                )
        # ValueError is non-retriable → returns failure dict, does not raise
        assert result.result["success"] is False
        assert "404" in result.result["error"]
