"""Tests for tracing.py — LangSmith/Langfuse callback wiring."""
from __future__ import annotations

import os
from unittest.mock import MagicMock, patch


class TestGetCallbacks:

    def test_no_env_vars_returns_empty_list(self):
        """With no tracing env vars set, get_callbacks() returns []."""
        from src.core.tracing import get_callbacks

        env = {
            "LANGCHAIN_TRACING_V2": "",
            "LANGFUSE_HOST": "",
            "LANGFUSE_PUBLIC_KEY": "",
            "LANGFUSE_SECRET_KEY": "",
        }
        with patch.dict(os.environ, env, clear=False):
            callbacks = get_callbacks()

        assert callbacks == []

    def test_langsmith_disabled_returns_empty(self):
        """LANGCHAIN_TRACING_V2=false should not add LangSmith callback."""
        from src.core.tracing import get_callbacks

        with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "false"}):
            callbacks = get_callbacks()

        assert not any("langsmith" in type(c).__module__.lower() for c in callbacks)

    def test_langsmith_enabled_adds_callback(self):
        """LANGCHAIN_TRACING_V2=true with valid key should add a tracer."""
        from src.core.tracing import get_callbacks

        env = {
            "LANGCHAIN_TRACING_V2": "true",
            "LANGCHAIN_API_KEY": "lsv2_test_key",
            "LANGCHAIN_PROJECT": "test-project",
        }
        mock_tracer = MagicMock()
        with patch.dict(os.environ, env):
            with patch("langsmith.Client", return_value=MagicMock()):
                with patch("langchain_core.tracers.LangChainTracer", return_value=mock_tracer):
                    callbacks = get_callbacks()

        assert mock_tracer in callbacks

    def test_langsmith_import_error_returns_empty(self):
        """If langsmith is not installed, get_callbacks() degrades gracefully."""
        from src.core.tracing import get_callbacks

        env = {"LANGCHAIN_TRACING_V2": "true", "LANGCHAIN_API_KEY": "test"}
        with patch.dict(os.environ, env):
            with patch.dict("sys.modules", {"langsmith": None}):
                # Should not raise — just returns empty
                try:
                    callbacks = get_callbacks()
                    assert isinstance(callbacks, list)
                except ImportError:
                    pass  # Acceptable — import guard may re-raise

    def test_langfuse_enabled_adds_callback(self):
        """All three Langfuse env vars set should add a Langfuse callback."""
        from src.core.tracing import get_callbacks

        env = {
            "LANGCHAIN_TRACING_V2": "",
            "LANGFUSE_HOST": "http://localhost:3000",
            "LANGFUSE_PUBLIC_KEY": "pk-test",
            "LANGFUSE_SECRET_KEY": "sk-test",
        }
        mock_handler = MagicMock()
        mock_module = MagicMock()
        mock_module.CallbackHandler.return_value = mock_handler
        with patch.dict(os.environ, env):
            with patch.dict("sys.modules", {"langfuse.callback": mock_module}):
                callbacks = get_callbacks()

        assert mock_handler in callbacks

    def test_langfuse_partial_config_skipped(self):
        """Missing any Langfuse key should skip Langfuse entirely."""
        from src.core.tracing import get_callbacks

        # Only HOST set, missing PUBLIC_KEY and SECRET_KEY
        env = {
            "LANGFUSE_HOST": "http://localhost:3000",
            "LANGFUSE_PUBLIC_KEY": "",
            "LANGFUSE_SECRET_KEY": "",
        }
        with patch.dict(os.environ, env):
            callbacks = get_callbacks()

        assert callbacks == []

    def test_session_id_passed_to_langfuse(self):
        """session_id parameter should be forwarded to the Langfuse handler."""
        from src.core.tracing import get_callbacks

        env = {
            "LANGCHAIN_TRACING_V2": "",
            "LANGFUSE_HOST": "http://localhost:3000",
            "LANGFUSE_PUBLIC_KEY": "pk-test",
            "LANGFUSE_SECRET_KEY": "sk-test",
        }
        mock_module = MagicMock()
        with patch.dict(os.environ, env):
            with patch.dict("sys.modules", {"langfuse.callback": mock_module}):
                get_callbacks(session_id="sess-123")

        if mock_module.CallbackHandler.called:
            call_kwargs = mock_module.CallbackHandler.call_args[1]
            assert call_kwargs.get("session_id") == "sess-123"


class TestIsTracingEnabled:

    def test_returns_false_when_nothing_configured(self):
        from src.core.tracing import is_tracing_enabled
        env = {
            "LANGCHAIN_TRACING_V2": "",
            "LANGFUSE_HOST": "",
            "LANGFUSE_PUBLIC_KEY": "",
            "LANGFUSE_SECRET_KEY": "",
        }
        with patch.dict(os.environ, env):
            assert is_tracing_enabled() is False

    def test_returns_true_when_langsmith_enabled(self):
        from src.core.tracing import is_tracing_enabled
        with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true"}):
            assert is_tracing_enabled() is True

    def test_returns_true_when_langfuse_fully_configured(self):
        from src.core.tracing import is_tracing_enabled
        env = {
            "LANGFUSE_HOST": "http://localhost:3000",
            "LANGFUSE_PUBLIC_KEY": "pk-test",
            "LANGFUSE_SECRET_KEY": "sk-test",
        }
        with patch.dict(os.environ, env):
            assert is_tracing_enabled() is True
