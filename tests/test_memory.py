"""
test_memory.py — Unit tests for conversation memory backends.

Covers:
- ConversationMemory: add/retrieve, window enforcement, isolation, format
- get_memory() factory: SQLite vs Redis backend selection
- RedisConversationMemory: Redis-down resilience, list parsing, pipeline calls
"""

import json
import pytest
from unittest.mock import MagicMock, patch

from src.improvements.memory.conversation_memory import ConversationMemory


# ── ConversationMemory (in-memory) ────────────────────────────────────────────

class TestConversationMemory:

    def test_empty_session_returns_empty_history(self):
        mem = ConversationMemory(window_size=5)
        assert mem.get_history("sess-new") == []

    def test_add_turn_and_retrieve(self):
        mem = ConversationMemory(window_size=5)
        mem.add_turn("s1", "What is revenue?", "Revenue is ₹42 crore.")
        history = mem.get_history("s1")
        assert len(history) == 1
        assert history[0] == ("What is revenue?", "Revenue is ₹42 crore.")

    def test_multiple_turns_ordered_oldest_first(self):
        mem = ConversationMemory(window_size=5)
        mem.add_turn("s", "Q1", "A1")
        mem.add_turn("s", "Q2", "A2")
        history = mem.get_history("s")
        assert history[0] == ("Q1", "A1")
        assert history[1] == ("Q2", "A2")

    def test_window_size_evicts_oldest(self):
        mem = ConversationMemory(window_size=2)
        mem.add_turn("s", "Q1", "A1")
        mem.add_turn("s", "Q2", "A2")
        mem.add_turn("s", "Q3", "A3")  # Q1 should be evicted
        history = mem.get_history("s")
        assert len(history) == 2
        assert history[0][0] == "Q2"
        assert history[1][0] == "Q3"

    def test_sessions_are_isolated(self):
        mem = ConversationMemory(window_size=5)
        mem.add_turn("sess-a", "Q", "A")
        assert mem.get_history("sess-b") == []

    def test_clear_session_removes_all_history(self):
        mem = ConversationMemory(window_size=5)
        mem.add_turn("s", "Q", "A")
        mem.clear_session("s")
        assert mem.get_history("s") == []

    def test_clear_nonexistent_session_does_not_raise(self):
        mem = ConversationMemory(window_size=5)
        mem.clear_session("ghost-session")  # should not raise

    def test_format_for_prompt_empty_returns_empty_string(self):
        mem = ConversationMemory(window_size=5)
        assert mem.format_for_prompt("sess-x") == ""

    def test_format_for_prompt_contains_qa_pairs(self):
        mem = ConversationMemory(window_size=5)
        mem.add_turn("s", "What is RAG?", "RAG combines retrieval and generation.")
        result = mem.format_for_prompt("s")
        assert "Previous conversation:" in result
        assert "Q: What is RAG?" in result
        assert "A: RAG combines retrieval and generation." in result

    def test_format_for_prompt_multiple_turns(self):
        mem = ConversationMemory(window_size=5)
        mem.add_turn("s", "Q1", "A1")
        mem.add_turn("s", "Q2", "A2")
        result = mem.format_for_prompt("s")
        assert result.index("Q1") < result.index("Q2")


# ── get_memory() factory ──────────────────────────────────────────────────────

class TestGetMemoryFactory:

    def test_returns_in_memory_by_default(self):
        import src.improvements.memory.conversation_memory as mem_mod
        mock_settings = MagicMock()
        mock_settings.use_redis_memory = False
        mock_settings.conversation_window_size = 5
        with patch.object(mem_mod, "get_settings", return_value=mock_settings):
            mem_mod.get_memory.cache_clear()
            result = mem_mod.get_memory()
            assert isinstance(result, ConversationMemory)
            mem_mod.get_memory.cache_clear()

    def test_returns_redis_memory_when_configured(self):
        import src.improvements.memory.conversation_memory as mem_mod
        from src.improvements.memory.redis_memory import RedisConversationMemory
        mock_settings = MagicMock()
        mock_settings.use_redis_memory = True
        mock_settings.conversation_window_size = 5
        mock_settings.redis_url = "redis://localhost:6379/0"
        with patch.object(mem_mod, "get_settings", return_value=mock_settings):
            mem_mod.get_memory.cache_clear()
            result = mem_mod.get_memory()
            assert isinstance(result, RedisConversationMemory)
            mem_mod.get_memory.cache_clear()


# ── RedisConversationMemory ───────────────────────────────────────────────────

class TestRedisConversationMemory:

    def _make(self, client=None):
        from src.improvements.memory.redis_memory import RedisConversationMemory
        mem = RedisConversationMemory(window_size=3, redis_url="redis://localhost/0")
        mem._client = client
        return mem

    def test_get_history_returns_empty_when_redis_down(self):
        mem = self._make(client=None)
        assert mem.get_history("sess") == []

    def test_add_turn_when_redis_down_does_not_raise(self):
        mem = self._make(client=None)
        mem.add_turn("sess", "Q", "A")  # must not raise

    def test_clear_session_when_redis_down_does_not_raise(self):
        mem = self._make(client=None)
        mem.clear_session("sess")  # must not raise

    def test_get_history_parses_redis_list(self):
        mock_client = MagicMock()
        mock_client.lrange.return_value = [
            json.dumps({"q": "Q2", "a": "A2"}),
            json.dumps({"q": "Q1", "a": "A1"}),
        ]
        mem = self._make(mock_client)
        history = mem.get_history("sess")
        # lrange returns newest-first; reversed gives oldest-first
        assert history == [("Q1", "A1"), ("Q2", "A2")]

    def test_get_history_returns_empty_on_empty_list(self):
        mock_client = MagicMock()
        mock_client.lrange.return_value = []
        mem = self._make(mock_client)
        assert mem.get_history("sess") == []

    def test_add_turn_calls_pipeline_commands(self):
        mock_client = MagicMock()
        mock_pipe = MagicMock()
        mock_client.pipeline.return_value = mock_pipe
        mem = self._make(mock_client)
        mem.add_turn("sess", "Q", "A")
        mock_pipe.lpush.assert_called_once()
        mock_pipe.ltrim.assert_called_once()
        mock_pipe.expire.assert_called_once()
        mock_pipe.execute.assert_called_once()

    def test_add_turn_stores_json_encoded_pair(self):
        mock_client = MagicMock()
        mock_pipe = MagicMock()
        mock_client.pipeline.return_value = mock_pipe
        mem = self._make(mock_client)
        mem.add_turn("sess", "What is RAG?", "A retrieval technique.")
        lpush_args = mock_pipe.lpush.call_args[0]
        stored = json.loads(lpush_args[1])
        assert stored["q"] == "What is RAG?"
        assert stored["a"] == "A retrieval technique."

    def test_format_for_prompt_uses_get_history(self):
        mock_client = MagicMock()
        mock_client.lrange.return_value = [
            json.dumps({"q": "What is RAG?", "a": "Retrieval-Augmented Generation."}),
        ]
        mem = self._make(mock_client)
        result = mem.format_for_prompt("sess")
        assert "Q: What is RAG?" in result
        assert "A: Retrieval-Augmented Generation." in result

    def test_format_for_prompt_empty_when_no_history(self):
        mock_client = MagicMock()
        mock_client.lrange.return_value = []
        mem = self._make(mock_client)
        assert mem.format_for_prompt("sess") == ""

    def test_clear_session_calls_delete(self):
        mock_client = MagicMock()
        mem = self._make(mock_client)
        mem.clear_session("sess-abc")
        mock_client.delete.assert_called_once_with("docqa:session:sess-abc")
