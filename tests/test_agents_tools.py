"""
Tests for src/agents/tools.py — retrieve_from_documents and search_web tools.

Strategy: patch VectorStore (heavy init), CRAG filter, contextual compressor,
and DuckDuckGo so no real services or API keys are needed.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.vector_store import RetrievedChunk


def _make_chunk(content: str = "relevant content", source: str = "doc.pdf", score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        content=content,
        source_name=source,
        chunk_index=0,
        score=score,
        metadata={"source": source, "page_number": 1, "section": "Introduction"},
    )


# ── Module-level patches applied to all tests ─────────────────────────────────
# VectorStore.__init__ tries to connect to Pinecone/Chroma on import.
# Patch it at the class level to prevent that.

@pytest.fixture(autouse=True)
def _patch_vector_store(monkeypatch):
    """Prevent VectorStore from connecting to any backend on import."""
    mock_vs = MagicMock()
    mock_vs.search.return_value = []
    mock_vs.embedding_model.encode_single.return_value = [0.0] * 768
    mock_vs._backend.query.return_value = []
    with patch("src.agents.tools._vector_store", mock_vs):
        yield mock_vs


@pytest.fixture(autouse=True)
def _reset_tool_singletons():
    """Reset lazy-initialised _compressor and _crag between tests."""
    import src.agents.tools as tools_mod
    original_compressor = tools_mod._compressor
    original_crag = tools_mod._crag
    tools_mod._compressor = None
    tools_mod._crag = None
    yield
    tools_mod._compressor = original_compressor
    tools_mod._crag = original_crag


# ── retrieve_from_documents ───────────────────────────────────────────────────

class TestRetrieveFromDocuments:

    def test_returns_formatted_result_with_citations(self, _patch_vector_store):
        _patch_vector_store.search.return_value = [_make_chunk("Revenue was $4.2B.", "annual_report.pdf", 0.9)]

        from src.agents.tools import retrieve_from_documents
        with patch("src.core.config.get_settings") as mock_settings:
            s = MagicMock()
            s.retrieval_top_k = 5
            s.retrieval_score_threshold = 0.3
            s.enable_query_optimization = False
            s.enable_crag = False
            s.enable_contextual_compression = False
            mock_settings.return_value = s
            import src.agents.tools as tools_mod
            tools_mod.settings = s
            result = retrieve_from_documents.invoke({"query": "What was the revenue?"})

        assert "annual_report.pdf" in result
        assert "4.2B" in result
        assert "Source 1" in result

    def test_no_results_returns_not_found_message(self, _patch_vector_store):
        _patch_vector_store.search.return_value = []
        _patch_vector_store._backend.query.return_value = []

        from src.agents.tools import retrieve_from_documents
        import src.agents.tools as tools_mod
        tools_mod.settings.enable_query_optimization = False
        tools_mod.settings.enable_crag = False
        tools_mod.settings.enable_contextual_compression = False

        result = retrieve_from_documents.invoke({"query": "Unknown topic XYZ"})
        assert "No relevant information" in result

    def test_exception_returns_error_message(self, _patch_vector_store):
        _patch_vector_store.search.side_effect = Exception("DB connection lost")

        from src.agents.tools import retrieve_from_documents
        import src.agents.tools as tools_mod
        tools_mod.settings.enable_query_optimization = False
        tools_mod.settings.enable_crag = False
        tools_mod.settings.enable_contextual_compression = False

        result = retrieve_from_documents.invoke({"query": "any query"})
        assert "Error" in result

    def test_crag_irrelevant_triggers_fallback_message(self, _patch_vector_store):
        chunk = _make_chunk("Some unrelated text", "doc.pdf", 0.5)
        _patch_vector_store.search.return_value = [chunk]

        mock_crag = MagicMock()
        crag_result = MagicMock()
        crag_result.chunks = []
        crag_result.needs_web_search = True
        mock_crag.filter.return_value = crag_result

        from src.agents.tools import retrieve_from_documents
        import src.agents.tools as tools_mod
        tools_mod.settings.enable_query_optimization = False
        tools_mod.settings.enable_crag = True
        tools_mod.settings.enable_contextual_compression = False
        tools_mod._crag = mock_crag

        result = retrieve_from_documents.invoke({"query": "What was the revenue?"})
        assert "CRAG" in result or "web search" in result.lower()

    def test_contextual_compression_applied(self, _patch_vector_store):
        chunk = _make_chunk("Background... revenue $4.2B. More background.", "doc.pdf", 0.8)
        _patch_vector_store.search.return_value = [chunk]

        mock_compressor = MagicMock()
        compressed = _make_chunk("revenue $4.2B.", "doc.pdf", 0.8)
        mock_compressor.compress.return_value = [compressed]

        from src.agents.tools import retrieve_from_documents
        import src.agents.tools as tools_mod
        tools_mod.settings.enable_query_optimization = False
        tools_mod.settings.enable_crag = False
        tools_mod.settings.enable_contextual_compression = True
        tools_mod._compressor = mock_compressor

        result = retrieve_from_documents.invoke({"query": "revenue?"})
        mock_compressor.compress.assert_called_once()
        assert "doc.pdf" in result

    def test_compression_drops_all_chunks_returns_not_found(self, _patch_vector_store):
        chunk = _make_chunk("Background text only.", "doc.pdf", 0.6)
        _patch_vector_store.search.return_value = [chunk]

        mock_compressor = MagicMock()
        mock_compressor.compress.return_value = []  # all dropped

        from src.agents.tools import retrieve_from_documents
        import src.agents.tools as tools_mod
        tools_mod.settings.enable_query_optimization = False
        tools_mod.settings.enable_crag = False
        tools_mod.settings.enable_contextual_compression = True
        tools_mod._compressor = mock_compressor

        result = retrieve_from_documents.invoke({"query": "revenue?"})
        assert "No relevant information" in result or "compression" in result.lower()

    def test_citation_includes_page_and_section(self, _patch_vector_store):
        chunk = RetrievedChunk(
            content="Net profit: ₹4,200cr.",
            source_name="report.pdf",
            chunk_index=0,
            score=0.92,
            metadata={"source": "report.pdf", "page_number": 12, "section": "Financials"},
        )
        _patch_vector_store.search.return_value = [chunk]

        from src.agents.tools import retrieve_from_documents
        import src.agents.tools as tools_mod
        tools_mod.settings.enable_query_optimization = False
        tools_mod.settings.enable_crag = False
        tools_mod.settings.enable_contextual_compression = False

        result = retrieve_from_documents.invoke({"query": "profit"})
        assert "p.12" in result
        assert "Financials" in result


# ── search_web ────────────────────────────────────────────────────────────────

class TestSearchWeb:

    def test_returns_web_results(self):
        from src.agents.tools import search_web
        mock_search = MagicMock()
        mock_search.return_value.run.return_value = "Web result: the answer is 42."

        with patch("langchain_community.tools.DuckDuckGoSearchRun", return_value=mock_search.return_value):
            result = search_web.invoke({"query": "what is the answer to everything?"})

        assert "Web Search Results" in result
        assert "42" in result

    def test_web_search_failure_returns_error_message(self):
        from src.agents.tools import search_web
        mock_search = MagicMock()
        mock_search.run.side_effect = Exception("Network error")

        with patch("langchain_community.tools.DuckDuckGoSearchRun", return_value=mock_search):
            result = search_web.invoke({"query": "broken query"})

        assert "failed" in result.lower() or "error" in result.lower()

    def test_duckduckgo_import_error_returns_graceful_message(self):
        from src.agents.tools import search_web
        with patch.dict("sys.modules", {"langchain_community.tools": None}):
            result = search_web.invoke({"query": "query"})
        assert "failed" in result.lower() or "error" in result.lower()


# ── _retrieve_with_optimization routing ──────────────────────────────────────

class TestRetrieveWithOptimization:

    def test_no_optimization_calls_search_directly(self, _patch_vector_store):
        _patch_vector_store.search.return_value = [_make_chunk()]
        from src.agents.tools import _retrieve_with_optimization
        import src.agents.tools as tools_mod
        tools_mod.settings.enable_query_optimization = False
        tools_mod.settings.retrieval_top_k = 5

        result = _retrieve_with_optimization("test query")
        _patch_vector_store.search.assert_called_once_with(query="test query", top_k=5)
        assert len(result) == 1

    def test_hyde_strategy_routed(self, _patch_vector_store):
        from src.agents.tools import _retrieve_with_optimization
        import src.agents.tools as tools_mod
        tools_mod.settings.enable_query_optimization = True
        tools_mod.settings.query_optimization_strategy = "hyde"

        mock_hyde = MagicMock(return_value=[_make_chunk()])
        with patch("src.improvements.query_optimization.query_optimizer.hyde_retrieve", mock_hyde):
            result = _retrieve_with_optimization("hyde test query")
        mock_hyde.assert_called_once()

    def test_multi_query_strategy_routed(self, _patch_vector_store):
        from src.agents.tools import _retrieve_with_optimization
        import src.agents.tools as tools_mod
        tools_mod.settings.enable_query_optimization = True
        tools_mod.settings.query_optimization_strategy = "multi_query"

        mock_mq = MagicMock(return_value=[_make_chunk()])
        with patch("src.improvements.query_optimization.query_optimizer.multi_query_retrieve", mock_mq):
            result = _retrieve_with_optimization("multi query test")
        mock_mq.assert_called_once()
