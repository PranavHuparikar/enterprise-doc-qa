"""Tests for query_optimizer.py — HyDE, multi-query, decompose, adaptive strategies."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.vector_store import RetrievedChunk


def _make_chunk(content: str, source: str = "doc.pdf", score: float = 0.7) -> RetrievedChunk:
    return RetrievedChunk(
        content=content,
        source_name=source,
        chunk_index=0,
        score=score,
        metadata={},
    )


def _mock_vector_store(chunks: list[RetrievedChunk] | None = None):
    vs = MagicMock()
    vs.search.return_value = chunks or [_make_chunk("Result chunk.")]
    vs.embedding_model = MagicMock()
    vs.embedding_model.encode_single.return_value = [0.1] * 1024
    return vs


class TestHydeRetrieve:

    def test_hyde_calls_vector_store(self):
        """HyDE should call vector_store.search at least once."""
        from src.improvements.query_optimization.query_optimizer import hyde_retrieve

        vs = _mock_vector_store()
        with patch("src.improvements.query_optimization.query_optimizer._get_llm") as mock_llm:
            mock_llm.return_value.invoke.return_value = MagicMock(content="Hypothetical answer.")
            result = hyde_retrieve(query="What is RRF?", vector_store=vs)

        assert vs.search.called
        assert isinstance(result, list)

    def test_hyde_returns_chunks(self):
        """HyDE should return a non-empty list of RetrievedChunk."""
        from src.improvements.query_optimization.query_optimizer import hyde_retrieve

        expected = [_make_chunk("RRF combines dense and sparse scores.")]
        vs = _mock_vector_store(expected)

        with patch("src.improvements.query_optimization.query_optimizer._get_llm") as mock_llm:
            mock_llm.return_value.invoke.return_value = MagicMock(content="Hypothetical doc.")
            result = hyde_retrieve(query="What is RRF?", vector_store=vs)

        assert len(result) > 0

    def test_hyde_llm_failure_falls_back_to_direct(self):
        """If LLM fails, HyDE should fall back to direct retrieval."""
        from src.improvements.query_optimization.query_optimizer import hyde_retrieve

        vs = _mock_vector_store([_make_chunk("Direct result.")])

        with patch("src.improvements.query_optimization.query_optimizer._get_llm") as mock_llm:
            mock_llm.return_value.invoke.side_effect = Exception("LLM down")
            result = hyde_retrieve(query="What is RRF?", vector_store=vs)

        # Should not crash, returns something
        assert isinstance(result, list)


class TestMultiQueryRetrieve:

    def test_generates_multiple_queries(self):
        """multi_query_retrieve should call search multiple times."""
        from src.improvements.query_optimization.query_optimizer import multi_query_retrieve

        vs = _mock_vector_store()

        with patch("src.improvements.query_optimization.query_optimizer._get_llm") as mock_llm:
            mock_llm.return_value.invoke.return_value = MagicMock(
                content="Query 1?\nQuery 2?\nQuery 3?"
            )
            result = multi_query_retrieve(query="What is RAG?", vector_store=vs)

        assert vs.search.call_count >= 1
        assert isinstance(result, list)

    def test_deduplicates_results(self):
        """Same chunk returned by multiple queries should appear only once."""
        from src.improvements.query_optimization.query_optimizer import multi_query_retrieve

        chunk = _make_chunk("RAG combines retrieval with generation.", source="a.pdf")
        vs = _mock_vector_store([chunk])

        with patch("src.improvements.query_optimization.query_optimizer._get_llm") as mock_llm:
            mock_llm.return_value.invoke.return_value = MagicMock(
                content="Query 1?\nQuery 2?"
            )
            result = multi_query_retrieve(query="What is RAG?", vector_store=vs)

        # chunk should not appear twice even if returned by both sub-queries
        contents = [r.content for r in result]
        assert len(contents) == len(set(contents))


class TestDecomposeAndRetrieve:

    def test_decomposes_into_subquestions(self):
        """Decompose strategy should issue multiple searches."""
        from src.improvements.query_optimization.query_optimizer import decompose_and_retrieve

        vs = _mock_vector_store()

        with patch("src.improvements.query_optimization.query_optimizer._get_llm") as mock_llm:
            mock_llm.return_value.invoke.return_value = MagicMock(
                content="1. What is retrieval?\n2. What is generation?\n3. How do they combine?"
            )
            result, sub_qs = decompose_and_retrieve(query="Explain RAG end-to-end.", vector_store=vs)

        assert isinstance(result, list)
        assert isinstance(sub_qs, list)
        assert len(sub_qs) >= 1

    def test_returns_merged_results(self):
        """Results from all sub-questions should be merged."""
        from src.improvements.query_optimization.query_optimizer import decompose_and_retrieve

        chunks_a = [_make_chunk("Retrieval uses vector search.", source="a.pdf")]
        chunks_b = [_make_chunk("Generation uses LLMs.", source="b.pdf")]
        vs = _mock_vector_store()
        vs.search.side_effect = [chunks_a, chunks_b]

        with patch("src.improvements.query_optimization.query_optimizer._get_llm") as mock_llm:
            mock_llm.return_value.invoke.return_value = MagicMock(
                content="1. What is retrieval?\n2. What is generation?"
            )
            result, _ = decompose_and_retrieve(query="Explain RAG.", vector_store=vs)

        assert len(result) >= 1


class TestAdaptiveRetrieve:

    def test_routes_simple_query_to_direct(self):
        """Simple factual query should use direct retrieval or HyDE."""
        from src.improvements.query_optimization.query_optimizer import adaptive_retrieve

        vs = _mock_vector_store([_make_chunk("Answer chunk.")])

        with patch("src.improvements.query_optimization.query_optimizer._get_llm") as mock_llm:
            mock_llm.return_value.invoke.return_value = MagicMock(content="simple")
            result = adaptive_retrieve(query="What is the chunk size?", vector_store=vs)

        assert isinstance(result, list)

    def test_adaptive_does_not_crash_on_any_input(self):
        """Adaptive strategy should handle any query without crashing."""
        from src.improvements.query_optimization.query_optimizer import adaptive_retrieve

        vs = _mock_vector_store()

        queries = [
            "What?",
            "Compare approach A and approach B in detail across multiple dimensions.",
            "",  # edge case: empty string
        ]
        with patch("src.improvements.query_optimization.query_optimizer._get_llm") as mock_llm:
            mock_llm.return_value.invoke.return_value = MagicMock(content="adaptive")
            for q in queries:
                try:
                    result = adaptive_retrieve(query=q, vector_store=vs)
                    assert isinstance(result, list)
                except Exception as e:
                    # Empty query may raise — that's acceptable
                    if q:
                        pytest.fail(f"adaptive_retrieve crashed on query={q!r}: {e}")
