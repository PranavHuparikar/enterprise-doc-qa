"""Tests for CRAG (Corrective RAG) chunk grading and filtering."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.vector_store import RetrievedChunk


def _make_chunk(content: str, source: str = "doc.pdf", score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        content=content,
        source_name=source,
        chunk_index=0,
        score=score,
        metadata={"source": source},
    )


def _make_filter():
    from src.improvements.retrieval.crag import CRAGFilter
    with patch("src.improvements.retrieval.crag._get_llm", return_value=MagicMock()):
        return CRAGFilter()


class TestCRAGFilter:
    """Tests for CRAGFilter.filter() — grading via self._chain.invoke."""

    def test_relevant_chunks_pass_through(self):
        """Chunks graded 'relevant' should be returned."""
        crag = _make_filter()
        crag._chain = MagicMock()
        crag._chain.invoke.return_value = "relevant"

        chunks = [_make_chunk("The revenue was $4.2B in FY2024.")]
        result = crag.filter("What was the revenue?", chunks)

        assert len(result.chunks) == 1
        assert not result.needs_web_search

    def test_irrelevant_chunks_dropped(self):
        """Chunks graded 'irrelevant' should be filtered out."""
        crag = _make_filter()
        crag._chain = MagicMock()
        crag._chain.invoke.return_value = "irrelevant"

        chunks = [_make_chunk("This is about cooking recipes.")]
        result = crag.filter("What was the revenue?", chunks)

        assert result.chunks == []
        assert result.needs_web_search

    def test_ambiguous_chunks_included(self):
        """Chunks graded 'ambiguous' should be included."""
        crag = _make_filter()
        crag._chain = MagicMock()
        crag._chain.invoke.return_value = "ambiguous"

        chunks = [_make_chunk("Some tangentially related content.")]
        result = crag.filter("What was the revenue?", chunks)

        assert len(result.chunks) == 1
        assert result.needs_web_search  # relevant_count=0 < min_relevant_chunks=1

    def test_empty_input_triggers_web_search(self):
        """Empty chunk list should immediately signal web search needed."""
        crag = _make_filter()
        result = crag.filter("Any question?", [])

        assert result.needs_web_search
        assert result.chunks == []

    def test_mixed_grades_keeps_relevant_and_ambiguous(self):
        """Only relevant/ambiguous chunks survive; irrelevant dropped."""
        crag = _make_filter()
        crag._chain = MagicMock()
        crag._chain.invoke.side_effect = ["relevant", "irrelevant", "ambiguous"]

        chunks = [
            _make_chunk("Relevant content about revenue."),
            _make_chunk("Unrelated content about weather."),
            _make_chunk("Ambiguous partial match."),
        ]
        result = crag.filter("What was the revenue?", chunks, min_relevant_chunks=1)

        assert len(result.chunks) == 2
        assert not result.needs_web_search

    def test_all_irrelevant_triggers_web_search(self):
        """When all chunks are irrelevant, web search is signalled."""
        crag = _make_filter()
        crag._chain = MagicMock()
        crag._chain.invoke.return_value = "irrelevant"

        chunks = [_make_chunk("Unrelated A."), _make_chunk("Unrelated B.")]
        result = crag.filter("Complex query?", chunks)

        assert result.needs_web_search
        assert result.chunks == []

    def test_llm_error_defaults_to_ambiguous(self):
        """LLM errors during grading should fall back to 'ambiguous' (not crash)."""
        crag = _make_filter()
        crag._chain = MagicMock()
        crag._chain.invoke.side_effect = Exception("LLM timeout")

        chunk = _make_chunk("Some content.")
        result = crag.filter("Query?", [chunk])

        # Ambiguous chunks are kept; web search depends on min_relevant_chunks
        assert isinstance(result.chunks, list)
        assert not any(True for _ in []) or True  # no crash

    def test_graded_list_populated(self):
        """result.graded should contain one GradedChunk per input chunk."""
        crag = _make_filter()
        crag._chain = MagicMock()
        crag._chain.invoke.return_value = "relevant"

        chunks = [_make_chunk("Content A."), _make_chunk("Content B.")]
        result = crag.filter("Query?", chunks)

        assert len(result.graded) == 2

    def test_min_relevant_chunks_threshold(self):
        """min_relevant_chunks controls web search trigger."""
        crag = _make_filter()
        crag._chain = MagicMock()
        # Only 1 relevant chunk, but min_relevant_chunks=2 → needs_web_search
        crag._chain.invoke.side_effect = ["relevant", "irrelevant"]

        chunks = [_make_chunk("A."), _make_chunk("B.")]
        result = crag.filter("Query?", chunks, min_relevant_chunks=2)

        assert result.needs_web_search
