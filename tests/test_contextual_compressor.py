"""Tests for ContextualCompressor — LLM-based chunk excerpt extraction."""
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


def _make_compressor():
    from src.improvements.retrieval.contextual_compressor import ContextualCompressor
    with patch("src.improvements.retrieval.contextual_compressor._get_llm", return_value=MagicMock()):
        c = ContextualCompressor()
    c._chain = MagicMock()
    return c


class TestContextualCompressor:

    def test_compress_returns_relevant_excerpt(self):
        """Compressor should return a chunk with only the relevant excerpt."""
        compressor = _make_compressor()
        chunk = _make_chunk("Background info... The revenue was $4.2B in FY2024. More noise.")
        compressor._chain.invoke.return_value = "The revenue was $4.2B in FY2024."

        result = compressor.compress("What was the revenue?", [chunk])

        assert len(result) == 1
        assert "4.2B" in result[0].content

    def test_not_relevant_marker_drops_chunk(self):
        """Chunks where LLM returns [NOT RELEVANT] should be excluded."""
        compressor = _make_compressor()
        chunk = _make_chunk("This is about cooking recipes.")
        compressor._chain.invoke.return_value = "[NOT RELEVANT]"

        result = compressor.compress("What was the revenue?", [chunk])

        assert result == []

    def test_empty_llm_response_drops_chunk(self):
        """Short/empty LLM response (below min_length) should drop the chunk."""
        compressor = _make_compressor()
        chunk = _make_chunk("Some content.")
        compressor._chain.invoke.return_value = "ok"  # < 20 chars → dropped

        result = compressor.compress("Query?", [chunk])

        assert result == []

    def test_metadata_preserved_after_compression(self):
        """Source metadata must be preserved from original chunk."""
        compressor = _make_compressor()
        chunk = _make_chunk("Net profit was ₹4,200 crore.", source="annual_report.pdf", score=0.85)
        compressor._chain.invoke.return_value = "Net profit was ₹4,200 crore."

        result = compressor.compress("What was the net profit?", [chunk])

        assert len(result) == 1
        assert result[0].source_name == "annual_report.pdf"
        assert result[0].score == 0.85

    def test_empty_chunk_list_returns_empty(self):
        """Compressing an empty list should return empty."""
        compressor = _make_compressor()
        result = compressor.compress("Query?", [])
        assert result == []

    def test_multiple_chunks_compressed_independently(self):
        """Each chunk should be compressed independently."""
        compressor = _make_compressor()
        chunks = [
            _make_chunk("Revenue was $4.2B. Background text.", source="a.pdf"),
            _make_chunk("Unrelated cooking content.", source="b.pdf"),
            _make_chunk("Net profit was ₹4200cr. More noise.", source="c.pdf"),
        ]
        responses = [
            "Total revenue was $4.2 billion for the fiscal year.",
            "[NOT RELEVANT]",
            "Net profit was ₹4,200 crore, up 12% year-over-year.",
        ]
        compressor._chain.invoke.side_effect = responses

        result = compressor.compress("Financial results?", chunks)

        assert len(result) == 2
        sources = [r.source_name for r in result]
        assert "a.pdf" in sources
        assert "c.pdf" in sources
        assert "b.pdf" not in sources

    def test_llm_error_on_chunk_keeps_original(self):
        """If LLM fails on a chunk, the original chunk is kept (graceful fallback)."""
        compressor = _make_compressor()
        chunks = [
            _make_chunk("Good content for a.pdf.", source="a.pdf"),
            _make_chunk("Good content for b.pdf.", source="b.pdf"),
        ]
        # a.pdf fails, b.pdf returns valid excerpt
        compressor._chain.invoke.side_effect = [
            Exception("LLM error"),
            "Good content for b.pdf.",
        ]

        result = compressor.compress("Query?", chunks)

        # a.pdf kept as original (fallback on error), b.pdf compressed
        assert len(result) == 2
        sources = [r.source_name for r in result]
        assert "a.pdf" in sources
        assert "b.pdf" in sources
