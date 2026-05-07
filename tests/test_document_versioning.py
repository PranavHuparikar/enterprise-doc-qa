"""
test_document_versioning.py — Tests for document versioning (doc_version, content_hash).

INTERVIEW TALKING POINT:
"Every chunk now carries a SHA-256 content hash. I test three properties:
1. Same content → same hash (deterministic, enabling idempotent re-ingest)
2. Different content → different hash (collision resistance)
3. Hash is stored in metadata (accessible to the vector store for dedup checks)"
"""

import hashlib
import pytest

from src.ingestion.chunker import DocumentChunker, DocumentChunk
from src.ingestion.loader import RawDocument


@pytest.fixture
def chunker():
    return DocumentChunker(chunk_size=200, chunk_overlap=20)


@pytest.fixture
def sample_doc():
    return RawDocument(
        content=(
            "Section 1: Revenue Analysis\n\n"
            "Total revenue for FY2024 was ₹42 crore, representing an 18% "
            "year-over-year increase driven by strong performance in the "
            "enterprise segment.\n\n"
            "Section 2: Operating Expenses\n\n"
            "Operating expenses rose by 12% to ₹28 crore, primarily due to "
            "headcount expansion and infrastructure investment.\n\n"
            "Section 3: Profitability\n\n"
            "Net profit margin improved to 11.4%, up from 9.8% in FY2023, "
            "reflecting operational leverage as revenue scaled."
        ),
        file_name="annual_report_2024.pdf",
        file_path="/uploads/annual_report_2024.pdf",
        file_type="pdf",
        page_count=3,
    )


class TestDocumentVersioning:

    def test_chunks_have_doc_version_field(self, chunker, sample_doc):
        chunks = chunker.chunk(sample_doc)
        assert len(chunks) > 0
        for chunk in chunks:
            assert "doc_version" in chunk.metadata
            assert len(chunk.metadata["doc_version"]) == 8  # 8 hex chars

    def test_chunks_have_content_hash_field(self, chunker, sample_doc):
        chunks = chunker.chunk(sample_doc)
        for chunk in chunks:
            assert "content_hash" in chunk.metadata
            assert len(chunk.metadata["content_hash"]) == 64  # Full SHA-256 hex

    def test_same_content_same_hash(self, chunker, sample_doc):
        """Determinism: re-chunking the same doc produces identical hashes."""
        chunks_1 = chunker.chunk(sample_doc)
        chunks_2 = chunker.chunk(sample_doc)

        assert len(chunks_1) == len(chunks_2)
        for c1, c2 in zip(chunks_1, chunks_2):
            assert c1.metadata["content_hash"] == c2.metadata["content_hash"]

    def test_different_content_different_hash(self, chunker):
        doc_a = RawDocument(
            content="Revenue was ₹42 crore in FY2024." * 5,
            file_name="a.pdf", file_path="/a.pdf", file_type="pdf",
        )
        doc_b = RawDocument(
            content="Revenue was ₹50 crore in FY2024." * 5,
            file_name="b.pdf", file_path="/b.pdf", file_type="pdf",
        )

        chunks_a = chunker.chunk(doc_a)
        chunks_b = chunker.chunk(doc_b)

        hashes_a = {c.metadata["content_hash"] for c in chunks_a}
        hashes_b = {c.metadata["content_hash"] for c in chunks_b}
        assert hashes_a != hashes_b

    def test_doc_version_matches_content_hash_prefix(self, chunker, sample_doc):
        """doc_version must be the first 8 chars of content_hash."""
        chunks = chunker.chunk(sample_doc)
        for chunk in chunks:
            assert chunk.metadata["doc_version"] == chunk.metadata["content_hash"][:8]

    def test_content_hash_is_sha256(self, chunker, sample_doc):
        """Verify hash algorithm by manually computing SHA-256."""
        chunks = chunker.chunk(sample_doc)
        for chunk in chunks:
            expected = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
            assert chunk.metadata["content_hash"] == expected

    def test_chunk_id_is_deterministic(self, chunker, sample_doc):
        """chunk_id must be deterministic across ingestions."""
        chunks_1 = chunker.chunk(sample_doc)
        chunks_2 = chunker.chunk(sample_doc)
        for c1, c2 in zip(chunks_1, chunks_2):
            assert c1.chunk_id == c2.chunk_id

    def test_metadata_source_populated(self, chunker, sample_doc):
        chunks = chunker.chunk(sample_doc)
        for chunk in chunks:
            assert chunk.metadata["source"] == "annual_report_2024.pdf"
            assert chunk.metadata["file_type"] == "pdf"

    def test_empty_document_produces_no_chunks(self, chunker):
        empty_doc = RawDocument(
            content="",
            file_name="empty.pdf", file_path="/empty.pdf", file_type="pdf",
        )
        chunks = chunker.chunk(empty_doc)
        assert chunks == []

    def test_very_short_chunks_filtered(self, chunker):
        """Chunks under 50 chars should be discarded."""
        short_doc = RawDocument(
            content="Short.\n\n" * 20,
            file_name="short.pdf", file_path="/short.pdf", file_type="pdf",
        )
        chunks = chunker.chunk(short_doc)
        for chunk in chunks:
            assert len(chunk.content.strip()) >= 50
