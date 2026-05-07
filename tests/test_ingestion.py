"""
test_ingestion.py — Unit tests for the ingestion pipeline.

INTERVIEW TALKING POINT:
Tests prove your code works without needing to run the full system.
We use pytest + unittest.mock to isolate each component.

Test philosophy:
- Unit tests: test one function/class in isolation (mock dependencies)
- Integration tests: test multiple components working together
- We mock the vector store in ingestion tests — we're testing the
  pipeline logic, not ChromaDB.

INTERVIEW: What's the difference between a mock and a stub?
- Stub: returns canned data, no assertions
- Mock: verifies that specific calls were made with specific args
We use both here via unittest.mock.
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ingestion.loader import DocumentLoader, RawDocument
from src.ingestion.chunker import DocumentChunker, DocumentChunk
from src.ingestion.pipeline import IngestionPipeline, IngestionResult


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_text_file(tmp_path: Path) -> Path:
    """Create a temporary text file for testing."""
    content = """
    Introduction to Machine Learning

    Machine learning is a subset of artificial intelligence that enables
    systems to learn and improve from experience without being explicitly
    programmed. It focuses on developing computer programs that can access
    data and use it to learn for themselves.

    Types of Machine Learning

    There are three main types of machine learning:
    supervised learning, unsupervised learning, and reinforcement learning.

    Supervised learning uses labeled datasets to train algorithms to
    classify data or predict outcomes accurately. Unsupervised learning
    uses machine learning algorithms to analyze and cluster unlabeled
    datasets. Reinforcement learning trains software agents to make
    decisions by rewarding desired behaviors.

    Applications of Machine Learning

    Machine learning is used in many real-world applications including
    image recognition, speech recognition, medical diagnosis, financial
    analysis, and natural language processing.
    """
    file_path = tmp_path / "test_document.txt"
    file_path.write_text(content, encoding="utf-8")
    return file_path


@pytest.fixture
def sample_raw_document() -> RawDocument:
    """Create a sample RawDocument for testing."""
    return RawDocument(
        content=(
            "This is the first paragraph of the document. It contains "
            "important information about artificial intelligence and machine "
            "learning systems.\n\n"
            "This is the second paragraph. It discusses deep learning, "
            "neural networks, and transformer architectures used in modern "
            "natural language processing applications.\n\n"
            "This is the third paragraph about RAG systems. Retrieval "
            "Augmented Generation combines information retrieval with "
            "language model generation to produce accurate answers."
        ),
        file_name="sample.txt",
        file_path="/tmp/sample.txt",
        file_type="txt",
    )


# ── DocumentLoader Tests ──────────────────────────────────────────────────────

class TestDocumentLoader:
    """Tests for the DocumentLoader class."""

    def setup_method(self):
        self.loader = DocumentLoader()

    def test_load_txt_file(self, sample_text_file: Path):
        """Test loading a plain text file."""
        doc = self.loader.load(sample_text_file)

        assert isinstance(doc, RawDocument)
        assert doc.file_name == "test_document.txt"
        assert doc.file_type == "txt"
        assert len(doc.content) > 0
        assert "Machine Learning" in doc.content

    def test_load_markdown_file(self, tmp_path: Path):
        """Test loading a markdown file."""
        md_file = tmp_path / "README.md"
        md_file.write_text("# Title\n\nSome content here.\n")

        doc = self.loader.load(md_file)

        assert doc.file_type == "md"
        assert "Title" in doc.content

    def test_load_nonexistent_file_raises(self):
        """Loading a missing file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            self.loader.load("/nonexistent/path/file.txt")

    def test_load_unsupported_extension_raises(self, tmp_path: Path):
        """Loading an unsupported file type should raise ValueError."""
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("col1,col2\n1,2\n")

        with pytest.raises(ValueError, match="Unsupported file type"):
            self.loader.load(csv_file)

    def test_metadata_populated(self, sample_text_file: Path):
        """Check that metadata is correctly populated after loading."""
        doc = self.loader.load(sample_text_file)

        assert "source" in doc.metadata
        assert doc.metadata["source"] == "test_document.txt"
        assert "file_type" in doc.metadata
        assert "loaded_at" in doc.metadata

    def test_load_many_skips_failures(self, sample_text_file: Path):
        """load_many should skip bad files and continue."""
        paths = [
            sample_text_file,
            "/nonexistent/file.txt",  # This should be skipped
        ]
        docs = self.loader.load_many(paths)

        # Only one doc should be loaded (bad path skipped)
        assert len(docs) == 1
        assert docs[0].file_name == "test_document.txt"


# ── DocumentChunker Tests ─────────────────────────────────────────────────────

class TestDocumentChunker:
    """Tests for the DocumentChunker class."""

    def setup_method(self):
        # Small chunk size for testing
        self.chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)

    def test_chunk_produces_chunks(self, sample_raw_document: RawDocument):
        """Chunking a document should produce at least one chunk."""
        chunks = self.chunker.chunk(sample_raw_document)

        assert len(chunks) > 0
        assert all(isinstance(c, DocumentChunk) for c in chunks)

    def test_chunk_ids_are_unique(self, sample_raw_document: RawDocument):
        """Every chunk must have a unique ID."""
        chunks = self.chunker.chunk(sample_raw_document)
        ids = [c.chunk_id for c in chunks]

        assert len(ids) == len(set(ids)), "Duplicate chunk IDs found"

    def test_chunk_metadata_includes_source(self, sample_raw_document: RawDocument):
        """Each chunk should carry source metadata."""
        chunks = self.chunker.chunk(sample_raw_document)

        for chunk in chunks:
            assert chunk.metadata.get("source") == "sample.txt"
            assert "chunk_index" in chunk.metadata
            assert "total_chunks" in chunk.metadata

    def test_chunk_indices_are_sequential(self, sample_raw_document: RawDocument):
        """Chunk indices should be sequential starting from 0."""
        chunks = self.chunker.chunk(sample_raw_document)
        indices = [c.chunk_index for c in chunks]

        assert indices == list(range(len(chunks)))

    def test_empty_document_returns_no_chunks(self):
        """An empty document should produce no chunks."""
        empty_doc = RawDocument(
            content="   ",
            file_name="empty.txt",
            file_path="/tmp/empty.txt",
            file_type="txt",
        )
        chunks = self.chunker.chunk(empty_doc)
        assert len(chunks) == 0

    def test_short_content_filtered(self):
        """Chunks shorter than 50 chars should be filtered out."""
        doc = RawDocument(
            content=(
                "This is a proper paragraph with enough content to be "
                "meaningful and useful for retrieval purposes.\n\nOk.\n\n"
                "Another proper paragraph with sufficient content to pass "
                "the minimum length filter we apply during chunking."
            ),
            file_name="test.txt",
            file_path="/tmp/test.txt",
            file_type="txt",
        )
        chunks = self.chunker.chunk(doc)

        # All chunks should be at least 50 chars
        assert all(len(c.content) >= 50 for c in chunks)

    def test_chunk_many(self, sample_raw_document: RawDocument):
        """chunk_many should process multiple docs and flatten results."""
        docs = [sample_raw_document, sample_raw_document]
        chunks = self.chunker.chunk_many(docs)

        assert len(chunks) > 0
        # Should have chunks from both documents
        assert len(chunks) >= 2


# ── IngestionPipeline Tests ───────────────────────────────────────────────────

class TestIngestionPipeline:
    """
    Integration tests for IngestionPipeline.
    We mock the VectorStore so tests don't need ChromaDB running.

    INTERVIEW: Why mock the vector store here?
    We're testing pipeline logic — load → chunk → store.
    We trust VectorStore works (tested separately).
    Mocking it keeps tests fast and isolated.
    """

    def setup_method(self):
        # Patch VectorStore so no real ChromaDB connection needed
        self.mock_vector_store = MagicMock()
        self.mock_vector_store.add_chunks.return_value = 5
        self.mock_vector_store.list_sources.return_value = ["doc.txt"]

    @patch("src.ingestion.pipeline.VectorStore")
    def test_ingest_txt_file_success(
        self, mock_vs_class: MagicMock, sample_text_file: Path
    ):
        """End-to-end ingestion of a text file should succeed."""
        mock_vs_class.return_value = self.mock_vector_store

        pipe = IngestionPipeline()
        result = pipe.ingest_file(sample_text_file)

        assert isinstance(result, IngestionResult)
        assert result.success is True
        assert result.chunks_stored > 0
        assert result.error == ""

    @patch("src.ingestion.pipeline.VectorStore")
    def test_ingest_nonexistent_file_returns_failure(
        self, mock_vs_class: MagicMock
    ):
        """Ingesting a missing file should return failure, not raise."""
        mock_vs_class.return_value = self.mock_vector_store

        pipe = IngestionPipeline()
        result = pipe.ingest_file("/nonexistent/path/file.txt")

        assert result.success is False
        assert result.chunks_stored == 0
        assert result.error != ""

    @patch("src.ingestion.pipeline.VectorStore")
    def test_ingest_many_returns_all_results(
        self, mock_vs_class: MagicMock, sample_text_file: Path
    ):
        """ingest_many should return one result per input file."""
        mock_vs_class.return_value = self.mock_vector_store

        pipe = IngestionPipeline()
        results = pipe.ingest_many([sample_text_file, sample_text_file])

        assert len(results) == 2
        assert all(isinstance(r, IngestionResult) for r in results)
