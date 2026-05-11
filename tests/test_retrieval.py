"""
test_retrieval.py — Unit tests for embeddings and vector store.

INTERVIEW TALKING POINT:
We mock the ChromaDB collection and embedding model here.
This lets us test the logic of our VectorStore class
(filtering, score conversion, metadata handling) without
needing actual embeddings or a running ChromaDB instance.

Key patterns:
- MagicMock for external dependencies
- patch() as context manager for temporary mocking
- assert_called_once_with() to verify exact call arguments
"""

import pytest
import src.retrieval.vector_store as _vs_module
from unittest.mock import MagicMock, patch

from src.ingestion.chunker import DocumentChunk
from src.retrieval.vector_store import VectorStore, RetrievedChunk


# ── Force ChromaDB backend for all VectorStore unit tests ─────────────────────
# The .env may have VECTOR_STORE_TYPE=pinecone, but unit tests must not make
# real cloud connections. We patch the module-level settings object so that
# _init_backend() picks _ChromaBackend, whose PersistentClient is then mocked
# in each individual test.

@pytest.fixture(autouse=True)
def _force_chroma_backend(monkeypatch):
    real = _vs_module.settings
    mock_settings = MagicMock()
    mock_settings.vector_store_type = "chroma"
    mock_settings.chroma_collection_name = real.chroma_collection_name
    mock_settings.chroma_persist_dir = real.chroma_persist_dir
    mock_settings.retrieval_score_threshold = 0.0   # accept all results in unit tests
    mock_settings.retrieval_top_k = real.retrieval_top_k
    mock_settings.embedding_model = real.embedding_model
    mock_settings.reranker_candidate_k = int(real.reranker_candidate_k)
    mock_settings.enable_hybrid_search = False       # dense-only; avoids real BM25 on-disk
    mock_settings.use_rrf = False
    mock_settings.rrf_k = 60
    mock_settings.hybrid_alpha = 0.5
    mock_settings.enable_incremental_ingestion = False
    monkeypatch.setattr(_vs_module, "settings", mock_settings)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_chunks() -> list[DocumentChunk]:
    """Create sample chunks for testing."""
    return [
        DocumentChunk(
            content="Machine learning is a subset of artificial intelligence.",
            chunk_index=0,
            total_chunks=3,
            source="ml_guide.pdf",
            file_type="pdf",
        ),
        DocumentChunk(
            content="Deep learning uses neural networks with many layers.",
            chunk_index=1,
            total_chunks=3,
            source="ml_guide.pdf",
            file_type="pdf",
        ),
        DocumentChunk(
            content="RAG combines retrieval with language model generation.",
            chunk_index=2,
            total_chunks=3,
            source="ml_guide.pdf",
            file_type="pdf",
        ),
    ]


@pytest.fixture
def mock_embedding_model():
    """Mock embedding model that returns fixed-size vectors."""
    mock = MagicMock()
    # Return a fake 384-dim embedding for any input
    mock.encode.return_value = [[0.1] * 384, [0.2] * 384, [0.3] * 384]
    mock.encode_single.return_value = [0.15] * 384
    mock.dimension = 384
    return mock


@pytest.fixture
def mock_chroma_collection():
    """Mock ChromaDB collection."""
    mock = MagicMock()
    mock.count.return_value = 3
    mock.query.return_value = {
        "documents": [[
            "Machine learning is a subset of artificial intelligence.",
            "Deep learning uses neural networks with many layers.",
        ]],
        "metadatas": [[
            {"source": "ml_guide.pdf", "chunk_index": 0, "total_chunks": 3,
             "file_type": "pdf", "chunk_id": "ml_guide_pdf_0"},
            {"source": "ml_guide.pdf", "chunk_index": 1, "total_chunks": 3,
             "file_type": "pdf", "chunk_id": "ml_guide_pdf_1"},
        ]],
        "distances": [[0.1, 0.3]],  # Cosine distances (0=identical)
    }
    mock.get.return_value = {
        "metadatas": [
            {"source": "ml_guide.pdf"},
            {"source": "ml_guide.pdf"},
            {"source": "ml_guide.pdf"},
        ]
    }
    return mock


# ── VectorStore Tests ─────────────────────────────────────────────────────────

class TestVectorStore:
    """Tests for the VectorStore class."""

    @patch("src.retrieval.vector_store.get_embedding_model")
    @patch("src.retrieval.vector_store.chromadb.PersistentClient")
    def test_add_chunks_calls_upsert(
        self,
        mock_chroma_client: MagicMock,
        mock_get_embedding: MagicMock,
        sample_chunks: list[DocumentChunk],
        mock_embedding_model: MagicMock,
        mock_chroma_collection: MagicMock,
    ):
        """add_chunks should embed texts and call collection.upsert()."""
        mock_get_embedding.return_value = mock_embedding_model
        mock_chroma_client.return_value.get_or_create_collection.return_value = (
            mock_chroma_collection
        )

        store = VectorStore()
        count = store.add_chunks(sample_chunks)

        assert count == len(sample_chunks)
        mock_chroma_collection.upsert.assert_called_once()

        # Verify upsert was called with the right number of items
        call_kwargs = mock_chroma_collection.upsert.call_args.kwargs
        assert len(call_kwargs["ids"]) == len(sample_chunks)
        assert len(call_kwargs["documents"]) == len(sample_chunks)

    @patch("src.retrieval.vector_store.get_embedding_model")
    @patch("src.retrieval.vector_store.chromadb.PersistentClient")
    def test_add_chunks_empty_list_returns_zero(
        self,
        mock_chroma_client: MagicMock,
        mock_get_embedding: MagicMock,
        mock_embedding_model: MagicMock,
        mock_chroma_collection: MagicMock,
    ):
        """Adding an empty list should return 0 without calling upsert."""
        mock_get_embedding.return_value = mock_embedding_model
        mock_chroma_client.return_value.get_or_create_collection.return_value = (
            mock_chroma_collection
        )

        store = VectorStore()
        count = store.add_chunks([])

        assert count == 0
        mock_chroma_collection.upsert.assert_not_called()

    @patch("src.retrieval.vector_store.get_embedding_model")
    @patch("src.retrieval.vector_store.chromadb.PersistentClient")
    def test_search_returns_retrieved_chunks(
        self,
        mock_chroma_client: MagicMock,
        mock_get_embedding: MagicMock,
        mock_embedding_model: MagicMock,
        mock_chroma_collection: MagicMock,
    ):
        """search() should return RetrievedChunk objects with scores."""
        mock_get_embedding.return_value = mock_embedding_model
        mock_chroma_client.return_value.get_or_create_collection.return_value = (
            mock_chroma_collection
        )

        store = VectorStore()
        results = store.search("what is machine learning?", top_k=2)

        assert len(results) > 0
        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert all(0 <= r.score <= 1 for r in results)
        assert all(r.source_name == "ml_guide.pdf" for r in results)

    @patch("src.retrieval.vector_store.get_embedding_model")
    @patch("src.retrieval.vector_store.chromadb.PersistentClient")
    def test_search_empty_store_returns_empty_list(
        self,
        mock_chroma_client: MagicMock,
        mock_get_embedding: MagicMock,
        mock_embedding_model: MagicMock,
        mock_chroma_collection: MagicMock,
    ):
        """Searching an empty vector store should return empty list."""
        mock_get_embedding.return_value = mock_embedding_model
        mock_chroma_collection.count.return_value = 0
        mock_chroma_client.return_value.get_or_create_collection.return_value = (
            mock_chroma_collection
        )

        store = VectorStore()
        results = store.search("any query")

        assert results == []

    @patch("src.retrieval.vector_store.get_embedding_model")
    @patch("src.retrieval.vector_store.chromadb.PersistentClient")
    def test_score_conversion_is_correct(
        self,
        mock_chroma_client: MagicMock,
        mock_get_embedding: MagicMock,
        mock_embedding_model: MagicMock,
        mock_chroma_collection: MagicMock,
    ):
        """
        Cosine distance of 0.0 should convert to similarity of 1.0.
        Cosine distance of 2.0 should convert to similarity of 0.0.
        Formula: similarity = 1 - (distance / 2)

        INTERVIEW: Why this formula?
        ChromaDB's cosine space returns distance in [0, 2]:
        0 = identical vectors, 2 = opposite vectors.
        Dividing by 2 normalizes to [0, 1], then 1-x flips to similarity.
        """
        mock_get_embedding.return_value = mock_embedding_model
        mock_chroma_collection.query.return_value = {
            "documents": [["identical content"]],
            "metadatas": [[{"source": "test.pdf", "chunk_index": 0,
                           "total_chunks": 1, "file_type": "pdf",
                           "chunk_id": "test_pdf_chunk_0000"}]],
            "distances": [[0.0]],  # Perfect match
        }
        mock_chroma_client.return_value.get_or_create_collection.return_value = (
            mock_chroma_collection
        )

        store = VectorStore()
        results = store.search("test query")

        assert len(results) == 1
        # alpha_merge(alpha=0.5): 0.5 * dense(1.0) + 0.5 * bm25(0.0) = 0.5
        assert results[0].score == 0.5

    @patch("src.retrieval.vector_store.get_embedding_model")
    @patch("src.retrieval.vector_store.chromadb.PersistentClient")
    def test_low_score_chunks_filtered(
        self,
        mock_chroma_client: MagicMock,
        mock_get_embedding: MagicMock,
        mock_embedding_model: MagicMock,
        mock_chroma_collection: MagicMock,
    ):
        """
        Chunks with similarity below the threshold should be filtered out.
        Default threshold is 0.3. Distance of 1.8 → similarity = 0.1 (filtered).
        """
        mock_get_embedding.return_value = mock_embedding_model
        mock_chroma_collection.query.return_value = {
            "documents": [["barely related content"]],
            "metadatas": [[{"source": "test.pdf", "chunk_index": 0,
                           "total_chunks": 1, "file_type": "pdf"}]],
            "distances": [[1.8]],  # Very distant → similarity = 0.1
        }
        mock_chroma_client.return_value.get_or_create_collection.return_value = (
            mock_chroma_collection
        )

        store = VectorStore()
        results = store.search("unrelated query")

        # Score = 1 - (1.8/2) = 0.1, below threshold of 0.3 → filtered
        assert results == []

    @patch("src.retrieval.vector_store.get_embedding_model")
    @patch("src.retrieval.vector_store.chromadb.PersistentClient")
    def test_list_sources_deduplicates(
        self,
        mock_chroma_client: MagicMock,
        mock_get_embedding: MagicMock,
        mock_embedding_model: MagicMock,
        mock_chroma_collection: MagicMock,
    ):
        """list_sources should return unique, sorted source names."""
        mock_get_embedding.return_value = mock_embedding_model
        mock_chroma_collection.get.return_value = {
            "metadatas": [
                {"source": "doc_b.pdf"},
                {"source": "doc_a.txt"},
                {"source": "doc_b.pdf"},  # Duplicate
                {"source": "doc_a.txt"},  # Duplicate
            ]
        }
        mock_chroma_client.return_value.get_or_create_collection.return_value = (
            mock_chroma_collection
        )

        store = VectorStore()
        sources = store.list_sources()

        assert sources == ["doc_a.txt", "doc_b.pdf"]  # Sorted, deduplicated


# ── DocumentChunk ID Tests ────────────────────────────────────────────────────

class TestDocumentChunkID:
    """Test chunk ID generation."""

    def test_chunk_id_is_deterministic(self):
        """Same source + index should always produce the same ID."""
        chunk1 = DocumentChunk(
            content="Some content",
            chunk_index=0,
            total_chunks=5,
            source="report.pdf",
            file_type="pdf",
        )
        chunk2 = DocumentChunk(
            content="Different content",
            chunk_index=0,
            total_chunks=5,
            source="report.pdf",
            file_type="pdf",
        )
        # ID is based on source + index, not content
        assert chunk1.chunk_id == chunk2.chunk_id

    def test_chunk_id_differs_across_indices(self):
        """Different indices from same source should produce different IDs."""
        chunk_0 = DocumentChunk(
            content="Content", chunk_index=0, total_chunks=2,
            source="doc.pdf", file_type="pdf"
        )
        chunk_1 = DocumentChunk(
            content="Content", chunk_index=1, total_chunks=2,
            source="doc.pdf", file_type="pdf"
        )
        assert chunk_0.chunk_id != chunk_1.chunk_id

    def test_chunk_id_has_no_special_chars(self):
        """Chunk IDs should be safe for use as ChromaDB document IDs."""
        import re
        chunk = DocumentChunk(
            content="Content",
            chunk_index=0,
            total_chunks=1,
            source="my document (v2).pdf",
            file_type="pdf",
        )
        # Should only contain alphanumerics, underscores, hyphens
        assert re.match(r"^[a-zA-Z0-9_\-]+$", chunk.chunk_id)
