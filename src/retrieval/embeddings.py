"""
embeddings.py — Embedding model abstraction layer.

Model comparison:
  all-MiniLM-L6-v2  → 384 dims, English only,  ~80MB,  fast CPU inference
  BAAI/bge-m3       → 1024 dims, 100+ languages, ~570MB, slower but far better
    - Supports all Indian scripts: Devanagari, Tamil, Telugu, Malayalam,
      Kannada, Bengali, Gurmukhi, Odia, Gujarati, Marathi
    - State-of-the-art on MTEB multilingual retrieval benchmarks
    - Must use normalize_embeddings=True (model trained with cosine loss)
    - Smaller batch size (16) recommended on CPU to avoid OOM

The VectorStore never imports this directly — it calls get_embedding_model()
so the backend can be swapped without touching retrieval code.

What is an embedding?
A dense vector in high-dimensional space where semantically similar text
lands close together (cosine similarity). We embed both documents at
ingestion time and the query at retrieval time, then find document chunks
nearest to the query vector using approximate nearest-neighbour search.
"""

from functools import lru_cache

from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Dimension produced by each supported model.
# Used by vector_store.py to validate index compatibility.
MODEL_DIMENSIONS: dict[str, int] = {
    "BAAI/bge-m3": 1024,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
}


class EmbeddingModel:
    """
    Thin wrapper around a sentence-transformers model.
    Exposes encode() and encode_single() so callers never touch
    the underlying SentenceTransformer directly.

    Why not use LangChain embedding wrappers?
    Our wrapper keeps the retrieval layer free of LangChain dependencies,
    making it easier to unit-test (mock this class) and to add async
    support later without refactoring LangChain internals.
    """

    def __init__(self) -> None:
        self._model = None          # Lazy — only loaded on first encode() call
        self.model_name = settings.embedding_model
        self.device = settings.embedding_device
        self.batch_size = settings.embedding_batch_size
        logger.info(
            f"EmbeddingModel configured: {self.model_name} "
            f"on {self.device} (batch_size={self.batch_size})"
        )

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        """
        Lazy-load the SentenceTransformer on first use.

        Why lazy?
        BGE-M3 is ~570MB. Loading at import time would add 5-10s to every
        cold start, including health-check requests that never touch embeddings.
        Lazy loading means the model only hits RAM when the first document
        is ingested or the first query arrives.
        """
        if self._model is not None:
            return

        logger.info(f"Loading embedding model: {self.model_name} ...")
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )
            logger.info(
                f"Embedding model loaded — dimension: {self.dimension}"
            )
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )

    # ── Public interface ──────────────────────────────────────────────────────

    def encode(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts and return one float vector per text.

        Why batch encoding?
        The model has fixed per-batch overhead regardless of batch size.
        Encoding 512 chunks in batches of 16 is ~32x faster than encoding
        one at a time. Always batch at ingestion time.

        Why normalize_embeddings=True?
        BGE-M3 is trained with cosine similarity loss. L2-normalised vectors
        make cosine similarity equivalent to dot product, which is what
        Pinecone and ChromaDB optimise for internally.
        """
        self._load_model()
        if not texts:
            return []

        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def encode_single(self, text: str) -> list[float]:
        """
        Embed a single query string at retrieval time.
        Convenience wrapper around encode() — same normalisation applies.
        """
        return self.encode([text])[0]

    @property
    def dimension(self) -> int:
        """
        Return the vector dimension produced by the loaded model.

        Why expose this?
        Pinecone indexes are created with a fixed dimension. If someone
        switches EMBEDDING_MODEL in .env without recreating the index,
        the mismatch will cause upsert failures. Callers can read this
        property and compare against MODEL_DIMENSIONS to detect the error
        early with a helpful message instead of a cryptic Pinecone 400.
        """
        self._load_model()
        return self._model.get_sentence_embedding_dimension()


@lru_cache(maxsize=1)
def get_embedding_model() -> EmbeddingModel:
    """
    Singleton factory — one EmbeddingModel instance for the entire process.

    Why singleton?
    BGE-M3 occupies ~570MB of RAM. Multiple instances = multiple copies.
    The model is stateless between calls so sharing across threads is safe.
    lru_cache is cleared automatically when the process restarts (uvicorn
    --reload spawns a fresh subprocess, so no stale cache across deploys).
    """
    return EmbeddingModel()
