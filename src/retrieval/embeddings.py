"""
embeddings.py — Embedding model abstraction layer.

Model comparison:
  all-MiniLM-L6-v2  → 384 dims, English only,  ~80MB,  fast CPU inference
  BAAI/bge-m3       → 1024 dims, 100+ languages, ~570MB, slower but far better
    - Supports all Indian scripts: Devanagari, Tamil, Telugu, Malayalam,
      Kannada, Bengali, Gurmukhi, Odia, Gujarati, Marathi
    - State-of-the-art on MTEB multilingual retrieval benchmarks
    - Must use normalize_embeddings=True (model trained with cosine loss)

Improvements in this version:
  GPU auto-detection  — EMBEDDING_DEVICE=auto selects CUDA > MPS > CPU.
  Batch auto-tuning   — EMBEDDING_BATCH_SIZE=0 picks 64 on GPU, 16 on CPU.
  Embedding cache     — SQLite maps content_hash → embedding; skips
                        re-embedding identical chunks on re-ingest.
  fp16 quantization   — USE_FP16_EMBEDDINGS=true halves stored vector size
                        with negligible cosine similarity loss.
"""

import hashlib
import pickle
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Optional

from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

MODEL_DIMENSIONS: dict[str, int] = {
    "BAAI/bge-m3": 1024,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
}

# ── Device resolution ─────────────────────────────────────────────────────────

def _resolve_device(requested: str) -> str:
    """
    Resolve "auto" to the best available device.
    Priority: CUDA > MPS (Apple Silicon) > CPU.
    Any explicit value ("cpu", "cuda", "mps") is returned unchanged.
    """
    if requested != "auto":
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            logger.info("GPU detected — using CUDA for embeddings")
            return "cuda"
        if torch.backends.mps.is_available():
            logger.info("Apple Silicon GPU detected — using MPS for embeddings")
            return "mps"
    except ImportError:
        pass
    logger.info("No GPU detected — using CPU for embeddings")
    return "cpu"


def _resolve_batch_size(requested: int, device: str) -> int:
    """
    Resolve batch size 0 (auto) to a device-appropriate default.
    GPU can process larger batches without OOM risk.
    Any explicit non-zero value is returned unchanged.
    """
    if requested != 0:
        return requested
    if device in ("cuda", "mps"):
        return 64
    return 16


# ── Embedding cache ───────────────────────────────────────────────────────────

class _EmbeddingCache:
    """
    SQLite-backed cache: SHA-256(text) → embedding vector.

    Why SQLite and not a plain dict?
    The cache persists across process restarts. On re-ingest of a large
    document where 80% of chunks are unchanged, those 80% skip the model
    entirely — critical when BGE-M3 takes ~500ms per batch on CPU.

    Schema: one row per unique text, keyed by its SHA-256 hash.
    Embeddings are stored as pickled Python lists (float32 or float16).
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._conn: Optional[sqlite3.Connection] = None

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS embeddings "
                "(content_hash TEXT PRIMARY KEY, embedding BLOB)"
            )
            self._conn.commit()
        return self._conn

    def get_many(self, hashes: list[str]) -> dict[str, list[float]]:
        """Return {hash: embedding} for all hashes that are in the cache."""
        if not hashes:
            return {}
        conn = self._get_conn()
        placeholders = ",".join("?" * len(hashes))
        rows = conn.execute(
            f"SELECT content_hash, embedding FROM embeddings "
            f"WHERE content_hash IN ({placeholders})",
            hashes,
        ).fetchall()
        return {row[0]: pickle.loads(row[1]) for row in rows}

    def set_many(self, entries: dict[str, list[float]]) -> None:
        """Persist {hash: embedding} entries."""
        if not entries:
            return
        conn = self._get_conn()
        conn.executemany(
            "INSERT OR REPLACE INTO embeddings (content_hash, embedding) "
            "VALUES (?, ?)",
            [(h, pickle.dumps(emb)) for h, emb in entries.items()],
        )
        conn.commit()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None


# ── Embedding model ───────────────────────────────────────────────────────────

class EmbeddingModel:
    """
    Thin wrapper around a sentence-transformers model.

    Responsibilities:
      - Lazy model loading (BGE-M3 is ~570MB; load only when first needed)
      - Device and batch-size auto-resolution
      - fp16 quantization of output vectors (optional)
      - Embedding cache check before calling the model
    """

    def __init__(self) -> None:
        self._model = None
        self.model_name = settings.embedding_model
        self.device = _resolve_device(settings.embedding_device)
        self._raw_batch_size = settings.embedding_batch_size
        # batch_size is finalised after device is known
        self.batch_size = _resolve_batch_size(self._raw_batch_size, self.device)
        self._cache = (
            _EmbeddingCache(settings.embedding_cache_path)
            if settings.enable_embedding_cache
            else None
        )
        logger.info(
            f"EmbeddingModel configured: {self.model_name} "
            f"on {self.device} (batch_size={self.batch_size}, "
            f"fp16={settings.use_fp16_embeddings}, "
            f"cache={'on' if self._cache else 'off'})"
        )

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        if self._model is not None:
            return
        logger.info(f"Loading embedding model: {self.model_name} ...")
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(
                f"Embedding model loaded — dimension: {self.dimension}, "
                f"device: {self.device}"
            )
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )

    # ── Public interface ──────────────────────────────────────────────────────

    def encode(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts, checking the cache first.

        Flow:
          1. Hash each text with SHA-256 (same as content_hash in DocumentChunk).
          2. Fetch all cached hits in one SQL query.
          3. Embed only the uncached texts (potentially none on re-ingest).
          4. Store new embeddings in cache.
          5. Apply fp16 quantization if configured.
        """
        self._load_model()
        if not texts:
            return []

        if self._cache is None:
            return self._encode_raw(texts)

        hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        cached = self._cache.get_many(hashes)

        result: list[Optional[list[float]]] = [None] * len(texts)
        uncached_indices: list[int] = []

        for i, h in enumerate(hashes):
            if h in cached:
                result[i] = cached[h]
            else:
                uncached_indices.append(i)

        if uncached_indices:
            new_embeddings = self._encode_raw(
                [texts[i] for i in uncached_indices]
            )
            new_cache_entries: dict[str, list[float]] = {}
            for j, i in enumerate(uncached_indices):
                result[i] = new_embeddings[j]
                new_cache_entries[hashes[i]] = new_embeddings[j]
            self._cache.set_many(new_cache_entries)

        logger.debug(
            f"encode(): {len(texts)} texts — "
            f"{len(texts) - len(uncached_indices)} cached, "
            f"{len(uncached_indices)} computed"
        )
        return result  # type: ignore[return-value]

    def encode_single(self, text: str) -> list[float]:
        """Embed a single query string at retrieval time."""
        return self.encode([text])[0]

    @property
    def dimension(self) -> int:
        self._load_model()
        return self._model.get_sentence_embedding_dimension()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _encode_raw(self, texts: list[str]) -> list[list[float]]:
        """
        Call the model directly — no cache, no dedup.
        Applies fp16 quantization when USE_FP16_EMBEDDINGS=true.
        """
        import numpy as np
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        if settings.use_fp16_embeddings:
            embeddings = embeddings.astype(np.float16)
        return embeddings.tolist()


@lru_cache(maxsize=1)
def get_embedding_model() -> EmbeddingModel:
    """
    Singleton factory — one EmbeddingModel instance for the entire process.
    BGE-M3 is ~570MB; multiple instances would duplicate RAM usage.
    """
    return EmbeddingModel()
