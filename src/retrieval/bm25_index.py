"""
bm25_index.py — Persistent BM25 keyword index for hybrid search.

Why BM25 alongside dense vectors?
Dense (BGE-M3) retrieval misses exact-match queries: product codes like
"INV-2024-0087", proper names like "Rajesh Krishnamurthy", or specific
figures like "₹42,50,000". These tokens score well in BM25 because BM25
rewards rare, exact token overlap — but score poorly in semantic space
because the embedding captures meaning, not lexical identity.

Hybrid search (alpha × dense_score + (1-alpha) × bm25_score) combines:
  - Dense: finds semantically similar content even if phrased differently
  - BM25: finds exact keyword matches even if semantically distant

Persistence:
The corpus (tokenised texts) and chunk IDs are pickled to disk so the
index survives process restarts. The BM25Okapi object itself is rebuilt
from the corpus in memory on each load (it is not picklable directly).
"""

import pickle
import re
from pathlib import Path
from typing import Optional

from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


def _tokenize(text: str) -> list[str]:
    """
    Lowercase word tokeniser.
    Keeps alphanumeric tokens + preserves numbers with punctuation
    (e.g. "₹42,50,000" → ["42", "50", "000"], "INV-2024" → ["INV", "2024"]).
    """
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class BM25Index:
    """
    Persistent BM25 index over document chunks.

    Usage in hybrid search:
      1. Call add(chunk_id, text) for every stored chunk.
      2. Call save() after bulk additions.
      3. Call search(query, top_k) at retrieval time — returns
         (chunk_id, normalised_score) pairs sorted descending.
      4. Caller merges with dense scores using hybrid_alpha.
    """

    def __init__(self) -> None:
        self._corpus: list[list[str]] = []    # tokenised texts
        self._chunk_ids: list[str] = []        # parallel list of chunk IDs
        self._bm25 = None                      # BM25Okapi; rebuilt lazily
        self._path: Path = settings.bm25_index_path
        self._load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self._path.exists():
            logger.info("BM25 index not found — starting empty")
            return
        try:
            with open(self._path, "rb") as f:
                data = pickle.load(f)
            self._corpus = data["corpus"]
            self._chunk_ids = data["chunk_ids"]
            self._bm25 = None  # rebuilt on first search
            logger.info(
                f"BM25 index loaded: {len(self._chunk_ids)} chunks "
                f"from {self._path}"
            )
        except Exception as e:
            logger.warning(f"BM25 index load failed ({e}) — starting empty")
            self._corpus = []
            self._chunk_ids = []

    def save(self) -> None:
        """Persist corpus and chunk IDs to disk."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "wb") as f:
                pickle.dump(
                    {"corpus": self._corpus, "chunk_ids": self._chunk_ids}, f
                )
            logger.debug(f"BM25 index saved: {len(self._chunk_ids)} chunks")
        except Exception as e:
            logger.warning(f"BM25 index save failed: {e}")

    # ── Mutation ──────────────────────────────────────────────────────────────

    def add(self, chunk_id: str, text: str) -> None:
        """Add one chunk. Call save() after a batch of adds."""
        if chunk_id in self._chunk_ids:
            # Upsert: update existing entry in place
            idx = self._chunk_ids.index(chunk_id)
            self._corpus[idx] = _tokenize(text)
        else:
            self._corpus.append(_tokenize(text))
            self._chunk_ids.append(chunk_id)
        self._bm25 = None  # invalidate cached BM25 object

    def add_many(self, chunk_ids: list[str], texts: list[str]) -> None:
        """Bulk add. More efficient than calling add() in a loop."""
        for cid, text in zip(chunk_ids, texts):
            self.add(cid, text)

    def delete_by_source(self, source_name: str, chunk_ids: list[str]) -> None:
        """Remove all chunks belonging to a source document."""
        ids_to_remove = set(chunk_ids)
        keep = [
            (cid, tok)
            for cid, tok in zip(self._chunk_ids, self._corpus)
            if cid not in ids_to_remove
        ]
        if keep:
            self._chunk_ids, self._corpus = map(list, zip(*keep))
        else:
            self._chunk_ids, self._corpus = [], []
        self._bm25 = None

    # ── Search ────────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """
        Return up to top_k (chunk_id, normalised_score) pairs.

        Scores are normalised to [0, 1] by dividing by the maximum score
        in the result set. This puts BM25 scores in the same range as
        cosine similarity scores so they can be blended with alpha weighting.
        """
        if not self._corpus:
            return []

        if self._bm25 is None:
            self._bm25 = self._build()
            if self._bm25 is None:
                return []

        tokens = _tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)

        # Pair each score with its chunk_id and sort descending
        indexed = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        # Normalise: divide by max score so output is in [0, 1]
        max_score = indexed[0][1] if indexed else 1.0
        if max_score == 0:
            return []

        return [
            (self._chunk_ids[i], float(s) / max_score)
            for i, s in indexed
            if s > 0
        ]

    def __len__(self) -> int:
        return len(self._chunk_ids)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _build(self) -> Optional[object]:
        try:
            from rank_bm25 import BM25Okapi
            bm25 = BM25Okapi(self._corpus)
            logger.debug(
                f"BM25Okapi built from {len(self._corpus)} documents"
            )
            return bm25
        except ImportError:
            logger.warning(
                "rank-bm25 not installed — hybrid search disabled. "
                "Run: pip install rank-bm25"
            )
            return None
        except Exception as e:
            logger.warning(f"BM25 build failed: {e}")
            return None
