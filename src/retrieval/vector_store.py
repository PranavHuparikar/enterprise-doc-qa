"""
vector_store.py — Vector database abstraction layer.

Supports two backends, selected by VECTOR_STORE_TYPE in .env:

  "pinecone" (default, production)
    - Managed cloud service, free tier available at app.pinecone.io
    - Serverless: no infra to manage, auto-scales
    - Index must be pre-created with dimension=1024, metric=cosine
    - Upsert by chunk_id → idempotent re-ingestion, no duplicates

  "chroma" (local dev / offline fallback)
    - Runs in-process, persists to disk, zero infra
    - Apache 2.0 license — safe for commercial use
    - Uses HNSW internally: O(log n) ANN search

Phase D additions:
  Hybrid search    — BM25 keyword score + dense vector score blended with
                     alpha weighting. Catches exact-match misses (IDs, names,
                     figures) that dense-only search scores poorly.
  Metadata filter  — Caller passes a filter dict (MongoDB-style) to narrow
                     the search space before ANN runs.
  Parent retrieval — When parent-child chunking is active, the retrieved
                     content returned to the LLM is metadata["parent_content"]
                     rather than the small child text that was embedded.

Phase E additions:
  RRF hybrid merge     — Reciprocal Rank Fusion replaces alpha-blend when
                         use_rrf=True. score(d) = Σ 1/(k + rank(d)), k=60.
                         More robust than linear blending: rank position
                         matters, not raw score magnitudes.
  Incremental ingestion — Before embedding, filter out chunks whose chunk_id
                         already exists in the vector store. Only net-new chunks
                         are embedded and upserted. Dramatically speeds up
                         re-ingest of lightly-changed documents.
"""

import chromadb
from dataclasses import dataclass
from typing import Optional

from src.ingestion.chunker import DocumentChunk
from src.retrieval.embeddings import get_embedding_model, MODEL_DIMENSIONS
from src.retrieval.bm25_index import BM25Index
from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


# ── Shared result type ────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """
    A chunk returned from vector search, enriched with its similarity score.

    content: what is sent to the LLM — parent_content when parent-child
             chunking is active, child content otherwise.
    source_name: filename or URL of the originating document.
    child_content: the small embedded text (always present for reference).
    """
    content: str
    source_name: str
    chunk_index: int
    score: float
    metadata: dict
    child_content: str = ""   # the embedded child text (equals content when flat)


# ── VectorStore facade ────────────────────────────────────────────────────────

class VectorStore:
    """
    Backend-agnostic vector store with hybrid search.

    Public interface:
      add_chunks(chunks)           — embed + upsert chunks
      search(query, ...)           — hybrid retrieval
      list_sources()               — unique source names
      delete_by_source(name)       — remove a document
      get_stats()                  — index statistics
    """

    def __init__(self) -> None:
        self.embedding_model = get_embedding_model()
        self._backend = self._init_backend()
        self._bm25 = BM25Index() if settings.enable_hybrid_search else None
        logger.info(
            f"VectorStore ready — backend: {settings.vector_store_type}, "
            f"hybrid={'on' if self._bm25 is not None else 'off'}"
        )

    def _init_backend(self):
        vst = settings.vector_store_type.lower()
        if vst == "pinecone":
            return _PineconeBackend()
        elif vst == "chroma":
            return _ChromaBackend()
        else:
            raise ValueError(
                f"Unknown VECTOR_STORE_TYPE '{vst}'. "
                "Choose 'pinecone' or 'chroma'."
            )

    # ── Public API ────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """
        Embed and upsert chunks into the vector store and BM25 index.

        When enable_incremental_ingestion=True, existing chunk_ids are fetched
        from the backend and skipped — only net-new chunks are embedded.
        The embedding model checks its cache first (SHA-256 → SQLite) so
        identical content also skips the model even when not incremental.
        """
        if not chunks:
            return 0

        # ── Incremental filter: skip chunks already in the store ──────────
        if settings.enable_incremental_ingestion:
            chunks = self._filter_new_chunks(chunks)
            if not chunks:
                logger.info("Incremental ingestion: all chunks already exist — skipping")
                return 0

        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_model.encode(texts)
        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        self._backend.upsert(
            ids=ids, embeddings=embeddings, texts=texts, metadatas=metadatas
        )

        if self._bm25 is not None:
            self._bm25.add_many(ids, texts)
            self._bm25.save()

        logger.info("Upserted %d chunks → %s", len(chunks), settings.vector_store_type)
        return len(chunks)

    def _filter_new_chunks(self, chunks: list[DocumentChunk]) -> list[DocumentChunk]:
        """Return only chunks whose chunk_id is NOT already in the vector store."""
        try:
            existing_ids = set(self._backend.get_existing_ids(
                [c.chunk_id for c in chunks]
            ))
            new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
            skipped = len(chunks) - len(new_chunks)
            if skipped:
                logger.info(
                    "Incremental ingestion: skipping %d/%d already-ingested chunks",
                    skipped, len(chunks),
                )
            return new_chunks
        except NotImplementedError:
            logger.debug("Backend does not support get_existing_ids; skipping incremental filter")
            return chunks

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        source_filter: Optional[str] = None,
        metadata_filter: Optional[dict] = None,
    ) -> list[RetrievedChunk]:
        """
        Retrieve relevant chunks using hybrid search (BM25 + dense).

        Args:
            query:           Natural language question.
            top_k:           Final number of results after merging / filtering.
            source_filter:   Shorthand to restrict to one source document.
                             Equivalent to metadata_filter={"source": name}.
            metadata_filter: MongoDB-style filter dict applied before ANN.
                             Examples:
                               {"file_type": "pdf"}
                               {"section": "Revenue Analysis"}
                               {"page_number": {"$gte": 5, "$lte": 10}}
                             NOTE: this restricts what the vector store searches,
                             not the semantic content of the query. Use it only
                             when you already know which structural scope to search.

        Hybrid merge formula:
            final_score = alpha × dense_score + (1-alpha) × bm25_score
            alpha=1.0 → pure dense; alpha=0.0 → pure BM25.
        """
        k = top_k or settings.retrieval_top_k
        # Fetch more candidates than needed so hybrid re-ranking has headroom
        candidate_k = max(k * 4, settings.reranker_candidate_k)

        # Build combined filter
        combined_filter = self._build_filter(source_filter, metadata_filter)

        query_embedding = self.embedding_model.encode_single(query)

        # ── Dense + BM25 retrieval in parallel ───────────────────────────────
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _dense():
            return self._backend.query(
                query_embedding=query_embedding,
                top_k=candidate_k,
                filter_dict=combined_filter,
            )

        def _bm25():
            if self._bm25 is not None and len(self._bm25) > 0:
                return self._bm25.search(query, top_k=candidate_k)
            return []

        with ThreadPoolExecutor(max_workers=2) as ex:
            f_dense = ex.submit(_dense)
            f_bm25 = ex.submit(_bm25)
            raw = f_dense.result()
            bm25_results = f_bm25.result()

        # raw: list of (text, meta, dense_score)
        dense_map: dict[str, tuple[str, dict, float]] = {}
        for text, meta, score in raw:
            cid = meta.get("chunk_id", "")
            if cid:
                dense_map[cid] = (text, meta, score)

        # ── BM25 results ──────────────────────────────────────────────────────
        bm25_map: dict[str, float] = {cid: score for cid, score in bm25_results}

        # ── Score merging ─────────────────────────────────────────────────────
        if settings.use_rrf and self._bm25 is not None:
            scored = self._rrf_merge(dense_map, bm25_map, candidate_k)
        else:
            scored = self._alpha_merge(dense_map, bm25_map, candidate_k)

        # ── Build results ─────────────────────────────────────────────────────
        retrieved = []
        for final_score, cid in scored:
            if cid not in dense_map:
                continue  # BM25-only hit with no metadata — skip
            text, meta, dense_score = dense_map[cid]

            # Always threshold against dense cosine similarity — hybrid/RRF
            # scores use different scales (RRF tops at ~0.016, alpha-blend
            # halves scores when BM25 is empty) and are incompatible with a
            # cosine-space threshold. Use merged score only for ranking.
            if dense_score < settings.retrieval_score_threshold:
                logger.debug(
                    "Chunk filtered — dense_score %.3f < threshold %.2f",
                    dense_score, settings.retrieval_score_threshold,
                )
                continue

            # Parent-child: return parent text to LLM when available
            parent = meta.get("parent_content", "")
            display_content = parent if parent else text

            retrieved.append(RetrievedChunk(
                content=display_content,
                source_name=meta.get("source", "unknown"),
                chunk_index=meta.get("chunk_index", 0),
                score=round(final_score, 4),
                metadata=meta,
                child_content=text,
            ))

        final_results = retrieved[:k]
        logger.info(
            f"Query '{query[:60]}' → {len(final_results)} chunks "
            f"(dense={len(dense_map)}, bm25={len(bm25_map)})"
        )
        return final_results

    def list_sources(self) -> list[str]:
        return self._backend.list_sources()

    def delete_by_source(self, source_name: str) -> bool:
        try:
            # Get chunk IDs belonging to this source before deleting
            chunk_ids = self._backend.get_chunk_ids_by_source(source_name)
            self._backend.delete_by_source(source_name)
            if self._bm25 is not None and chunk_ids:
                self._bm25.delete_by_source(source_name, chunk_ids)
                self._bm25.save()
            logger.info(f"Deleted chunks for source: {source_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete source '{source_name}': {e}")
            return False

    def get_stats(self) -> dict:
        stats = self._backend.get_stats()
        if self._bm25 is not None:
            stats["bm25_index_size"] = len(self._bm25)
        return stats

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _build_filter(
        source_filter: Optional[str],
        metadata_filter: Optional[dict],
    ) -> Optional[dict]:
        """Merge source_filter shorthand into metadata_filter dict."""
        combined = dict(metadata_filter) if metadata_filter else {}
        if source_filter:
            combined["source"] = source_filter
        return combined if combined else None

    @staticmethod
    def _alpha_merge(
        dense_map: dict[str, tuple[str, dict, float]],
        bm25_map: dict[str, float],
        candidate_k: int,
    ) -> list[tuple[float, str]]:
        """Linear alpha-blend hybrid merge (Phase D approach)."""
        alpha = settings.hybrid_alpha
        all_ids = set(dense_map) | set(bm25_map)
        scored = []
        for cid in all_ids:
            d = dense_map.get(cid, (None, None, 0.0))[2]
            b = bm25_map.get(cid, 0.0)
            scored.append((alpha * d + (1.0 - alpha) * b, cid))
        scored.sort(reverse=True)
        return scored[:candidate_k]

    @staticmethod
    def _rrf_merge(
        dense_map: dict[str, tuple[str, dict, float]],
        bm25_map: dict[str, float],
        candidate_k: int,
    ) -> list[tuple[float, str]]:
        """
        Reciprocal Rank Fusion (Cormack 2009).

        score(d) = Σ 1 / (k + rank(d))   where k=60 (standard constant).

        Why RRF over alpha-blend?
        Alpha-blend relies on comparable score scales between dense and BM25.
        RRF only uses rank positions — immune to scale differences.
        A chunk ranked #1 by dense and #5 by BM25 gets a high fusion score
        regardless of whether the raw scores were 0.95 or 1500.
        """
        k = settings.rrf_k

        # Build rank lists (lower rank index = better)
        dense_ranked = sorted(dense_map, key=lambda cid: dense_map[cid][2], reverse=True)
        bm25_ranked = sorted(bm25_map, key=lambda cid: bm25_map[cid], reverse=True)

        dense_rank = {cid: r for r, cid in enumerate(dense_ranked)}
        bm25_rank = {cid: r for r, cid in enumerate(bm25_ranked)}

        all_ids = set(dense_map) | set(bm25_map)
        scored = []
        for cid in all_ids:
            rrf_score = 0.0
            if cid in dense_rank:
                rrf_score += 1.0 / (k + dense_rank[cid])
            if cid in bm25_rank:
                rrf_score += 1.0 / (k + bm25_rank[cid])
            scored.append((rrf_score, cid))

        scored.sort(reverse=True)
        return scored[:candidate_k]


# ── Pinecone backend ──────────────────────────────────────────────────────────

class _PineconeBackend:
    """
    Pinecone serverless vector store backend.

    Pre-requisite: create an index with dimension=1024, metric=cosine.

    Vector quantization note:
    Pinecone supports server-side int8 quantization, configured at index
    creation time (not via the API). To enable it, create your index with
    `vector_type="dense"` and `metric="dotproduct"` plus int8 quantization
    in the Pinecone console. No code change required — the client is unaware.
    """

    def __init__(self) -> None:
        self._index = None
        logger.info(
            f"PineconeBackend configured — index: {settings.pinecone_index_name}"
        )

    def _get_index(self):
        if self._index is not None:
            return self._index

        if not settings.pinecone_api_key:
            raise ValueError(
                "PINECONE_API_KEY is not set. "
                "Add it to .env or switch VECTOR_STORE_TYPE=chroma."
            )

        try:
            from pinecone import Pinecone
        except ImportError:
            raise ImportError(
                "pinecone-client not installed. "
                "Run: pip install pinecone-client"
            )

        pc = Pinecone(api_key=settings.pinecone_api_key)
        self._index = pc.Index(settings.pinecone_index_name)

        stats = self._index.describe_index_stats()
        index_dim = stats.dimension if hasattr(stats, "dimension") else stats.get("dimension", None)
        expected_dim = MODEL_DIMENSIONS.get(settings.embedding_model)
        if index_dim and expected_dim and index_dim != expected_dim:
            raise ValueError(
                f"Pinecone index dimension ({index_dim}) does not match "
                f"embedding model '{settings.embedding_model}' "
                f"dimension ({expected_dim}). "
                "Recreate the index or change EMBEDDING_MODEL in .env."
            )

        logger.info(
            f"Connected to Pinecone index '{settings.pinecone_index_name}' "
            f"(dimension={index_dim})"
        )
        return self._index

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict],
    ) -> None:
        index = self._get_index()
        batch_size = 100

        def _safe_meta(meta: dict, text: str) -> dict:
            """
            Pinecone metadata values must be str/int/float/bool or list thereof.
            Cast any Path or complex objects to str; drop None values.
            """
            out = {"text": text}
            for k, v in meta.items():
                if v is None:
                    continue
                if isinstance(v, (str, int, float, bool)):
                    out[k] = v
                elif isinstance(v, list):
                    out[k] = [str(i) for i in v]
                else:
                    out[k] = str(v)
            return out

        vectors = [
            {"id": vid, "values": emb, "metadata": _safe_meta(meta, text)}
            for vid, emb, text, meta in zip(ids, embeddings, texts, metadatas)
        ]

        for i in range(0, len(vectors), batch_size):
            batch = vectors[i: i + batch_size]
            index.upsert(vectors=batch)
            logger.debug(
                f"Pinecone upsert batch {i // batch_size + 1}: {len(batch)} vectors"
            )

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        filter_dict: Optional[dict],
    ) -> list[tuple[str, dict, float]]:
        index = self._get_index()

        pinecone_filter = _to_pinecone_filter(filter_dict) if filter_dict else None

        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=pinecone_filter,
        )

        output = []
        matches = results.matches if hasattr(results, "matches") else results.get("matches", [])
        for match in matches:
            if hasattr(match, "metadata"):
                meta = dict(match.metadata or {})
                score = match.score or 0.0
            else:
                meta = dict(match.get("metadata", {}))
                score = match.get("score", 0.0)
            text = meta.pop("text", "")
            output.append((text, meta, score))
        return output

    def get_chunk_ids_by_source(self, source_name: str) -> list[str]:
        """Return all chunk IDs for a given source (needed for BM25 cleanup)."""
        index = self._get_index()
        results = index.query(
            vector=[0.0] * MODEL_DIMENSIONS.get(settings.embedding_model, 1024),
            top_k=10000,
            include_metadata=True,
            filter={"source": {"$eq": source_name}},
        )
        matches = results.matches if hasattr(results, "matches") else results.get("matches", [])
        return [
            (m.metadata if hasattr(m, "metadata") else m.get("metadata", {})).get(
                "chunk_id", m.id if hasattr(m, "id") else m["id"]
            )
            for m in matches
            if (m.metadata if hasattr(m, "metadata") else m.get("metadata"))
        ]

    def get_existing_ids(self, chunk_ids: list[str]) -> list[str]:
        """Return which of the given chunk_ids already exist in the index."""
        if not chunk_ids:
            return []
        index = self._get_index()
        result = index.fetch(ids=chunk_ids)
        vectors = result.vectors if hasattr(result, "vectors") else result.get("vectors", {})
        return list(vectors.keys())

    def list_sources(self) -> list[str]:
        index = self._get_index()
        stats = index.describe_index_stats()
        total = stats.total_vector_count if hasattr(stats, "total_vector_count") else stats.get("total_vector_count", 0)
        if total == 0:
            return []

        results = index.query(
            vector=[0.0] * MODEL_DIMENSIONS.get(settings.embedding_model, 1024),
            top_k=min(total, 10000),
            include_metadata=True,
        )
        matches = results.matches if hasattr(results, "matches") else results.get("matches", [])
        sources = {
            (m.metadata if hasattr(m, "metadata") else m.get("metadata", {})).get("source", "")
            for m in matches
            if (m.metadata if hasattr(m, "metadata") else m.get("metadata"))
        }
        return sorted(sources - {""})

    def delete_by_source(self, source_name: str) -> None:
        index = self._get_index()
        index.delete(filter={"source": {"$eq": source_name}})

    def get_stats(self) -> dict:
        index = self._get_index()
        stats = index.describe_index_stats()
        total = stats.total_vector_count if hasattr(stats, "total_vector_count") else stats.get("total_vector_count", 0)
        return {
            "total_chunks": total,
            "sources": self.list_sources(),
            "index_name": settings.pinecone_index_name,
            "backend": "pinecone",
        }


# ── ChromaDB backend ──────────────────────────────────────────────────────────

class _ChromaBackend:
    """
    ChromaDB local vector store backend (dev / offline fallback).

    ChromaDB score semantics:
    Returns cosine distance in [0, 2]; converted to similarity = 1 - dist/2.

    Vector quantization note:
    ChromaDB stores embeddings as float32. USE_FP16_EMBEDDINGS=true in
    .env halves storage size by converting vectors to float16 before upsert.
    ChromaDB accepts float16 lists transparently.
    """

    def __init__(self) -> None:
        self._client = None
        self._collection = None
        logger.info(
            f"ChromaBackend configured — "
            f"collection: {settings.chroma_collection_name}"
        )

    def _get_collection(self):
        if self._collection is not None:
            return self._collection

        from chromadb.config import Settings as ChromaSettings

        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB collection '{settings.chroma_collection_name}' ready "
            f"(count={self._collection.count()})"
        )
        return self._collection

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        texts: list[str],
        metadatas: list[dict],
    ) -> None:
        collection = self._get_collection()

        # ChromaDB requires all metadata values to be str/int/float/bool.
        # Cast others (Path, None, lists) to safe types.
        safe_metas = []
        for meta in metadatas:
            safe = {}
            for k, v in meta.items():
                if v is None:
                    continue
                if isinstance(v, (str, int, float, bool)):
                    safe[k] = v
                elif isinstance(v, list):
                    safe[k] = ", ".join(str(i) for i in v)
                else:
                    safe[k] = str(v)
            safe_metas.append(safe)

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=safe_metas,
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        filter_dict: Optional[dict],
    ) -> list[tuple[str, dict, float]]:
        collection = self._get_collection()
        if collection.count() == 0:
            logger.warning("ChromaDB is empty — no documents ingested yet")
            return []

        where = _to_chroma_filter(filter_dict) if filter_dict else None
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
            where=where,
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = 1.0 - (dist / 2.0)
            output.append((doc, meta, score))
        return output

    def get_chunk_ids_by_source(self, source_name: str) -> list[str]:
        collection = self._get_collection()
        results = collection.get(
            where={"source": source_name},
            include=["metadatas"],
        )
        return [
            m.get("chunk_id", ids)
            for m, ids in zip(results["metadatas"], results["ids"])
        ]

    def get_existing_ids(self, chunk_ids: list[str]) -> list[str]:
        """Return which of the given chunk_ids already exist in the collection."""
        if not chunk_ids:
            return []
        collection = self._get_collection()
        result = collection.get(ids=chunk_ids, include=[])
        return result.get("ids", [])

    def list_sources(self) -> list[str]:
        collection = self._get_collection()
        if collection.count() == 0:
            return []
        results = collection.get(include=["metadatas"])
        sources = {m.get("source", "") for m in results["metadatas"]}
        return sorted(sources - {""})

    def delete_by_source(self, source_name: str) -> None:
        collection = self._get_collection()
        collection.delete(where={"source": source_name})

    def get_stats(self) -> dict:
        collection = self._get_collection()
        return {
            "total_chunks": collection.count(),
            "sources": self.list_sources(),
            "collection_name": settings.chroma_collection_name,
            "backend": "chroma",
        }


# ── Filter translation helpers ────────────────────────────────────────────────

def _to_pinecone_filter(f: dict) -> dict:
    """
    Convert a plain equality dict into Pinecone's MongoDB-style filter.
    Plain values become {"$eq": value}; existing operator dicts pass through.

    Examples:
      {"source": "doc.pdf"}          → {"source": {"$eq": "doc.pdf"}}
      {"page_number": {"$gte": 5}}   → unchanged (already operator form)
    """
    out = {}
    for k, v in f.items():
        if isinstance(v, dict):
            out[k] = v  # already operator form
        else:
            out[k] = {"$eq": v}
    return out


def _to_chroma_filter(f: dict) -> Optional[dict]:
    """
    Convert a plain equality dict into ChromaDB's `where` clause format.
    ChromaDB uses {"field": {"$eq": value}} for equality.
    Multiple fields require {"$and": [{...}, {...}]}.

    Examples:
      {"source": "doc.pdf"}          → {"source": {"$eq": "doc.pdf"}}
      {"source": "a", "file_type": "pdf"}
        → {"$and": [{"source": {"$eq": "a"}}, {"file_type": {"$eq": "pdf"}}]}
    """
    if not f:
        return None

    clauses = []
    for k, v in f.items():
        if isinstance(v, dict):
            clauses.append({k: v})
        else:
            clauses.append({k: {"$eq": v}})

    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}
