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
    - Uses HNSW (Hierarchical Navigable Small World) internally:
      graph-based ANN that finds nearest neighbours in O(log n)
      instead of brute-force O(n) scan

Both backends expose the same public interface:
  add_chunks(), search(), list_sources(), delete_by_source(), get_stats()

Switching backends requires only a .env change — no code changes.
"""

from dataclasses import dataclass
from typing import Optional

from src.ingestion.chunker import DocumentChunk
from src.retrieval.embeddings import get_embedding_model, MODEL_DIMENSIONS
from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


# ── Shared result type ────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """
    A chunk returned from vector search, enriched with its similarity score.

    Why include the score?
    Score lets us apply a confidence threshold: if the best-matching chunk
    scores below 0.3, the query is likely unanswerable from our documents.
    This prevents hallucination — the agent says "I don't know" instead of
    guessing from low-quality matches.
    """
    content: str
    source: str
    chunk_index: int
    score: float        # Cosine similarity: 0.0 (unrelated) → 1.0 (identical)
    metadata: dict


# ── VectorStore facade ────────────────────────────────────────────────────────

class VectorStore:
    """
    Backend-agnostic vector store.

    Instantiates either _PineconeBackend or _ChromaBackend based on
    settings.vector_store_type, then delegates all calls to it.

    Design decisions:
    1. Embeddings are computed here, not inside the backend —
       so switching embedding models never requires backend changes.
    2. chunk_id is used as the vector ID in both backends —
       upsert semantics mean re-ingesting a doc replaces old vectors.
    3. Score threshold filtering (0.3) is applied here, not in the
       backend, so the behaviour is identical regardless of backend.
    """

    def __init__(self) -> None:
        self.embedding_model = get_embedding_model()
        self._backend = self._init_backend()
        logger.info(
            f"VectorStore ready — backend: {settings.vector_store_type}"
        )

    def _init_backend(self):
        """Instantiate the correct backend from config."""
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
        Embed and upsert chunks into the vector store.

        Why upsert instead of insert?
        upsert = insert if new, replace if ID exists.
        Re-ingesting the same document updates its vectors cleanly
        without creating duplicates. chunk_id is deterministic
        (source + index), so the same chunk always maps to the same ID.

        Returns: number of chunks successfully stored.
        """
        if not chunks:
            return 0

        texts = [chunk.content for chunk in chunks]
        embeddings = self.embedding_model.encode(texts)
        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        self._backend.upsert(ids=ids, embeddings=embeddings,
                             texts=texts, metadatas=metadatas)
        logger.info(f"Upserted {len(chunks)} chunks → {settings.vector_store_type}")
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        source_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """
        Semantic search: embed query → find top_k nearest chunks.

        Full retrieval flow:
        1. Embed query using the same model used at ingestion (critical —
           query and document vectors must live in the same space).
        2. Backend runs ANN search (HNSW for Chroma, Pinecone's proprietary
           index for Pinecone) against all stored vectors.
        3. Results are returned with raw scores; we filter by threshold here.

        Args:
            query:         Natural language question.
            top_k:         Max results to return (default from config).
            source_filter: Restrict search to a single document source.
        """
        k = top_k or settings.retrieval_top_k
        query_embedding = self.embedding_model.encode_single(query)

        raw = self._backend.query(
            query_embedding=query_embedding,
            top_k=k,
            source_filter=source_filter,
        )

        retrieved = []
        for content, meta, score in raw:
            if score < settings.retrieval_score_threshold:
                logger.debug(
                    f"Chunk filtered — score {score:.3f} < "
                    f"threshold {settings.retrieval_score_threshold}"
                )
                continue
            retrieved.append(RetrievedChunk(
                content=content,
                source=meta.get("source", "unknown"),
                chunk_index=meta.get("chunk_index", 0),
                score=round(score, 4),
                metadata=meta,
            ))

        logger.info(f"Query '{query[:60]}' → {len(retrieved)} chunks retrieved")
        return retrieved

    def list_sources(self) -> list[str]:
        """Return sorted list of unique source document names."""
        return self._backend.list_sources()

    def delete_by_source(self, source_name: str) -> bool:
        """Delete all vectors belonging to a source document."""
        try:
            self._backend.delete_by_source(source_name)
            logger.info(f"Deleted chunks for source: {source_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete source '{source_name}': {e}")
            return False

    def get_stats(self) -> dict:
        """Return basic statistics about the vector store."""
        return self._backend.get_stats()


# ── Pinecone backend ──────────────────────────────────────────────────────────

class _PineconeBackend:
    """
    Pinecone serverless vector store backend.

    Pre-requisite: create an index manually (or via Pinecone console) with:
      dimension = 1024   (matches BAAI/bge-m3 output)
      metric    = cosine

    Why Pinecone?
    - Fully managed: no infra, no HNSW tuning, automatic replication
    - Free tier: 2GB storage (~2M 1024-dim vectors)
    - Serverless: scales to zero when idle
    - Sub-10ms p99 query latency at production scale

    Pinecone score semantics:
    Pinecone returns cosine similarity directly in [0, 1] when the index
    metric is "cosine" — no conversion needed (unlike ChromaDB which
    returns distance that must be converted).
    """

    def __init__(self) -> None:
        self._index = None
        logger.info(
            f"PineconeBackend configured — index: {settings.pinecone_index_name}"
        )

    def _get_index(self):
        """Lazy-connect to Pinecone on first use."""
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

        # Validate dimension matches current embedding model
        stats = self._index.describe_index_stats()
        index_dim = stats.get("dimension", None)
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
        """
        Upsert vectors into Pinecone in batches of 100.

        Why batch size 100?
        Pinecone's recommended upsert batch size is 100 vectors per request.
        Larger batches hit the 2MB request-size limit and return 400 errors.
        """
        index = self._get_index()
        batch_size = 100
        vectors = [
            {
                "id": vid,
                "values": emb,
                "metadata": {**meta, "text": text},
                # Store text in metadata so we can retrieve content
                # without a separate document store.
            }
            for vid, emb, text, meta in zip(ids, embeddings, texts, metadatas)
        ]

        for i in range(0, len(vectors), batch_size):
            batch = vectors[i: i + batch_size]
            index.upsert(vectors=batch)
            logger.debug(f"Pinecone upsert batch {i // batch_size + 1}: {len(batch)} vectors")

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        source_filter: Optional[str],
    ) -> list[tuple[str, dict, float]]:
        """
        Query Pinecone and return (text, metadata, score) tuples.

        Pinecone metadata filtering uses a MongoDB-style filter dict.
        source_filter restricts results to a single ingested document.
        """
        index = self._get_index()

        filter_dict = {"source": {"$eq": source_filter}} if source_filter else None

        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=filter_dict,
        )

        output = []
        for match in results.get("matches", []):
            meta = match.get("metadata", {})
            text = meta.pop("text", "")   # We stored text inside metadata
            score = match.get("score", 0.0)
            output.append((text, meta, score))
        return output

    def list_sources(self) -> list[str]:
        """
        List unique source document names stored in Pinecone.

        Pinecone doesn't support GROUP BY, so we fetch a sample of
        metadata records and collect unique 'source' values.
        For large indexes, consider maintaining a separate sources registry.
        """
        index = self._get_index()
        stats = index.describe_index_stats()
        total = stats.get("total_vector_count", 0)
        if total == 0:
            return []

        # Fetch up to 10,000 IDs and their metadata to collect sources.
        # This is acceptable for document-scale indexes (thousands of chunks).
        results = index.query(
            vector=[0.0] * MODEL_DIMENSIONS.get(settings.embedding_model, 1024),
            top_k=min(total, 10000),
            include_metadata=True,
        )
        sources = {
            m["metadata"].get("source", "")
            for m in results.get("matches", [])
            if m.get("metadata")
        }
        return sorted(sources - {""})

    def delete_by_source(self, source_name: str) -> None:
        """Delete all vectors whose metadata.source matches source_name."""
        index = self._get_index()
        index.delete(filter={"source": {"$eq": source_name}})

    def get_stats(self) -> dict:
        """Return index statistics from Pinecone."""
        index = self._get_index()
        stats = index.describe_index_stats()
        return {
            "total_chunks": stats.get("total_vector_count", 0),
            "sources": self.list_sources(),
            "index_name": settings.pinecone_index_name,
            "backend": "pinecone",
        }


# ── ChromaDB backend ──────────────────────────────────────────────────────────

class _ChromaBackend:
    """
    ChromaDB local vector store backend (dev / offline fallback).

    ChromaDB score semantics:
    ChromaDB cosine space returns distance in [0, 2] where 0 = identical
    and 2 = perfectly opposite. Convert to similarity: score = 1 - dist/2.
    This gives [0, 1] matching Pinecone's range so threshold logic is identical.
    """

    def __init__(self) -> None:
        self._client = None
        self._collection = None
        logger.info(
            f"ChromaBackend configured — "
            f"collection: {settings.chroma_collection_name}"
        )

    def _get_collection(self):
        """Lazy-init ChromaDB client and collection."""
        if self._collection is not None:
            return self._collection

        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            # cosine distance = 1 - cosine_similarity — magnitude-invariant,
            # so a short chunk and long chunk can score equally if semantically
            # aligned. This is the correct metric for RAG retrieval.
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
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        source_filter: Optional[str],
    ) -> list[tuple[str, dict, float]]:
        collection = self._get_collection()
        if collection.count() == 0:
            logger.warning("ChromaDB is empty — no documents ingested yet")
            return []

        where = {"source": source_filter} if source_filter else None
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
            # ChromaDB cosine space: distance ∈ [0, 2], convert to similarity ∈ [0, 1]
            score = 1.0 - (dist / 2.0)
            output.append((doc, meta, score))
        return output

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
