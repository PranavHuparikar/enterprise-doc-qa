"""
chunker.py — Text chunking layer.

INTERVIEW TALKING POINT:
Chunking is arguably the most impactful RAG design decision.
Bad chunking → bad retrieval → bad answers. No amount of LLM
quality fixes bad retrieval.

Our strategy: RecursiveCharacterTextSplitter
Priority order: paragraph → sentence → word → character
This preserves semantic boundaries as long as possible.

Why overlap?
Without overlap, a concept split across chunk boundaries
is never retrieved completely. 128 token overlap = ~25%
of chunk size — empirically the sweet spot.
"""

from dataclasses import dataclass, field
from typing import Optional
import hashlib
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.loader import RawDocument
from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class DocumentChunk:
    """
    A single chunk ready to be embedded and stored.

    INTERVIEW: What metadata do you store per chunk?
    source, chunk_index, total_chunks — critical for:
    - Citation: tell user which document answered their query
    - Deduplication: avoid storing same chunk twice
    - Debugging: trace retrieval problems to specific chunks
    """
    content: str
    chunk_index: int
    total_chunks: int
    source: str
    file_type: str
    chunk_id: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        # Deterministic chunk ID: source + index
        # INTERVIEW: Why deterministic? Enables idempotent upserts —
        # re-ingesting same doc won't create duplicates.
        if not self.chunk_id:
            safe_source = re.sub(r"[^a-zA-Z0-9_-]", "_", self.source)
            self.chunk_id = f"{safe_source}_chunk_{self.chunk_index:04d}"

        # Content hash: SHA-256 of chunk text (first 8 hex chars as short version).
        # INTERVIEW: Why hash the content?
        # doc_version lets you detect re-ingestion of a changed document.
        # If the hash matches what's in the vector store, the chunk hasn't
        # changed and can be skipped — saving embedding API calls.
        content_hash = hashlib.sha256(self.content.encode("utf-8")).hexdigest()

        self.metadata.update({
            "source": self.source,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "file_type": self.file_type,
            "chunk_id": self.chunk_id,
            "doc_version": content_hash[:8],   # short fingerprint shown in UI
            "content_hash": content_hash,       # full SHA-256 for dedup checks
        })


class DocumentChunker:
    """
    Splits RawDocuments into DocumentChunks using LangChain's
    RecursiveCharacterTextSplitter.

    INTERVIEW: Why LangChain's splitter and not a custom one?
    Langchain's implementation is battle-tested at scale.
    It handles edge cases like very short documents, single-page PDFs,
    and documents with unusual whitespace. Rolling your own splitter
    for a production system is reinventing the wheel.
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        # INTERVIEW: Why these separators in this order?
        # Double newline = paragraph boundary (best semantic break)
        # Single newline = line break
        # Period+space = sentence boundary
        # Space = word boundary (fallback)
        # Empty string = character split (last resort, never ideal)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
            is_separator_regex=False,
        )
        logger.info(
            f"Chunker initialized: size={self.chunk_size}, "
            f"overlap={self.chunk_overlap}"
        )

    def chunk(self, doc: RawDocument) -> list[DocumentChunk]:
        """
        Split a single RawDocument into DocumentChunks.
        Filters out empty or whitespace-only chunks.
        """
        if not doc.content.strip():
            logger.warning(f"Empty document skipped: {doc.file_name}")
            return []

        raw_chunks = self._splitter.split_text(doc.content)

        # Filter out chunks that are too short to be meaningful
        # INTERVIEW: Why filter short chunks?
        # A 10-character chunk "See above." adds noise to the vector
        # index and degrades retrieval precision.
        meaningful_chunks = [
            c for c in raw_chunks if len(c.strip()) > 50
        ]

        total = len(meaningful_chunks)
        chunks = []

        for idx, content in enumerate(meaningful_chunks):
            chunk = DocumentChunk(
                content=content.strip(),
                chunk_index=idx,
                total_chunks=total,
                source=doc.file_name,
                file_type=doc.file_type,
                metadata=dict(doc.metadata),  # Copy parent metadata
            )
            chunks.append(chunk)

        logger.info(
            f"Chunked '{doc.file_name}': "
            f"{len(raw_chunks)} raw → {total} meaningful chunks"
        )
        return chunks

    def chunk_many(self, docs: list[RawDocument]) -> list[DocumentChunk]:
        """Chunk multiple documents, returning a flat list of chunks."""
        all_chunks = []
        for doc in docs:
            all_chunks.extend(self.chunk(doc))
        logger.info(f"Total chunks produced: {len(all_chunks)}")
        return all_chunks
