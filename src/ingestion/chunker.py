"""
chunker.py — Text chunking layer.

Chunking is the most impactful RAG design decision.
Bad chunking → bad retrieval → bad answers.

Strategy: semantic-first RecursiveCharacterTextSplitter
Priority order: section header → paragraph → sentence → word → character

Phase C additions:
  • Header-first separators: Markdown ## / ### / #### headers are the best
    semantic break points from Docling output.
  • Atomic block protection: Markdown tables and Vision/Handwriting Extract
    blocks are protected from being split mid-row.

Phase D additions:
  • Parent-child chunking: child chunks (128 tokens) are embedded for
    precise retrieval; each child stores its parent text (512 tokens) in
    metadata so the LLM receives richer context.
  • Section metadata extraction: the nearest ## heading above each chunk
    is stored as metadata["section"].
  • Page number extraction: Vision/Handwriting Extract page annotations
    are parsed into metadata["page_number"].

Why overlap?
Without overlap, a concept split across chunk boundaries is never retrieved
completely. 128-char overlap ≈ 25% of chunk_size — empirically the sweet spot.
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

# Placeholder used during atomic-block protection. Null bytes never appear in
# real document text, so they are safe as delimiter characters.
_BLOCK_PREFIX = "\x00BLOCK_"
_BLOCK_SUFFIX = "\x00"

# Separators: Markdown headers first (Docling output), then paragraph,
# sentence, word, character.
_SEPARATORS = ["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""]


@dataclass
class DocumentChunk:
    """
    A single chunk ready to be embedded and stored.

    When parent-child chunking is enabled:
      content       — the small child text (128 tokens), used for embedding
      parent_content — the larger parent text (512 tokens), returned to the LLM

    Metadata keys guaranteed: source, chunk_index, total_chunks, file_type,
    chunk_id, doc_version, content_hash, section, page_number, parent_content.
    """
    content: str
    chunk_index: int
    total_chunks: int
    source: str
    file_type: str
    chunk_id: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.chunk_id:
            safe_source = re.sub(r"[^a-zA-Z0-9_-]", "_", self.source)
            self.chunk_id = f"{safe_source}_chunk_{self.chunk_index:04d}"

        content_hash = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        self.metadata.update({
            "source": self.source,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "file_type": self.file_type,
            "chunk_id": self.chunk_id,
            "doc_version": content_hash[:8],
            "content_hash": content_hash,
        })


class DocumentChunker:
    """
    Splits RawDocuments into DocumentChunks.

    When ENABLE_PARENT_CHILD_CHUNKING=true:
      1. Split text into parent chunks (chunk_size, e.g. 512 tokens).
      2. Further split each parent into child chunks (child_chunk_size, e.g. 128 tokens).
      3. Embed child content; store parent text in metadata["parent_content"].
      4. VectorStore.search() returns parent_content to the LLM, not child content.

    When ENABLE_PARENT_CHILD_CHUNKING=false (default):
      Standard single-level chunking — backward compatible with existing indexes.
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.enable_parent_child = settings.enable_parent_child_chunking
        self.child_chunk_size = settings.child_chunk_size

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=_SEPARATORS,
            length_function=len,
            is_separator_regex=False,
        )

        if self.enable_parent_child:
            self._child_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.child_chunk_size,
                chunk_overlap=0,  # no overlap between siblings
                separators=_SEPARATORS,
                length_function=len,
                is_separator_regex=False,
            )

        logger.info(
            f"Chunker initialized: parent_size={self.chunk_size}, "
            f"overlap={self.chunk_overlap}, "
            f"parent_child={'on, child=' + str(self.child_chunk_size) if self.enable_parent_child else 'off'}"
        )

    # ── Atomic block protection ───────────────────────────────────────────────

    def _protect_atomic_blocks(self, text: str) -> tuple[str, dict[str, str]]:
        """
        Replace multi-line blocks that must not be split with single-line
        placeholder tokens. Returns the modified text and a restoration map.

        Protected block types:
        1. Markdown tables — consecutive `| ... |` lines.
        2. [Vision Extract ...] / [Handwriting Extract ...] / [Chart Data ...]
           blocks — produced by loader.py.
        """
        blocks: dict[str, str] = {}
        idx = 0

        def _placeholder(content: str) -> str:
            nonlocal idx
            key = f"{_BLOCK_PREFIX}{idx}{_BLOCK_SUFFIX}"
            blocks[key] = content
            idx += 1
            return key

        table_pattern = re.compile(r"((?:^\|[^\n]*\|\n?)+)", re.MULTILINE)
        text = table_pattern.sub(lambda m: _placeholder(m.group(0)), text)

        vision_pattern = re.compile(
            r"(\[(?:Vision Extract|Handwriting Extract|Chart Data)[^\]]*\][^\[]*)",
            re.DOTALL,
        )
        text = vision_pattern.sub(lambda m: _placeholder(m.group(0).strip()), text)

        return text, blocks

    def _restore_atomic_blocks(self, text: str, blocks: dict[str, str]) -> str:
        """Replace placeholder tokens with their original multi-line content."""
        for key, original in blocks.items():
            text = text.replace(key, original)
        return text

    # ── Metadata helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _extract_section(text: str) -> str:
        """
        Return the text of the first Markdown heading found in the chunk.
        Docling outputs ## / ### / #### headers as section markers.
        Falls back to "" if no heading is present.
        """
        m = re.search(r"^#{1,4}\s+(.+)$", text, re.MULTILINE)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _extract_page_number(text: str) -> Optional[int]:
        """
        Parse the page number from a Vision/Handwriting Extract annotation:
          [Vision Extract — Page 4]  →  4
          [Handwriting Extract — Page 12 of 20]  →  12
        Returns None if no annotation is present.
        """
        m = re.search(
            r"\[(?:Vision|Handwriting|Chart)[^\]]*Page\s+(\d+)", text
        )
        return int(m.group(1)) if m else None

    # ── Split helpers ─────────────────────────────────────────────────────────

    def _split_protected(self, text: str) -> tuple[list[str], dict[str, str]]:
        """Protect atomic blocks, split with parent splitter, restore."""
        protected, block_map = self._protect_atomic_blocks(text)
        raw = self._splitter.split_text(protected)
        restored = [self._restore_atomic_blocks(c, block_map) for c in raw]
        return restored, block_map

    def _meaningful(self, chunks: list[str]) -> list[str]:
        """Filter out chunks shorter than 50 chars — too short to be useful."""
        return [c for c in chunks if len(c.strip()) > 50]

    # ── Main chunking ─────────────────────────────────────────────────────────

    def chunk(self, doc: RawDocument) -> list[DocumentChunk]:
        """Split a RawDocument into semantically coherent DocumentChunks."""
        if not doc.content.strip():
            logger.warning(f"Empty document skipped: {doc.file_name}")
            return []

        if self.enable_parent_child:
            return self._chunk_parent_child(doc)
        return self._chunk_flat(doc)

    def _chunk_flat(self, doc: RawDocument) -> list[DocumentChunk]:
        """Standard single-level chunking (default)."""
        raw_chunks, _ = self._split_protected(doc.content)
        meaningful = self._meaningful(raw_chunks)
        total = len(meaningful)
        chunks = []

        for idx, content in enumerate(meaningful):
            stripped = content.strip()
            extra = {
                "section": self._extract_section(stripped),
            }
            page = self._extract_page_number(stripped)
            if page is not None:
                extra["page_number"] = page

            chunk = DocumentChunk(
                content=stripped,
                chunk_index=idx,
                total_chunks=total,
                source=doc.file_name,
                file_type=doc.file_type,
                metadata={**doc.metadata, **extra},
            )
            chunks.append(chunk)

        logger.info(
            f"Chunked '{doc.file_name}': "
            f"{len(raw_chunks)} raw → {total} meaningful chunks"
        )
        return chunks

    def _chunk_parent_child(self, doc: RawDocument) -> list[DocumentChunk]:
        """
        Parent-child chunking.

        For each parent chunk (512 tokens):
          - Split into child chunks (128 tokens, no overlap).
          - Embed child text (precise — small window, specific vocabulary).
          - Store parent text in metadata["parent_content"] so the LLM
            receives the larger context when the child is retrieved.

        chunk_index is globally sequential across all children in the document
        so each child has a unique, deterministic chunk_id.
        """
        parent_chunks, _ = self._split_protected(doc.content)
        meaningful_parents = self._meaningful(parent_chunks)

        all_children: list[tuple[str, str]] = []  # (child_text, parent_text)

        for parent_text in meaningful_parents:
            parent_stripped = parent_text.strip()
            # Protect atomic blocks inside each parent before child-splitting
            protected, block_map = self._protect_atomic_blocks(parent_stripped)
            raw_children = self._child_splitter.split_text(protected)
            restored = [
                self._restore_atomic_blocks(c, block_map).strip()
                for c in raw_children
            ]
            meaningful_children = self._meaningful(restored)

            if not meaningful_children:
                # Parent itself is too small to split further — use as-is
                all_children.append((parent_stripped, parent_stripped))
            else:
                for child in meaningful_children:
                    all_children.append((child, parent_stripped))

        total = len(all_children)
        chunks = []

        for idx, (child_text, parent_text) in enumerate(all_children):
            section = self._extract_section(parent_text)
            page = self._extract_page_number(parent_text)

            extra: dict = {"parent_content": parent_text}
            if section:
                extra["section"] = section
            if page is not None:
                extra["page_number"] = page

            chunk = DocumentChunk(
                content=child_text,
                chunk_index=idx,
                total_chunks=total,
                source=doc.file_name,
                file_type=doc.file_type,
                metadata={**doc.metadata, **extra},
            )
            chunks.append(chunk)

        logger.info(
            f"Chunked '{doc.file_name}' (parent-child): "
            f"{len(meaningful_parents)} parents → {total} child chunks"
        )
        return chunks

    def chunk_many(self, docs: list[RawDocument]) -> list[DocumentChunk]:
        """Chunk multiple documents, returning a flat list of chunks."""
        all_chunks = []
        for doc in docs:
            all_chunks.extend(self.chunk(doc))
        logger.info(f"Total chunks produced: {len(all_chunks)}")
        return all_chunks
