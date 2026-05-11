"""
pipeline.py — End-to-end ingestion orchestrator.

INTERVIEW TALKING POINT:
The pipeline composes the loader, chunker, and vector store
into a single callable workflow. This is the Facade pattern —
the API only needs to call pipeline.ingest(file_path) and
doesn't need to know about the internal stages.

This also makes it easy to add new stages later:
OCR → Load → Clean → Chunk → Embed → Store
Just insert new steps without changing the caller.
"""

from pathlib import Path
from dataclasses import dataclass

from src.ingestion.loader import DocumentLoader, RawDocument
from src.ingestion.chunker import DocumentChunker, DocumentChunk
from src.retrieval.vector_store import VectorStore
from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class IngestionResult:
    """Result returned after ingestion completes."""
    file_name: str
    success: bool
    chunks_stored: int
    error: str = ""


class IngestionPipeline:
    """
    Orchestrates the full document ingestion workflow:
    File → Load → Chunk → Embed → Store in Vector DB

    INTERVIEW: Why separate pipeline from individual components?
    - Testability: mock any stage independently
    - Observability: log timing at each stage
    - Retry logic: can retry just the embedding step if it fails
    - Extensibility: add preprocessing (clean text, OCR) between stages
    """

    def __init__(self):
        self.loader = DocumentLoader()
        self.chunker = DocumentChunker()
        self.vector_store = VectorStore()
        logger.info("IngestionPipeline initialized")

    def ingest_file(self, file_path: str | Path) -> IngestionResult:
        """
        Ingest a single file end-to-end.
        Returns IngestionResult — never raises, always returns status.

        INTERVIEW: Why not raise exceptions?
        In a web API context, you want to catch all errors and return
        structured error responses. Letting exceptions propagate from
        ingestion to the HTTP layer couples layers you want separate.
        """
        path = Path(file_path)
        logger.info(f"Starting ingestion: {path.name}")

        try:
            # Stage 1: Load
            logger.info(f"[1/3] Loading: {path.name}")
            doc: RawDocument = self.loader.load(path)

            # Stage 2: Chunk
            logger.info(f"[2/3] Chunking: {path.name}")
            chunks: list[DocumentChunk] = self.chunker.chunk(doc)

            if not chunks:
                return IngestionResult(
                    file_name=path.name,
                    success=False,
                    chunks_stored=0,
                    error="No meaningful chunks extracted from document",
                )

            # Stage 3: Embed + Store
            logger.info(f"[3/3] Embedding and storing {len(chunks)} chunks")
            stored = self.vector_store.add_chunks(chunks)

            logger.info(
                f"Ingestion complete: {path.name} → {stored} chunks stored"
            )
            return IngestionResult(
                file_name=path.name,
                success=True,
                chunks_stored=stored,
            )

        except FileNotFoundError as e:
            logger.error(f"File not found: {e}")
            return IngestionResult(
                file_name=path.name, success=False, chunks_stored=0,
                error=str(e)
            )
        except ValueError as e:
            logger.error(f"Validation error: {e}")
            return IngestionResult(
                file_name=path.name, success=False, chunks_stored=0,
                error=str(e)
            )
        except Exception as e:
            logger.exception(f"Unexpected error during ingestion of {path.name}")
            return IngestionResult(
                file_name=path.name, success=False, chunks_stored=0,
                error=f"Unexpected error: {str(e)}"
            )

    def ingest_raw_text(
        self,
        text: str,
        source_name: str,
        metadata: dict | None = None,
    ) -> IngestionResult:
        """
        Ingest pre-fetched text (e.g. from URL loader) skipping the load stage.
        Starts at chunk → embed → store.
        """
        logger.info(f"Starting raw-text ingestion: {source_name}")
        try:
            doc = RawDocument(
                content=text,
                file_name=source_name,
                file_path=source_name,
                file_type="url",
                page_count=1,
                metadata=metadata or {},
            )

            logger.info(f"[1/2] Chunking: {source_name}")
            chunks: list[DocumentChunk] = self.chunker.chunk(doc)

            if not chunks:
                return IngestionResult(
                    file_name=source_name,
                    success=False,
                    chunks_stored=0,
                    error="No meaningful chunks extracted",
                )

            logger.info(f"[2/2] Embedding and storing {len(chunks)} chunks")
            stored = self.vector_store.add_chunks(chunks)

            logger.info(f"Raw-text ingestion complete: {source_name} → {stored} chunks stored")
            return IngestionResult(file_name=source_name, success=True, chunks_stored=stored)

        except Exception as e:
            logger.exception(f"Unexpected error during raw-text ingestion of {source_name}")
            return IngestionResult(
                file_name=source_name, success=False, chunks_stored=0,
                error=f"Unexpected error: {e}",
            )

    def ingest_many(self, file_paths: list[str | Path]) -> list[IngestionResult]:
        """Ingest multiple files, returning all results."""
        results = [self.ingest_file(fp) for fp in file_paths]
        successful = sum(1 for r in results if r.success)
        logger.info(
            f"Batch ingestion: {successful}/{len(results)} files succeeded"
        )
        return results

    def get_ingested_sources(self) -> list[str]:
        """List all document sources currently in the vector store."""
        return self.vector_store.list_sources()

    def delete_source(self, source_name: str) -> bool:
        """Remove all chunks for a given source document."""
        return self.vector_store.delete_by_source(source_name)
