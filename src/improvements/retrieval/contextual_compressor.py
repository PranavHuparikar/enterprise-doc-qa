"""
contextual_compressor.py — LLM-based chunk compression.

PROBLEM THIS SOLVES:
Retrieved chunks are fixed-size windows (512 tokens). They often contain
sentences before and after the relevant answer that add noise.

Example:
    Retrieved chunk (512 tokens):
        "...background on Indian Companies Act... [irrelevant 200 tokens]
        The net profit for FY2024 was ₹4,200 crore, up 12% YoY.
        ...more background on regulatory changes... [irrelevant 150 tokens]"

    Compressed to relevant excerpt (~30 tokens):
        "The net profit for FY2024 was ₹4,200 crore, up 12% YoY."

Sending the compressed excerpt to the answer LLM:
- Reduces prompt token count (saves cost, fits more chunks in context window)
- Reduces answer hallucination risk (less irrelevant context to confuse LLM)
- Keeps citation source intact (metadata is preserved from original chunk)

TRADE-OFF:
One extra LLM call per retrieved chunk. With top-5 retrieval, that is 5
extra LLM calls adding ~500-1500ms total latency. Disable when latency
matters more than answer precision (enable_contextual_compression=False).

INTERVIEW TALKING POINT:
"Contextual compression is a post-retrieval step. It solves the 'retrieved
but noisy' problem. Chunking controls what we store; compression controls
what we pass to the LLM. They solve different problems at different stages."
"""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.retrieval.vector_store import RetrievedChunk
from src.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_COMPRESS_PROMPT = ChatPromptTemplate.from_template("""
You are a precision text extractor. Given a document chunk and a query,
extract ONLY the sentences or phrases from the chunk that are directly
relevant to answering the query. Do not paraphrase or add information.

If nothing in the chunk is relevant, output exactly: [NOT RELEVANT]

Query: {query}

Document chunk:
{chunk}

Relevant excerpt (verbatim from chunk, no additions):
""")


def _get_llm():
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=settings.llm_model,
            temperature=0.0,
            base_url=settings.ollama_base_url,
        )
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=0.0,
        api_key=settings.openai_api_key,
    )


class ContextualCompressor:
    """
    Compresses retrieved chunks to only the query-relevant excerpt.

    Usage:
        compressor = ContextualCompressor()
        compressed = compressor.compress(query, chunks)
        # compressed is a new list with chunk.content replaced by extract
    """

    def __init__(self) -> None:
        self._llm = _get_llm()
        self._chain = _COMPRESS_PROMPT | self._llm | StrOutputParser()

    def compress(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        min_length: int = 20,
    ) -> list[RetrievedChunk]:
        """
        Compress each chunk to its relevant excerpt.

        Chunks marked [NOT RELEVANT] are dropped entirely.
        Chunks shorter than min_length after compression are dropped (noise).

        Args:
            query: The user's question.
            chunks: Retrieved chunks from vector store.
            min_length: Minimum char length to keep a compressed chunk.

        Returns:
            New list of RetrievedChunk with content replaced by excerpt.
            Source metadata (source_name, score, page, section) preserved.
        """
        if not chunks:
            return []

        def _compress_one(chunk: RetrievedChunk) -> RetrievedChunk | None:
            try:
                excerpt = self._chain.invoke({
                    "query": query,
                    "chunk": chunk.content,
                }).strip()
            except Exception as e:
                logger.warning("Compression failed for chunk from %s: %s", chunk.source_name, e)
                return chunk  # graceful fallback: keep original

            if "[NOT RELEVANT]" in excerpt or len(excerpt) < min_length:
                logger.debug(
                    "Dropped irrelevant/short chunk from %s (%d chars)",
                    chunk.source_name, len(excerpt),
                )
                return None

            return RetrievedChunk(
                content=excerpt,
                source_name=chunk.source_name,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
                metadata=chunk.metadata,
                child_content=chunk.child_content,
            )

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(len(chunks), 8)) as ex:
            results = list(ex.map(_compress_one, chunks))

        compressed = [r for r in results if r is not None]
        logger.info("Contextual compression: %d → %d chunks", len(chunks), len(compressed))
        return compressed
