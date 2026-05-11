"""
tools.py — Agent tools: RAG retrieval + web search.

INTERVIEW TALKING POINT:
Tools are what make an LLM an agent. Without tools, an LLM
just generates text. With tools, it can take actions in the world.

Tool design principles:
1. Single responsibility — each tool does one thing
2. Descriptive docstring — LLM reads this to decide when to use the tool
3. Structured return — always return a consistent format
4. Error handling — never let a tool crash the agent loop

Our two tools:
- retrieve_from_documents: RAG retrieval from ChromaDB/Pinecone
- search_web: DuckDuckGo search for information not in docs

INTERVIEW: How does the LLM decide which tool to use?
Function calling — we describe tools with names, descriptions,
and parameter schemas. The LLM outputs a JSON like:
{"tool": "retrieve_from_documents", "args": {"query": "..."}}
The framework parses this and calls the actual function.

Phase E improvements wired here:
- Query optimization: HyDE / multi-query / decomposition / step-back
- CRAG: grade chunks, drop irrelevant, trigger web fallback if needed
- Contextual compression: extract only relevant excerpt from each chunk
- Citation quality: include page number and section in every source tag
"""

from langchain_core.tools import tool

from src.retrieval.vector_store import VectorStore
from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Singleton vector store — shared across tool calls in a process
_vector_store = VectorStore()

# Lazy-initialised improvement modules (avoids import cost when disabled)
_compressor = None
_crag = None


def _get_compressor():
    global _compressor
    if _compressor is None and settings.enable_contextual_compression:
        from src.improvements.retrieval.contextual_compressor import ContextualCompressor
        _compressor = ContextualCompressor()
    return _compressor


def _get_crag():
    global _crag
    if _crag is None and settings.enable_crag:
        from src.improvements.retrieval.crag import CRAGFilter
        _crag = CRAGFilter()
    return _crag


@tool
def retrieve_from_documents(query: str) -> str:
    """
    Search the ingested document knowledge base for information
    relevant to the query. Use this tool FIRST for any question
    that might be answerable from the uploaded documents.

    Returns formatted text with source citations including page and section.

    Args:
        query: The specific question or topic to search for
    """
    logger.info("RAG tool called: '%s'", query[:60])

    try:
        # ── Step 1: Query Optimization ────────────────────────────
        chunks = _retrieve_with_optimization(query)

        if not chunks:
            # Log raw (pre-threshold) scores to diagnose threshold issues.
            raw = _vector_store._backend.query(
                query_embedding=_vector_store.embedding_model.encode_single(query),
                top_k=settings.retrieval_top_k,
                filter_dict=None,
            )
            if raw:
                score_summary = ", ".join(f"{s:.3f}" for _, _, s in raw)
                logger.warning(
                    "RAG: 0 chunks passed threshold=%.2f. Raw scores: [%s]. "
                    "Lower RETRIEVAL_SCORE_THRESHOLD in .env if these look relevant.",
                    settings.retrieval_score_threshold, score_summary,
                )
            else:
                logger.warning("RAG: vector store returned 0 results (empty index?).")
            return (
                "No relevant information found in the document knowledge base "
                "for this query. Consider using web search or acknowledging "
                "that this information is not available."
            )

        # ── Step 2: CRAG — grade and filter ──────────────────────
        crag = _get_crag()
        web_search_needed = False
        if crag is not None:
            result = crag.filter(query, chunks)
            chunks = result.chunks
            web_search_needed = result.needs_web_search

        if web_search_needed or not chunks:
            return (
                "CRAG: Retrieved chunks were not relevant to the query. "
                "Falling back to web search."
            )

        # ── Step 3: Contextual Compression ───────────────────────
        compressor = _get_compressor()
        if compressor is not None:
            chunks = compressor.compress(query, chunks)

        if not chunks:
            return (
                "No relevant information found after compression. "
                "Consider using web search."
            )

        # ── Step 4: Format with rich citations ───────────────────
        formatted_parts = []
        for i, chunk in enumerate(chunks, 1):
            page = chunk.metadata.get("page_number", "")
            section = chunk.metadata.get("section", "")
            location_parts = []
            if page:
                location_parts.append(f"p.{page}")
            if section:
                location_parts.append(f"§{section}")
            location = " | ".join(location_parts)
            citation = f"{chunk.source_name}"
            if location:
                citation += f" | {location}"
            formatted_parts.append(
                f"[Source {i}: {citation} | Relevance: {chunk.score:.2f}]\n"
                f"{chunk.content}"
            )

        result_text = "\n\n---\n\n".join(formatted_parts)
        logger.info("RAG tool returned %d chunks", len(chunks))
        return result_text

    except Exception as e:
        logger.error("RAG tool error: %s", e)
        return f"Error retrieving from documents: {str(e)}"


def _retrieve_with_optimization(query: str):
    """Route query to the configured optimization strategy."""
    if not settings.enable_query_optimization:
        return _vector_store.search(query=query, top_k=settings.retrieval_top_k)

    strategy = settings.query_optimization_strategy

    if strategy == "hyde":
        from src.improvements.query_optimization.query_optimizer import hyde_retrieve
        return hyde_retrieve(query=query, vector_store=_vector_store)

    elif strategy == "multi_query":
        from src.improvements.query_optimization.query_optimizer import multi_query_retrieve
        return multi_query_retrieve(query=query, vector_store=_vector_store)

    elif strategy == "decompose":
        from src.improvements.query_optimization.query_optimizer import decompose_and_retrieve
        chunks, _ = decompose_and_retrieve(query=query, vector_store=_vector_store)
        return chunks

    elif strategy == "step_back":
        from src.improvements.query_optimization.query_optimizer import step_back_retrieve
        return step_back_retrieve(query=query, vector_store=_vector_store)

    else:  # "adaptive" — auto-select based on query classification
        from src.improvements.query_optimization.query_optimizer import adaptive_retrieve
        return adaptive_retrieve(query=query, vector_store=_vector_store)


@tool
def search_web(query: str) -> str:
    """
    Search the web for current information not available in documents.
    Use this tool when the document search returns no results or when
    the question requires recent/external information.

    Args:
        query: The search query (keep it concise, 3-8 words)
    """
    logger.info("Web search tool called: '%s'", query)

    try:
        # INTERVIEW: Why DuckDuckGo?
        # Free, no API key required, privacy-respecting, good for demos.
        # For production: Tavily (best for agents), Serper, or Bing Search API.
        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()
        result = search.run(query)
        logger.info("Web search returned result for: '%s'", query)
        return f"[Web Search Results for: '{query}']\n{result}"

    except Exception as e:
        logger.error("Web search tool error: %s", e)
        return (
            f"Web search failed: {str(e)}. "
            "Please answer based on available document context only."
        )


# Export tools list — used in graph.py
AGENT_TOOLS = [retrieve_from_documents, search_web]
