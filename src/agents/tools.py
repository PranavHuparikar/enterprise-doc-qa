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
- retrieve_from_documents: RAG retrieval from ChromaDB
- search_web: DuckDuckGo search for information not in docs

INTERVIEW: How does the LLM decide which tool to use?
Function calling — we describe tools with names, descriptions,
and parameter schemas. The LLM outputs a JSON like:
{"tool": "retrieve_from_documents", "args": {"query": "..."}}
The framework parses this and calls the actual function.
"""

from langchain_core.tools import tool

from src.retrieval.vector_store import VectorStore
from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Singleton vector store — shared across tool calls
_vector_store = VectorStore()


@tool
def retrieve_from_documents(query: str) -> str:
    """
    Search the ingested document knowledge base for information
    relevant to the query. Use this tool FIRST for any question
    that might be answerable from the uploaded documents.

    Returns formatted text with source citations.

    Args:
        query: The specific question or topic to search for
    """
    logger.info(f"RAG tool called: '{query[:60]}'")

    try:
        chunks = _vector_store.search(query=query, top_k=settings.retrieval_top_k)

        if not chunks:
            # Log raw (pre-threshold) scores to help diagnose threshold issues.
            # If you see scores here but still get "no results", lower
            # RETRIEVAL_SCORE_THRESHOLD in .env.
            raw = _vector_store._backend.query(
                query_embedding=_vector_store.embedding_model.encode_single(query),
                top_k=settings.retrieval_top_k,
                source_filter=None,
            )
            if raw:
                score_summary = ", ".join(f"{s:.3f}" for _, _, s in raw)
                logger.warning(
                    f"RAG: 0 chunks passed threshold={settings.retrieval_score_threshold}. "
                    f"Raw scores: [{score_summary}]. "
                    f"Lower RETRIEVAL_SCORE_THRESHOLD in .env if these look relevant."
                )
            else:
                logger.warning("RAG: vector store returned 0 results (empty index?).")

            return (
                "No relevant information found in the document knowledge base "
                "for this query. Consider using web search or acknowledging "
                "that this information is not available."
            )

        # Format retrieved chunks for the LLM
        formatted_parts = []
        for i, chunk in enumerate(chunks, 1):
            formatted_parts.append(
                f"[Source {i}: {chunk.source} | Relevance: {chunk.score:.2f}]\n"
                f"{chunk.content}"
            )

        result = "\n\n---\n\n".join(formatted_parts)
        logger.info(f"RAG tool returned {len(chunks)} chunks")
        return result

    except Exception as e:
        logger.error(f"RAG tool error: {e}")
        return f"Error retrieving from documents: {str(e)}"


@tool
def search_web(query: str) -> str:
    """
    Search the web for current information not available in documents.
    Use this tool when the document search returns no results or when
    the question requires recent/external information.

    Args:
        query: The search query (keep it concise, 3-8 words)
    """
    logger.info(f"Web search tool called: '{query}'")

    try:
        # INTERVIEW: Why DuckDuckGo?
        # Free, no API key required, privacy-respecting, good for demos.
        # For production: Tavily (best for agents), Serper, or Bing Search API.
        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()
        result = search.run(query)
        logger.info(f"Web search returned result for: '{query}'")
        return f"[Web Search Results for: '{query}']\n{result}"

    except Exception as e:
        logger.error(f"Web search tool error: {e}")
        return (
            f"Web search failed: {str(e)}. "
            "Please answer based on available document context only."
        )


# Export tools list — used in graph.py
AGENT_TOOLS = [retrieve_from_documents, search_web]
