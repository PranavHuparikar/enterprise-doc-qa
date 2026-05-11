"""
enhanced_graph.py — Production-grade agent with all improvements integrated.

Pipeline (run_enhanced_agent):
  1. Input guardrails  (prompt injection, length)
  2. Semantic cache    (exact + similarity lookup)
  3. Retrieval         (query optimization + bi-encoder)
  4. Cross-encoder / LLM reranking
  5. LangGraph LLM call with injected context
  6. Faithfulness scoring (LLM-as-judge, Level 2)
  7. Output guardrails  (PII redaction, confidence flag)
  8. Cache store

Every step is independently toggle-able via pipeline_options dict
(per-request) which falls back to .env defaults.

INTERVIEW TALKING POINT:
"I built the system in two phases. Phase 1 was the baseline
working pipeline. Phase 2 was a systematic improvement sprint
where each improvement was validated against the eval dataset:
1. Low context recall → query optimization (HyDE, multi-query)
2. Low retrieval precision → cross-encoder reranking
3. Hallucination risk → faithfulness check + output guardrails
4. High latency → semantic caching
5. Security → input guardrails (prompt injection, PII)"
"""

import uuid
from functools import lru_cache
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from src.agents.state import AgentState
from src.agents.tools import AGENT_TOOLS
from src.agents.graph import route_after_model, node_generate_answer, _get_llm, _classify_query_type
from src.improvements.query_optimization.query_optimizer import (
    adaptive_retrieve,
    hyde_retrieve,
    multi_query_retrieve,
    decompose_and_retrieve,
)
from src.improvements.reranking.reranker import CrossEncoderReranker, LLMReranker
from src.improvements.guardrails.guardrails import PipelineGuardrails
from src.improvements.caching.semantic_cache import SemanticCache
from src.retrieval.vector_store import VectorStore, RetrievedChunk
from src.core.config import get_settings
from src.core.logger import get_logger
from src.core.retry import openai_retry
from src.core.tracing import get_callbacks

logger = get_logger(__name__)
settings = get_settings()

# ── Singletons (lazy where possible) ─────────────────────────────────────────
_vector_store = VectorStore()
_cross_encoder = CrossEncoderReranker(top_n=settings.retrieval_top_k)
_guardrails = PipelineGuardrails()


def _build_cache():
    """Return RedisSemanticCache when USE_REDIS_CACHE=true, else SQLite-backed SemanticCache."""
    if settings.use_redis_cache:
        try:
            from src.improvements.caching.redis_cache import RedisSemanticCache
            logger.info("Semantic cache backend: Redis (%s)", settings.redis_url)
            return RedisSemanticCache(
                redis_url=settings.redis_url,
                similarity_threshold=settings.cache_similarity_threshold,
                ttl_seconds=settings.cache_ttl_seconds,
                max_entries=settings.cache_max_entries,
            )
        except Exception as e:
            logger.warning("Redis cache init failed, falling back to in-memory: %s", e)
    logger.info("Semantic cache backend: in-memory SQLite")
    return SemanticCache(
        similarity_threshold=settings.cache_similarity_threshold,
        max_entries=settings.cache_max_entries,
        ttl_seconds=settings.cache_ttl_seconds,
    )


_cache = _build_cache()

ENHANCED_SYSTEM_PROMPT = """You are an expert Enterprise Document Q&A Assistant.

Answer questions accurately using ONLY the retrieved document context.
Never fabricate information. Never guess.

RULES:
1. Use retrieve_from_documents tool first for any factual question.
2. If no relevant chunks found in documents, use search_web as fallback.
3. If context does not contain the answer, clearly state: "I don't have
   information about this in the available documents."
4. Always cite sources (document name and relevance score).
5. Be concise. Use bullet points for multi-part answers.
6. If you are uncertain, say so explicitly.

Format: Answer first, then sources, then any caveats.
"""


# ── Graph nodes ───────────────────────────────────────────────────────────────

def node_llm_call(state: AgentState) -> dict:
    """
    LLM call that uses pre-retrieved, reranked context from state.
    If chunks are in state, inject them directly — no tool round-trip.
    If no chunks, let the LLM call tools normally (web search fallback).
    """
    logger.info(f"[Enhanced] LLM call, iteration={state['iterations']}")
    llm = _get_llm()
    llm_with_tools = llm.bind_tools(AGENT_TOOLS)

    messages = [SystemMessage(content=ENHANCED_SYSTEM_PROMPT)]

    if state.get("retrieved_chunks"):
        context_parts = []
        for i, chunk in enumerate(state["retrieved_chunks"], 1):
            score_label = (
                f"cross={chunk['score']:.2f}" if "bi_score" in chunk
                else f"score={chunk['score']:.2f}"
            )
            context_parts.append(
                f"[Context {i}: {chunk['source']} | {score_label}]\n"
                f"{chunk['content']}"
            )
        context_text = "\n\n---\n\n".join(context_parts)
        messages.append(SystemMessage(
            content=(
                f"Retrieved document context:\n\n{context_text}\n\n"
                "Answer the user's question using ONLY this context."
            )
        ))

    messages.extend(list(state["messages"]))
    callbacks = get_callbacks(session_id=state.get("session_id"))
    response = llm_with_tools.invoke(messages, config={"callbacks": callbacks})

    return {
        "messages": [response],
        "iterations": state["iterations"] + 1,
    }


@lru_cache(maxsize=1)
def _build_llm_graph():
    """
    Minimal LangGraph: LLM call → tools (web search) → answer.
    Retrieval is done outside the graph in run_enhanced_agent().
    """
    graph = StateGraph(AgentState)
    graph.add_node("call_model", node_llm_call)
    graph.add_node("tools", ToolNode(AGENT_TOOLS))
    graph.add_node("generate_answer", node_generate_answer)

    graph.set_entry_point("call_model")
    graph.add_conditional_edges(
        "call_model",
        route_after_model,
        {"tools": "tools", "generate_answer": "generate_answer"},
    )
    graph.add_edge("tools", "call_model")
    graph.add_edge("generate_answer", END)

    compiled = graph.compile()
    logger.info("Enhanced LangGraph compiled (retrieval-outside pattern)")
    return compiled


# ── Retrieval helpers ─────────────────────────────────────────────────────────

def _retrieve(query: str, use_query_opt: bool, strategy: str, candidate_k: int) -> list[RetrievedChunk]:
    """Retrieve chunks with optional query optimization."""
    if not use_query_opt:
        return _vector_store.search(query=query, top_k=candidate_k)

    logger.info(f"[Enhanced] Query optimization strategy: {strategy}")
    if strategy == "hyde":
        return hyde_retrieve(query, _vector_store)
    elif strategy == "multi_query":
        return multi_query_retrieve(query, _vector_store)
    elif strategy == "decompose":
        return decompose_and_retrieve(query, _vector_store)
    else:
        return adaptive_retrieve(query, _vector_store)


def _rerank(query: str, chunks: list[RetrievedChunk], reranker_type: str, top_n: int):
    """Rerank chunks using cross-encoder or LLM reranker."""
    if not chunks:
        return [], []

    if reranker_type == "llm":
        logger.info(f"[Enhanced] LLM reranking {len(chunks)} chunks")
        reranked = LLMReranker(top_n=top_n).rerank(query, chunks)
    else:
        logger.info(f"[Enhanced] Cross-encoder reranking {len(chunks)} chunks")
        reranked = _cross_encoder.rerank(query, chunks, top_n=top_n)

    chunks_for_state = [
        {
            "content": r.content,
            "source": r.source,
            "score": r.cross_encoder_score,
            "bi_score": r.bi_encoder_score,
            "final_score": r.final_score,
        }
        for r in reranked
    ]
    chunk_scores = [
        {
            "source": r.source,
            "bi_score": round(r.bi_encoder_score, 3),
            "cross_score": round(r.cross_encoder_score, 3),
            "final_score": round(r.final_score, 3),
            "content_preview": r.content[:200],
        }
        for r in reranked
    ]
    return chunks_for_state, chunk_scores


@openai_retry
def _call_faithfulness_llm(prompt: str) -> str:
    """LLM call for faithfulness scoring, isolated for retry decoration."""
    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0.0,
            api_key=settings.openai_api_key,
        )
    else:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(
            model=settings.llm_model,
            temperature=0.0,
            base_url=settings.ollama_base_url,
        )
    return llm.invoke([HumanMessage(content=prompt)]).content.strip()


def _score_faithfulness(answer: str, chunks_for_state: list[dict]) -> float:
    """
    LLM-as-judge faithfulness score (0.0–1.0).
    Returns -1.0 if the check fails or is skipped.

    INTERVIEW: Why faithfulness matters?
    An LLM can generate plausible-sounding answers that aren't in
    the retrieved context. Faithfulness measures the degree to which
    every claim in the answer is supported by the retrieved chunks.
    Score < threshold → surface a warning to the user.
    Retried up to 4x with exponential backoff on 429/5xx errors.
    """
    if not chunks_for_state:
        return -1.0
    context = "\n\n".join(c["content"] for c in chunks_for_state[:3])
    prompt = (
        "Rate how faithful the following answer is to the provided context.\n"
        "Output ONLY a decimal number from 0.0 (hallucinated) to 1.0 (fully supported).\n\n"
        f"Context:\n{context[:2000]}\n\n"
        f"Answer:\n{answer[:1000]}\n\n"
        "Faithfulness score:"
    )
    try:
        raw = _call_faithfulness_llm(prompt).split()[0]
        score = float(raw)
        return round(max(0.0, min(1.0, score)), 3)
    except Exception as e:
        logger.warning(f"[Enhanced] Faithfulness scoring failed: {e}")
        return -1.0


# ── Public API ────────────────────────────────────────────────────────────────

def run_enhanced_agent(
    query: str,
    pipeline_options: dict | None = None,
    session_id: str | None = None,
) -> dict:
    """
    Full enhanced pipeline with all improvements.

    pipeline_options (all optional — fall back to settings defaults):
      enable_reranking: bool
      reranker_type:    "cross_encoder" | "llm"
      enable_cache:     bool
      enable_query_optimization: bool
      query_strategy:   "adaptive" | "hyde" | "multi_query" | "decompose"
      enable_guardrails: bool

    Returns dict with:
      answer, sources, iterations, error, cache_hit, warnings,
      chunk_scores, faithfulness_score, cache_stats
    """
    session_id = session_id or str(uuid.uuid4())
    opts = pipeline_options or {}

    use_reranking  = opts.get("enable_reranking",   settings.enable_reranking)
    reranker_type  = opts.get("reranker_type",       settings.reranker_type)
    use_cache      = opts.get("enable_cache",         settings.enable_semantic_cache)
    use_query_opt  = opts.get("enable_query_optimization", settings.enable_query_optimization)
    query_strategy = opts.get("query_strategy",      settings.query_optimization_strategy)
    use_guardrails = opts.get("enable_guardrails",   settings.enable_guardrails)

    candidate_k = settings.reranker_candidate_k if use_reranking else settings.retrieval_top_k

    logger.info(
        f"[EnhancedAgent] query='{query[:60]}' | rerank={use_reranking}({reranker_type}) "
        f"cache={use_cache} qopt={use_query_opt}({query_strategy}) guard={use_guardrails}"
    )

    # ── 1. Input guardrails ───────────────────────────────────────
    if use_guardrails:
        is_safe, block_msg = _guardrails.validate_input(query)
        if not is_safe:
            logger.warning(f"[EnhancedAgent] Query blocked: {block_msg}")
            return {
                "answer": f"Query blocked: {block_msg}",
                "sources": [],
                "iterations": 0,
                "error": block_msg,
                "cache_hit": False,
                "warnings": [block_msg],
                "chunk_scores": [],
                "faithfulness_score": -1.0,
                "cache_stats": _cache.get_stats(),
                "session_id": session_id,
                "query_type": "",
            }

    # ── 2. Cache lookup ───────────────────────────────────────────
    if use_cache:
        cached = _cache.get(query)
        if cached:
            logger.info("[EnhancedAgent] Cache hit — returning cached response")
            return {
                "answer": cached.answer,
                "sources": cached.sources,
                "iterations": 0,
                "error": "",
                "cache_hit": True,
                "cache_age_minutes": round(cached.age_minutes, 1),
                "warnings": [],
                "chunk_scores": [],
                "faithfulness_score": -1.0,
                "cache_stats": _cache.get_stats(),
                "session_id": session_id,
                "query_type": "",
            }

    # ── 3. Retrieval ──────────────────────────────────────────────
    retrieved = _retrieve(query, use_query_opt, query_strategy, candidate_k)
    logger.info(f"[EnhancedAgent] Retrieved {len(retrieved)} chunks (candidate_k={candidate_k})")

    # ── 4. Reranking ──────────────────────────────────────────────
    chunk_scores: list[dict] = []
    if use_reranking and len(retrieved) > 3:
        chunks_for_state, chunk_scores = _rerank(
            query, retrieved, reranker_type, settings.retrieval_top_k
        )
    else:
        chunks_for_state = [
            {"content": c.content, "source": c.source_name, "score": c.score}
            for c in retrieved[: settings.retrieval_top_k]
        ]
        chunk_scores = [
            {
                "source": c.source_name,
                "bi_score": round(c.score, 3),
                "cross_score": None,
                "final_score": round(c.score, 3),
                "content_preview": c.content[:200],
            }
            for c in retrieved[: settings.retrieval_top_k]
        ]

    # ── 5. Contextual compression ─────────────────────────────────
    if settings.enable_contextual_compression and chunks_for_state:
        try:
            from src.improvements.retrieval.contextual_compressor import ContextualCompressor
            compressor = ContextualCompressor()
            from src.retrieval.vector_store import RetrievedChunk
            chunk_objs = [
                RetrievedChunk(
                    content=c["content"],
                    source_name=c.get("source", ""),
                    chunk_index=c.get("chunk_index", 0),
                    score=c.get("score", 0.0),
                    metadata=c.get("metadata", {}),
                )
                for c in chunks_for_state
            ]
            compressed = compressor.compress(query, chunk_objs)
            if compressed:
                chunks_for_state = [
                    {"content": c.content, "source": c.source_name,
                     "score": c.score, "metadata": c.metadata}
                    for c in compressed
                ]
                logger.info("[EnhancedAgent] Contextual compression: %d → %d chunks",
                            len(chunk_objs), len(compressed))
        except Exception as e:
            logger.warning("[EnhancedAgent] Contextual compression failed: %s", e)

    # ── 6. LLM graph ──────────────────────────────────────────────
    query_type = _classify_query_type(query)

    conversation_history: list[tuple[str, str]] = []
    if settings.enable_conversational_memory:
        try:
            from src.improvements.memory.conversation_memory import get_memory
            conversation_history = get_memory().get_history(session_id)
        except Exception as e:
            logger.warning("[EnhancedAgent] Failed to load conversation history: %s", e)

    graph = _build_llm_graph()
    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "retrieved_chunks": chunks_for_state,
        "sources": [],
        "answer": "",
        "iterations": 0,
        "error": "",
        "session_id": session_id,
        "query_type": query_type,
        "conversation_history": conversation_history,
    }

    try:
        final_state = graph.invoke(initial_state)
        raw_answer  = final_state.get("answer", "No answer generated")
        sources     = final_state.get("sources", [])
        iterations  = final_state.get("iterations", 0)

    except Exception as e:
        logger.exception(f"[EnhancedAgent] LLM graph failed: {e}")
        return {
            "answer": "An error occurred while processing your query.",
            "sources": [],
            "iterations": 0,
            "error": str(e),
            "cache_hit": False,
            "warnings": [],
            "chunk_scores": chunk_scores,
            "faithfulness_score": -1.0,
            "cache_stats": _cache.get_stats(),
            "session_id": session_id,
            "query_type": query_type,
        }

    # ── 6. Faithfulness scoring ───────────────────────────────────
    faithfulness_score = -1.0
    if settings.enable_faithfulness_check and chunks_for_state:
        faithfulness_score = _score_faithfulness(raw_answer, chunks_for_state)
        logger.info(f"[EnhancedAgent] Faithfulness score: {faithfulness_score}")

    # ── 7. Output guardrails ──────────────────────────────────────
    retrieval_scores = [c.get("final_score") or c.get("score", 0.5) for c in chunks_for_state]
    warnings: list[str] = []
    if use_guardrails:
        clean_answer, warnings = _guardrails.process_output(
            answer=raw_answer,
            retrieval_scores=retrieval_scores or None,
        )
    else:
        clean_answer = raw_answer

    # ── 8. Cache store ────────────────────────────────────────────
    if use_cache:
        _cache.set(query=query, answer=clean_answer, sources=sources)

    return {
        "answer": clean_answer,
        "sources": sources,
        "iterations": iterations,
        "error": "",
        "cache_hit": False,
        "warnings": warnings,
        "chunk_scores": chunk_scores,
        "faithfulness_score": faithfulness_score,
        "cache_stats": _cache.get_stats(),
        "session_id": session_id,
        "query_type": query_type,
    }


def get_cache() -> SemanticCache:
    """Expose cache singleton for API endpoints (stats, clear)."""
    return _cache
