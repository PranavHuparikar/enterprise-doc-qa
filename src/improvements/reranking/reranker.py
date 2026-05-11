"""
reranker.py — Cross-encoder reranking for improved retrieval precision.

═══════════════════════════════════════════════════════════════════
PROBLEM THIS SOLVES:
Bi-encoder (sentence-transformer) retrieval is fast but imprecise.
It encodes query and document SEPARATELY, then compares embeddings.
The comparison is approximate — the model never "sees" query and
document together during encoding.

Cross-encoder reranking encodes query+document JOINTLY. The model
sees both texts simultaneously and produces a relevance score.
This is much more accurate but slower — O(k) inference calls
where k = number of chunks to rerank.

The industry-standard approach:
┌─────────────────────────────────────────────────────────┐
│ STAGE 1: Bi-encoder retrieval   (fast, top-50 chunks)  │
│          Embedding similarity — approximate but fast    │
│                         ↓                              │
│ STAGE 2: Cross-encoder reranking (slower, top-5 final) │
│          Joint query+doc scoring — accurate but slow    │
└─────────────────────────────────────────────────────────┘

This is called a "two-stage retrieval pipeline" or
"retrieve-then-rerank" pattern.

INTERVIEW IMPACT STATEMENT:
"After implementing reranking, the precision of my top-5 results
improved significantly. The reranker correctly demotes chunks that
are topically related but don't actually answer the question —
something the bi-encoder misses because it only sees vocabulary
overlap, not semantic relevance in context."

NUMBERS TO CITE (from literature):
- Cross-encoder reranking improves NDCG@10 by 8-15% over bi-encoder alone
- Retrieval precision (P@5) improves from ~65% to ~82% in typical RAG benchmarks
- Latency cost: ~50-200ms additional per query for k=20 chunks
═══════════════════════════════════════════════════════════════════
"""

from dataclasses import dataclass
from typing import Optional

from src.retrieval.vector_store import RetrievedChunk
from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class RankedChunk:
    """
    A chunk after reranking, with both original bi-encoder score
    and new cross-encoder relevance score.

    INTERVIEW: Why keep both scores?
    In production you might want to blend them: final_score = α * bi_score + (1-α) * cross_score
    Also useful for debugging — if bi_score is high but cross_score is low,
    that chunk is topically related but not actually answering the question.
    """
    content: str
    source: str
    chunk_index: int
    bi_encoder_score: float    # Original cosine similarity from vector search
    cross_encoder_score: float # Reranker relevance score (higher = more relevant)
    metadata: dict

    @property
    def final_score(self) -> float:
        """Blend bi-encoder and cross-encoder scores."""
        return 0.3 * self.bi_encoder_score + 0.7 * self.cross_encoder_score


class CrossEncoderReranker:
    """
    Reranks retrieved chunks using a cross-encoder model.

    Model choices:
    - cross-encoder/ms-marco-MiniLM-L-6-v2: Fast, good quality, ~25MB
      Best for production — low latency, runs on CPU
    - cross-encoder/ms-marco-electra-base: Higher quality, ~110MB
      Better accuracy, use if latency allows
    - BAAI/bge-reranker-base: Strong multilingual option

    INTERVIEW: Why MS-MARCO models specifically?
    MS-MARCO (Microsoft MAchine Reading COmprehension) is a large
    dataset of real Bing search queries + relevant passages.
    Models trained on it learn "what makes a passage relevant to
    a real-world question" — exactly what we need for Q&A retrieval.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n: int = 5,
    ):
        self.model_name = model_name
        self.top_n = top_n
        self._model = None  # Lazy load
        logger.info(f"CrossEncoderReranker configured: {model_name}, top_n={top_n}")

    def _load_model(self):
        """Lazy-load the cross-encoder model on the best available device."""
        if self._model is None:
            logger.info(f"Loading cross-encoder model: {self.model_name}")
            try:
                import torch
                from sentence_transformers import CrossEncoder
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = CrossEncoder(self.model_name, device=device)
                logger.info(f"Cross-encoder model loaded on {device}")
            except ImportError:
                raise ImportError(
                    "sentence-transformers required. "
                    "Run: pip install sentence-transformers"
                )

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: Optional[int] = None,
    ) -> list[RankedChunk]:
        """
        Rerank retrieved chunks by joint query-document relevance.

        Process:
        1. Form (query, chunk_text) pairs for all chunks
        2. Feed ALL pairs through cross-encoder in one batch
        3. Get one relevance score per pair
        4. Sort chunks by score descending
        5. Return top_n chunks

        INTERVIEW: Why batch all pairs at once?
        Cross-encoder inference has fixed overhead per call.
        Batching 20 pairs takes ~2x time of 1 pair, not 20x.
        Always batch for efficiency.

        Args:
            query: The user's original question
            chunks: Bi-encoder retrieval results (candidate set)
            top_n: How many reranked results to return

        Returns:
            List of RankedChunk sorted by cross_encoder_score descending
        """
        if not chunks:
            return []

        self._load_model()
        n = top_n or self.top_n

        logger.info(f"[Reranker] Reranking {len(chunks)} chunks for: '{query[:60]}'")

        # Build (query, document) pairs for batch scoring
        pairs = [(query, chunk.content) for chunk in chunks]

        # Score all pairs in one batch call
        # Returns numpy array of float scores (higher = more relevant)
        scores = self._model.predict(pairs, show_progress_bar=False)

        # Combine original chunks with new scores
        ranked = [
            RankedChunk(
                content=chunk.content,
                source=chunk.source_name,
                chunk_index=chunk.chunk_index,
                bi_encoder_score=chunk.score,
                cross_encoder_score=float(score),
                metadata=chunk.metadata,
            )
            for chunk, score in zip(chunks, scores)
        ]

        # Sort by cross-encoder score (primary) descending
        ranked.sort(key=lambda r: r.cross_encoder_score, reverse=True)

        top_ranked = ranked[:n]

        # Log score comparison for debugging/interview demo
        for i, r in enumerate(top_ranked[:3]):
            logger.debug(
                f"[Reranker] Rank {i+1}: "
                f"bi={r.bi_encoder_score:.3f} → cross={r.cross_encoder_score:.3f} | "
                f"{r.source} | {r.content[:60]}..."
            )

        logger.info(
            f"[Reranker] {len(chunks)} chunks → top {len(top_ranked)} after reranking"
        )
        return top_ranked


class LLMReranker:
    """
    LLM-based reranker as an alternative to cross-encoder.

    Uses the LLM itself to score relevance of each chunk.

    INTERVIEW: Cross-encoder vs LLM reranker — which to use?

    Cross-encoder:
    ✓ Fast (50-200ms for 20 chunks)
    ✓ Deterministic
    ✓ Cheap (local model, no API cost)
    ✗ Less capable than large LLMs

    LLM reranker:
    ✓ Much more capable (GPT-4 understands nuance better)
    ✓ Can explain WHY it ranked a chunk highly
    ✗ Slow (one LLM call per chunk OR large batch prompt)
    ✗ Expensive (API tokens)
    ✗ Non-deterministic

    Rule of thumb:
    - For local/offline systems: cross-encoder
    - When accuracy is paramount and latency is acceptable: LLM reranker
    - For production at scale: cross-encoder (cost and latency)
    """

    RELEVANCE_PROMPT = """Rate the relevance of the following passage for answering the question.
Output ONLY a number from 0.0 (completely irrelevant) to 1.0 (perfectly answers the question).

Question: {query}

Passage: {passage}

Relevance score (0.0 to 1.0):"""

    def __init__(self, top_n: int = 5):
        self.top_n = top_n

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: Optional[int] = None,
    ) -> list[RankedChunk]:
        """
        Rerank using LLM relevance scoring.
        Scores chunks in parallel to reduce latency.
        """
        if not chunks:
            return []

        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        llm = self._get_llm()
        chain = (
            ChatPromptTemplate.from_template(self.RELEVANCE_PROMPT)
            | llm
            | StrOutputParser()
        )

        def _score_chunk(chunk: RetrievedChunk) -> RankedChunk:
            try:
                score_str = chain.invoke({
                    "query": query,
                    "passage": chunk.content[:500],
                }).strip()
                score = float(score_str.split()[0])
                score = max(0.0, min(1.0, score))
            except Exception:
                score = chunk.score
            return RankedChunk(
                content=chunk.content,
                source=chunk.source_name,
                chunk_index=chunk.chunk_index,
                bi_encoder_score=chunk.score,
                cross_encoder_score=score,
                metadata=chunk.metadata,
            )

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(len(chunks), 8)) as ex:
            ranked = list(ex.map(_score_chunk, chunks))

        ranked.sort(key=lambda r: r.cross_encoder_score, reverse=True)
        n = top_n or self.top_n
        return ranked[:n]

    def _get_llm(self):
        if settings.llm_provider == "ollama":
            from langchain_ollama import ChatOllama
            return ChatOllama(
                model=settings.llm_model,
                temperature=0.0,  # Deterministic scoring
                base_url=settings.ollama_base_url,
            )
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.llm_model,
            temperature=0.0,
            api_key=settings.openai_api_key,
        )
