"""
crag.py — Corrective RAG (CRAG) chunk grading and fallback.

PROBLEM THIS SOLVES:
Standard RAG retrieves the top-k chunks and passes ALL of them to the LLM,
even if some are completely off-topic. This is the "garbage in, garbage out"
problem: a 500-token irrelevant chunk dilutes the 50 tokens that actually
answer the question.

WHAT CRAG DOES:
For each retrieved chunk, ask the LLM: "Is this chunk relevant to the query?"
- Grade: "relevant" | "irrelevant" | "ambiguous"
- Drop irrelevant chunks entirely
- Keep relevant chunks as-is
- Keep ambiguous chunks but mark them for the answer node

If too few chunks survive (< min_relevant_chunks), fall back to web search.
This prevents the agent from hallucinating when the document collection
doesn't contain the answer.

DECISION FLOW:
    retrieved chunks
        → grade each chunk (LLM call)
        → filter by grade
        → if enough relevant chunks: proceed with those
        → if too few: signal "needs_web_search" to the agent

INTERVIEW TALKING POINT:
"CRAG adds a quality gate between retrieval and generation. Without it,
the LLM has to figure out which chunks to ignore — sometimes it does,
sometimes it hallucinates from irrelevant context. CRAG externalises
that judgment into an explicit, inspectable grading step."

Paper: Shi et al., 2024 "Corrective Retrieval Augmented Generation" (USTC)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.retrieval.vector_store import RetrievedChunk
from src.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

Grade = Literal["relevant", "irrelevant", "ambiguous"]

_GRADE_PROMPT = ChatPromptTemplate.from_template("""
You are a relevance judge. Determine whether the document chunk is useful
for answering the query.

Respond with EXACTLY one of these words:
- relevant    (chunk directly answers or strongly supports the query)
- irrelevant  (chunk is unrelated to the query)
- ambiguous   (chunk has partial overlap; might be useful)

Query: {query}

Document chunk:
{chunk}

Grade:
""")


@dataclass
class GradedChunk:
    chunk: RetrievedChunk
    grade: Grade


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


class CRAGFilter:
    """
    Grades retrieved chunks and filters out irrelevant ones.

    Usage:
        crag = CRAGFilter()
        result = crag.filter(query, chunks)
        if result.needs_web_search:
            # fall back to web
        else:
            use result.chunks for answer generation
    """

    def __init__(self) -> None:
        self._llm = _get_llm()
        self._chain = _GRADE_PROMPT | self._llm | StrOutputParser()

    @dataclass
    class Result:
        chunks: list[RetrievedChunk]
        graded: list[GradedChunk]
        needs_web_search: bool

    def filter(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        min_relevant_chunks: int = 1,
    ) -> "CRAGFilter.Result":
        """
        Grade and filter chunks, decide if web fallback is needed.

        Args:
            query: The user query.
            chunks: Retrieved chunks from vector store.
            min_relevant_chunks: If fewer than this many chunks survive,
                                  signal needs_web_search=True.

        Returns:
            CRAGFilter.Result with filtered chunks and web-search signal.
        """
        if not chunks:
            return self.Result(chunks=[], graded=[], needs_web_search=True)

        def _grade_one(chunk: RetrievedChunk) -> GradedChunk:
            try:
                raw = self._chain.invoke({
                    "query": query,
                    "chunk": chunk.content[:800],
                }).strip().lower()
                if "irrelevant" in raw:
                    grade: Grade = "irrelevant"
                elif "ambiguous" in raw:
                    grade = "ambiguous"
                else:
                    grade = "relevant"
            except Exception as e:
                logger.warning("CRAG grading failed for chunk from %s: %s", chunk.source_name, e)
                grade = "ambiguous"
            logger.debug("CRAG grade=%s | source=%s | score=%.3f", grade, chunk.source_name, chunk.score)
            return GradedChunk(chunk=chunk, grade=grade)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(len(chunks), 8)) as ex:
            graded: list[GradedChunk] = list(ex.map(_grade_one, chunks))

        # Keep relevant + ambiguous; drop irrelevant
        kept = [g.chunk for g in graded if g.grade != "irrelevant"]
        relevant_count = sum(1 for g in graded if g.grade == "relevant")

        needs_web = relevant_count < min_relevant_chunks
        if needs_web:
            logger.info(
                "CRAG: only %d relevant chunk(s) — triggering web search fallback",
                relevant_count,
            )
        else:
            logger.info(
                "CRAG: %d/%d chunks passed (%d relevant, %d ambiguous)",
                len(kept), len(chunks), relevant_count,
                len(kept) - relevant_count,
            )

        return self.Result(chunks=kept, graded=graded, needs_web_search=needs_web)
