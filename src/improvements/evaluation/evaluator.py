"""
evaluator.py — RAG Evaluation Framework.

═══════════════════════════════════════════════════════════════════
PROBLEM THIS SOLVES:
How do you know if your RAG system is good?
Without evaluation, you're guessing. Evaluation gives you:
1. Baseline metrics before improvements
2. Validation that changes actually helped (not hurt)
3. Regression detection — catching when new code breaks retrieval
4. Hard numbers to quote in interviews and to stakeholders

INTERVIEW IMPACT STATEMENT:
"I built an evaluation framework to measure three things:
faithfulness (is the answer grounded in the retrieved context?),
answer relevance (does the answer actually address the question?),
and context recall (did we retrieve the right chunks?).
This let me prove that my query optimization improved recall
from X% to Y%, and reranking improved precision from A% to B%."

THE THREE KEY RAG METRICS:
━━━━━━━━━━━━━━━━━━━━━━━━━
1. FAITHFULNESS: Is the answer supported by retrieved context?
   Score = 0.0 (hallucinated) to 1.0 (fully grounded)
   Measures: Does the LLM stick to what the documents say?

2. ANSWER RELEVANCE: Does the answer address the question?
   Score = 0.0 (off-topic) to 1.0 (directly answers question)
   Measures: Quality of the generation step

3. CONTEXT RECALL: Did retrieval find the right chunks?
   Score = 0.0 (missed everything) to 1.0 (found all relevant chunks)
   Measures: Quality of the retrieval step

RAGAS Framework:
These metrics are inspired by the RAGAS paper (Es et al., 2023)
"RAGAS: Automated Evaluation of Retrieval Augmented Generation"
We implement a simplified version that works with local LLMs.
═══════════════════════════════════════════════════════════════════
"""

import json
import re
from dataclasses import dataclass, field
from typing import Optional
from statistics import mean

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


# ── Data Models ───────────────────────────────────────────────────────────────

@dataclass
class EvalSample:
    """
    One ground-truth Q&A pair for evaluation.

    INTERVIEW: Where do you get ground-truth data?
    Options:
    1. Human annotation (gold standard, expensive)
    2. LLM-generated synthetic Q&A pairs from your documents
    3. Existing FAQs or documentation Q&A pairs
    4. Expert review of sampled system outputs

    For this demo: generate synthetic pairs using the LLM itself
    (see generate_eval_dataset() below).
    """
    question: str
    ground_truth_answer: str       # What the correct answer should be
    ground_truth_context: str = "" # The document text that contains the answer


@dataclass
class EvalResult:
    """Results for a single evaluated sample."""
    question: str
    generated_answer: str
    retrieved_context: str
    faithfulness_score: float      # 0-1: Is answer grounded in context?
    answer_relevance_score: float  # 0-1: Does answer address the question?
    context_recall_score: float    # 0-1: Did retrieval find relevant content?

    @property
    def overall_score(self) -> float:
        """Weighted average of all three metrics."""
        return (
            0.4 * self.faithfulness_score +
            0.3 * self.answer_relevance_score +
            0.3 * self.context_recall_score
        )


@dataclass
class EvalReport:
    """Aggregate evaluation report across all samples."""
    samples_evaluated: int
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_context_recall: float
    avg_overall: float
    individual_results: list[EvalResult] = field(default_factory=list)
    notes: str = ""

    def __str__(self) -> str:
        return (
            f"\n{'='*50}\n"
            f"RAG EVALUATION REPORT\n"
            f"{'='*50}\n"
            f"Samples evaluated:    {self.samples_evaluated}\n"
            f"Faithfulness:         {self.avg_faithfulness:.3f} "
            f"({'✓ Good' if self.avg_faithfulness > 0.7 else '✗ Needs work'})\n"
            f"Answer Relevance:     {self.avg_answer_relevance:.3f} "
            f"({'✓ Good' if self.avg_answer_relevance > 0.7 else '✗ Needs work'})\n"
            f"Context Recall:       {self.avg_context_recall:.3f} "
            f"({'✓ Good' if self.avg_context_recall > 0.7 else '✗ Needs work'})\n"
            f"{'─'*50}\n"
            f"Overall Score:        {self.avg_overall:.3f}\n"
            f"{'='*50}\n"
        )


# ── LLM-as-Judge Prompts ──────────────────────────────────────────────────────

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_template("""
You are an expert evaluator. Assess whether the given ANSWER is faithfully
supported by the CONTEXT. An answer is faithful if all its claims can be
traced back to the context and nothing is fabricated.

Context: {context}

Answer: {answer}

Instructions:
- Score 1.0 if every claim in the answer is directly supported by the context
- Score 0.5 if most claims are supported but some seem inferred or added
- Score 0.0 if the answer contains claims not found in the context (hallucination)

Output ONLY a JSON object: {{"score": 0.0, "reason": "brief explanation"}}
""")

ANSWER_RELEVANCE_PROMPT = ChatPromptTemplate.from_template("""
You are an expert evaluator. Assess whether the ANSWER directly and
completely addresses the QUESTION.

Question: {question}

Answer: {answer}

Instructions:
- Score 1.0 if the answer directly and completely addresses the question
- Score 0.5 if the answer partially addresses the question or is vague
- Score 0.0 if the answer is off-topic or doesn't address the question

Output ONLY a JSON object: {{"score": 0.0, "reason": "brief explanation"}}
""")

CONTEXT_RECALL_PROMPT = ChatPromptTemplate.from_template("""
You are an expert evaluator. Assess whether the RETRIEVED CONTEXT contains
the information needed to answer the QUESTION based on the GROUND TRUTH.

Question: {question}
Ground Truth Answer: {ground_truth}
Retrieved Context: {context}

Instructions:
- Score 1.0 if the retrieved context contains all information needed
- Score 0.5 if the context contains partial information
- Score 0.0 if the context is missing key information to answer the question

Output ONLY a JSON object: {{"score": 0.0, "reason": "brief explanation"}}
""")

GENERATE_QA_PROMPT = ChatPromptTemplate.from_template("""
Read the following document passage and generate {n_questions} diverse
question-answer pairs that can be answered from this passage.

Requirements:
- Questions should be specific and answerable from the passage
- Answers should be 1-3 sentences, directly from the passage
- Cover different aspects of the passage
- Mix factual, conceptual, and explanatory questions

Passage:
{passage}

Output ONLY a JSON array:
[
  {{"question": "...", "answer": "..."}},
  ...
]
""")


# ── Evaluator ─────────────────────────────────────────────────────────────────

class RAGEvaluator:
    """
    LLM-as-judge evaluator for RAG quality metrics.

    INTERVIEW: What is LLM-as-judge?
    We use a (possibly different) LLM to score the quality of outputs
    from our RAG system. The judge LLM reads:
    - The question
    - The retrieved context
    - The generated answer
    and produces a numerical score with reasoning.

    This is the approach used by RAGAS, LangSmith, and most
    production RAG evaluation systems. It scales better than
    human annotation and correlates well with human judgments.

    Important: The judge LLM should ideally be different from
    (or more capable than) the generation LLM to avoid bias.
    In production: use GPT-4o as judge even if generation uses a smaller model.
    """

    def __init__(self):
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            if settings.llm_provider == "ollama":
                from langchain_ollama import ChatOllama
                self._llm = ChatOllama(
                    model=settings.llm_model,
                    temperature=0.0,  # Deterministic scoring
                    base_url=settings.ollama_base_url,
                )
            else:
                from langchain_openai import ChatOpenAI
                self._llm = ChatOpenAI(
                    model=settings.llm_model,
                    temperature=0.0,
                    api_key=settings.openai_api_key,
                )
        return self._llm

    def _score_with_llm(self, prompt: ChatPromptTemplate, inputs: dict) -> float:
        """
        Run a scoring prompt and parse the float score from LLM output.
        Falls back to 0.5 on parse failure.
        """
        chain = prompt | self._get_llm() | StrOutputParser()
        try:
            raw = chain.invoke(inputs).strip()
            # Strip markdown fences if present
            raw = raw.strip("```json").strip("```").strip()
            result = json.loads(raw)
            score = float(result.get("score", 0.5))
            return max(0.0, min(1.0, score))  # Clamp to [0,1]
        except Exception as e:
            logger.warning(f"Score parsing failed: {e}. Returning 0.5")
            return 0.5

    def score_faithfulness(self, answer: str, context: str) -> float:
        """
        Score: Is the answer grounded in the retrieved context?

        INTERVIEW: Why is faithfulness the most important metric?
        Unfaithful answers are hallucinations — the LLM fabricated
        information not in the documents. In enterprise settings,
        this is a critical failure. A user might make business
        decisions based on fabricated "facts."

        Low faithfulness → tighten the system prompt:
        "Answer ONLY from the provided context. If the context
        doesn't contain the answer, say 'I don't know'."
        """
        return self._score_with_llm(
            FAITHFULNESS_PROMPT,
            {"context": context[:3000], "answer": answer},
        )

    def score_answer_relevance(self, question: str, answer: str) -> float:
        """
        Score: Does the answer actually address the question?

        Low answer relevance → LLM is going off-topic.
        Fix: Improve system prompt, add "address the exact question asked".
        """
        return self._score_with_llm(
            ANSWER_RELEVANCE_PROMPT,
            {"question": question, "answer": answer},
        )

    def score_context_recall(
        self,
        question: str,
        retrieved_context: str,
        ground_truth: str,
    ) -> float:
        """
        Score: Did retrieval find the right information?

        Low context recall → retrieval is failing.
        Fixes to try:
        1. Adjust chunk size (smaller = more specific)
        2. Try HyDE or multi-query expansion
        3. Lower the score threshold
        4. Add reranking

        INTERVIEW: Context recall requires ground truth.
        You can't compute it without knowing what the right answer is.
        This is why building a ground-truth eval set is so important.
        """
        return self._score_with_llm(
            CONTEXT_RECALL_PROMPT,
            {
                "question": question,
                "ground_truth": ground_truth,
                "context": retrieved_context[:3000],
            },
        )

    def evaluate_sample(
        self,
        sample: EvalSample,
        generated_answer: str,
        retrieved_context: str,
    ) -> EvalResult:
        """Evaluate one Q&A sample across all three metrics."""
        logger.info(f"Evaluating: '{sample.question[:60]}'")

        faithfulness = self.score_faithfulness(generated_answer, retrieved_context)
        relevance = self.score_answer_relevance(sample.question, generated_answer)
        recall = self.score_context_recall(
            sample.question,
            retrieved_context,
            sample.ground_truth_answer,
        )

        result = EvalResult(
            question=sample.question,
            generated_answer=generated_answer,
            retrieved_context=retrieved_context,
            faithfulness_score=faithfulness,
            answer_relevance_score=relevance,
            context_recall_score=recall,
        )
        logger.info(
            f"Scores → faithfulness={faithfulness:.2f}, "
            f"relevance={relevance:.2f}, recall={recall:.2f}, "
            f"overall={result.overall_score:.2f}"
        )
        return result

    def evaluate_dataset(
        self,
        samples: list[EvalSample],
        generated_answers: list[str],
        retrieved_contexts: list[str],
    ) -> EvalReport:
        """
        Evaluate the full dataset and produce an aggregate report.

        INTERVIEW: How do you run this in practice?
        1. Build a golden eval set: 20-50 Q&A pairs from your documents
        2. Run the full RAG pipeline on each question
        3. Run evaluate_dataset() to score all results
        4. Check report: if faithfulness < 0.7, work on prompt/grounding
           if recall < 0.7, work on retrieval (chunking, HyDE, reranking)
           if relevance < 0.7, work on generation prompt
        5. Make a change, re-run, compare scores
        """
        assert len(samples) == len(generated_answers) == len(retrieved_contexts), \
            "All lists must have the same length"

        results = []
        for sample, answer, context in zip(samples, generated_answers, retrieved_contexts):
            result = self.evaluate_sample(sample, answer, context)
            results.append(result)

        report = EvalReport(
            samples_evaluated=len(results),
            avg_faithfulness=mean(r.faithfulness_score for r in results),
            avg_answer_relevance=mean(r.answer_relevance_score for r in results),
            avg_context_recall=mean(r.context_recall_score for r in results),
            avg_overall=mean(r.overall_score for r in results),
            individual_results=results,
        )

        logger.info(str(report))
        return report

    def generate_eval_dataset(
        self,
        document_chunks: list[str],
        n_questions_per_chunk: int = 2,
        max_chunks: int = 10,
    ) -> list[EvalSample]:
        """
        Auto-generate a ground-truth eval dataset from document chunks.

        INTERVIEW: Why generate synthetic eval data?
        Human annotation is expensive and slow. LLM-generated Q&A pairs
        from the actual document text give us ground truth that is:
        - Guaranteed answerable from the documents
        - Diverse (covers different chunks and topics)
        - Fast to generate (minutes, not days)

        Quality consideration: synthetic evals catch regression but may
        miss edge cases that humans would catch. Use both for production.
        """
        llm = self._get_llm()
        chain = (
            ChatPromptTemplate.from_template(GENERATE_QA_PROMPT.messages[0].prompt.template)
            | llm
            | StrOutputParser()
        )

        samples = []
        chunks_to_use = document_chunks[:max_chunks]

        for i, chunk in enumerate(chunks_to_use):
            logger.info(f"Generating Q&A pairs for chunk {i+1}/{len(chunks_to_use)}")
            try:
                raw = chain.invoke({
                    "passage": chunk[:1500],
                    "n_questions": n_questions_per_chunk,
                })
                raw = raw.strip().strip("```json").strip("```").strip()
                pairs = json.loads(raw)

                for pair in pairs:
                    if "question" in pair and "answer" in pair:
                        samples.append(EvalSample(
                            question=pair["question"],
                            ground_truth_answer=pair["answer"],
                            ground_truth_context=chunk,
                        ))
            except Exception as e:
                logger.warning(f"Failed to generate Q&A for chunk {i}: {e}")

        logger.info(f"Generated {len(samples)} eval samples from {len(chunks_to_use)} chunks")
        return samples
