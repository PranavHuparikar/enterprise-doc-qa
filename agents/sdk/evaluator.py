"""
evaluator.py — Multi-strategy answer quality evaluator.

Supports three independent scoring strategies that can be combined:

  keyword   — fast, no LLM needed, works when expected keywords are known
  semantic  — sentence-transformer cosine similarity, needs expected_answer
  llm_judge — Claude grades the answer (most accurate, costs tokens)

All strategies return a float score in [0, 1] and a pass/fail bool.
The run_golden_eval() tool picks the right strategy from EvalConfig.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

from agents.sdk.eval_config import get_eval_config, EvalStrategy


@dataclass
class QuestionResult:
    id: str
    question: str
    category: str
    passed: bool
    score: float
    strategy: str
    answer_preview: str
    sources_count: int
    elapsed_seconds: float
    missing_keywords: list[str]
    error: str = ""
    judge_reasoning: str = ""


def evaluate_answer(
    question: str,
    answer: str,
    item: dict,
    strategy: EvalStrategy,
) -> tuple[bool, float, list[str], str]:
    """
    Evaluate a single answer against the expected result.

    Returns: (passed, score, missing_keywords, judge_reasoning)
    """
    cfg = get_eval_config().eval

    if strategy == "keyword":
        return _keyword_eval(answer, item, cfg.keyword_pass_rate, cfg.min_answer_length)

    if strategy == "semantic":
        return _semantic_eval(answer, item, cfg.semantic_threshold, cfg.min_answer_length)

    if strategy == "llm_judge":
        return _llm_judge_eval(question, answer, item, cfg)

    if strategy == "hybrid":
        kw_pass, kw_score, missing, _ = _keyword_eval(answer, item, cfg.keyword_pass_rate, cfg.min_answer_length)
        sem_pass, sem_score, _, _ = _semantic_eval(answer, item, cfg.semantic_threshold, cfg.min_answer_length)
        score = (kw_score + sem_score) / 2
        return (kw_pass and sem_pass), score, missing, ""

    return False, 0.0, [], f"Unknown strategy: {strategy}"


def _keyword_eval(
    answer: str,
    item: dict,
    pass_rate: float,
    min_length: int,
) -> tuple[bool, float, list[str], str]:
    keywords = item.get("expected_keywords", [])
    if not keywords:
        passed = len(answer) >= min_length
        return passed, 1.0 if passed else 0.0, [], ""

    lower = answer.lower()
    matched = [k for k in keywords if k.lower() in lower]
    missing = [k for k in keywords if k.lower() not in lower]
    score = len(matched) / len(keywords)
    passed = score >= pass_rate and len(answer) >= min_length
    return passed, score, missing, ""


def _semantic_eval(
    answer: str,
    item: dict,
    threshold: float,
    min_length: int,
) -> tuple[bool, float, list[str], str]:
    expected = item.get("expected_answer", "")
    if not expected:
        # No expected answer — fall back to keyword eval
        return _keyword_eval(answer, item, 0.7, min_length)

    if len(answer) < min_length:
        return False, 0.0, [], ""

    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        vecs = _model.encode([answer, expected], normalize_embeddings=True)
        score = float(np.dot(vecs[0], vecs[1]))
        return score >= threshold, score, [], ""
    except ImportError:
        # sentence-transformers not available — fall back to keyword
        return _keyword_eval(answer, item, 0.7, min_length)
    except Exception as e:
        return False, 0.0, [], f"Semantic eval error: {e}"


def _llm_judge_eval(
    question: str,
    answer: str,
    item: dict,
    cfg,
) -> tuple[bool, float, list[str], str]:
    expected = item.get("expected_answer", "")
    keywords = item.get("expected_keywords", [])

    prompt = f"""You are an answer quality judge for a RAG system.

Question: {question}

System Answer: {answer}

{"Expected answer: " + expected if expected else ""}
{"Must contain these concepts: " + ", ".join(keywords) if keywords else ""}

Rate the answer quality from 0.0 (completely wrong/missing) to 1.0 (perfect).
Consider: factual accuracy, completeness, relevance.

Respond with ONLY:
SCORE: <float 0.0-1.0>
REASONING: <one sentence>"""

    try:
        import anthropic, os
        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
        resp = client.messages.create(
            model=cfg.llm_judge_model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp.content[0].text
        score_match = re.search(r"SCORE:\s*([\d.]+)", text)
        reasoning_match = re.search(r"REASONING:\s*(.+)", text)
        score = float(score_match.group(1)) if score_match else 0.5
        score = max(0.0, min(1.0, score))
        reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
        passed = score >= cfg.llm_judge_pass_score
        return passed, score, [], reasoning
    except Exception as e:
        return False, 0.0, [], f"LLM judge error: {e}"


def run_eval(
    dataset_path: Path,
    question_ids: set[str],
    api_cfg,
    eval_strategy: EvalStrategy,
    min_answer_length: int,
) -> dict:
    """
    Core eval runner — project-agnostic.
    Calls the configured API endpoint and scores each answer.
    """
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if question_ids:
        dataset = [q for q in dataset if q.get("id", "") in question_ids]

    results: list[QuestionResult] = []

    for item in dataset:
        question = item.get("question", item.get("query", ""))
        if not question:
            continue

        t0 = time.time()
        error = ""
        answer = ""
        sources_count = 0

        try:
            r = requests.post(
                f"{api_cfg.base_url}{api_cfg.query_endpoint}",
                json={api_cfg.query_field: question},
                timeout=api_cfg.timeout_seconds,
            )
            r.raise_for_status()
            data = r.json()
            answer = data.get(api_cfg.answer_field, "")[:800]
            sources_count = len(data.get(api_cfg.sources_field, []))
        except Exception as e:
            error = str(e)

        elapsed = round(time.time() - t0, 2)
        passed, score, missing, reasoning = evaluate_answer(
            question, answer, item, eval_strategy
        )
        if error:
            passed = False

        results.append(QuestionResult(
            id=item.get("id", f"q-{len(results)}"),
            question=question[:80],
            category=item.get("category", "general"),
            passed=passed,
            score=round(score, 3),
            strategy=eval_strategy,
            answer_preview=answer[:200],
            sources_count=sources_count,
            elapsed_seconds=elapsed,
            missing_keywords=missing,
            error=error,
            judge_reasoning=reasoning,
        ))

    passed_count = sum(1 for r in results if r.passed)
    total = len(results)
    return {
        "total": total,
        "passed": passed_count,
        "failed": total - passed_count,
        "pass_rate": round(passed_count / total, 3) if total else 0,
        "strategy": eval_strategy,
        "results": [vars(r) for r in results],
    }
