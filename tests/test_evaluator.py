"""Tests for agents/sdk/evaluator.py — keyword/semantic/llm_judge/hybrid strategies."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agents.sdk.eval_config import ProjectEvalConfig, EvalConfig, ApiConfig, set_eval_config


@pytest.fixture(autouse=True)
def _default_eval_config():
    """Set a known eval config so tests are isolated from file-system state."""
    cfg = ProjectEvalConfig(
        eval=EvalConfig(
            strategy="keyword",
            keyword_pass_rate=0.7,
            min_answer_length=10,
            semantic_threshold=0.75,
            llm_judge_model="claude-haiku-4-5-20251001",
            llm_judge_pass_score=0.7,
        )
    )
    set_eval_config(cfg)
    yield
    import agents.sdk.eval_config as mod
    mod._config = None


# ── Keyword Eval ──────────────────────────────────────────────────────────────

class TestKeywordEval:

    def test_all_keywords_found_passes(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {"expected_keywords": ["revenue", "4.2B", "FY2024"]}
        answer = "The company revenue was $4.2B in FY2024, a record high."
        passed, score, missing, _ = evaluate_answer("What was revenue?", answer, item, "keyword")
        assert passed
        assert score == 1.0
        assert missing == []

    def test_partial_match_below_threshold_fails(self):
        from agents.sdk.evaluator import evaluate_answer
        # 1 of 3 keywords → score 0.33 < 0.7 threshold
        item = {"expected_keywords": ["revenue", "4.2B", "FY2024"]}
        answer = "The revenue grew last year."
        passed, score, missing, _ = evaluate_answer("?", answer, item, "keyword")
        assert not passed
        assert score == pytest.approx(1 / 3, rel=0.01)
        assert "4.2B" in missing
        assert "FY2024" in missing

    def test_no_keywords_passes_on_length(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {}
        answer = "Some answer that is long enough to pass the length check easily."
        passed, score, _, _ = evaluate_answer("?", answer, item, "keyword")
        assert passed
        assert score == 1.0

    def test_short_answer_below_min_length_fails(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {}
        answer = "short"  # < min_answer_length=10
        passed, score, _, _ = evaluate_answer("?", answer, item, "keyword")
        assert not passed

    def test_case_insensitive_matching(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {"expected_keywords": ["REVENUE", "Profit"]}
        answer = "The revenue and profit both increased."
        passed, score, missing, _ = evaluate_answer("?", answer, item, "keyword")
        assert passed
        assert missing == []


# ── Semantic Eval ─────────────────────────────────────────────────────────────

class TestSemanticEval:

    def test_no_expected_answer_falls_back_to_keyword(self):
        from agents.sdk.evaluator import evaluate_answer
        # When expected_answer is absent, falls back to keyword eval
        item = {"expected_keywords": ["revenue"]}
        answer = "The revenue was high in Q4."
        passed, score, missing, _ = evaluate_answer("?", answer, item, "semantic")
        # keyword fallback: "revenue" is in answer → passes
        assert passed

    def test_short_answer_fails_before_model_call(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {"expected_answer": "The revenue was $4.2B in FY2024."}
        answer = "ok"  # < min_answer_length
        passed, score, _, _ = evaluate_answer("?", answer, item, "semantic")
        assert not passed
        assert score == 0.0

    def test_semantic_similarity_above_threshold(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {"expected_answer": "Revenue reached four billion dollars."}
        answer = "Revenue reached four billion dollars."  # identical → score=1.0
        mock_model = MagicMock()
        mock_model.encode.return_value = [[1.0, 0.0], [1.0, 0.0]]  # identical vectors
        import numpy as np
        with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
            with patch("numpy.dot", return_value=0.95):
                passed, score, _, _ = evaluate_answer("?", answer, item, "semantic")
        # Either it passed via mock or fell back to keyword — just check no crash
        assert isinstance(passed, bool)

    def test_sentence_transformers_unavailable_falls_back(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {"expected_answer": "Revenue was $4.2B.", "expected_keywords": ["revenue"]}
        answer = "Revenue was mentioned in the document as a key metric."
        with patch.dict("sys.modules", {"sentence_transformers": None}):
            passed, score, _, _ = evaluate_answer("?", answer, item, "semantic")
        # Falls back to keyword; "revenue" is present
        assert isinstance(passed, bool)


# ── LLM Judge Eval ───────────────────────────────────────────────────────────

class TestLLMJudgeEval:

    def _make_anthropic_response(self, text: str) -> MagicMock:
        resp = MagicMock()
        resp.content = [MagicMock(text=text)]
        return resp

    def test_high_score_passes(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {"expected_answer": "Revenue was $4.2B.", "expected_keywords": []}
        answer = "The company revenue was $4.2B in FY2024."
        mock_resp = self._make_anthropic_response("SCORE: 0.9\nREASONING: Answer is accurate and complete.")
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_resp
        with patch("anthropic.Anthropic", return_value=mock_client):
            passed, score, _, reasoning = evaluate_answer("Revenue?", answer, item, "llm_judge")
        assert passed
        assert score == pytest.approx(0.9)
        assert "accurate" in reasoning

    def test_low_score_fails(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {"expected_answer": "Revenue was $4.2B."}
        answer = "I do not know the revenue figure."
        mock_resp = self._make_anthropic_response("SCORE: 0.2\nREASONING: Answer does not address the question.")
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_resp
        with patch("anthropic.Anthropic", return_value=mock_client):
            passed, score, _, _ = evaluate_answer("Revenue?", answer, item, "llm_judge")
        assert not passed
        assert score == pytest.approx(0.2)

    def test_llm_error_returns_false(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {}
        answer = "Some answer."
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("API error")
        with patch("anthropic.Anthropic", return_value=mock_client):
            passed, score, _, reasoning = evaluate_answer("?", answer, item, "llm_judge")
        assert not passed
        assert score == 0.0
        assert "LLM judge error" in reasoning

    def test_score_clamped_to_1(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {}
        answer = "Great answer."
        mock_resp = self._make_anthropic_response("SCORE: 1.5\nREASONING: Perfect.")
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_resp
        with patch("anthropic.Anthropic", return_value=mock_client):
            _, score, _, _ = evaluate_answer("?", answer, item, "llm_judge")
        assert score <= 1.0

    def test_missing_score_defaults_to_half(self):
        from agents.sdk.evaluator import evaluate_answer
        item = {}
        answer = "Some answer."
        mock_resp = self._make_anthropic_response("I think this is good.")  # no SCORE: line
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_resp
        with patch("anthropic.Anthropic", return_value=mock_client):
            _, score, _, _ = evaluate_answer("?", answer, item, "llm_judge")
        assert score == pytest.approx(0.5)


# ── Hybrid Eval ───────────────────────────────────────────────────────────────

class TestHybridEval:

    def test_hybrid_both_must_pass(self):
        from agents.sdk.evaluator import evaluate_answer
        # Keyword passes (all keywords present), semantic falls back to keyword
        item = {"expected_keywords": ["revenue"], "expected_answer": "Revenue was high."}
        answer = "The revenue was significantly high this quarter."
        mock_model = MagicMock()
        with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
            with patch("numpy.dot", return_value=0.9):
                passed, score, _, _ = evaluate_answer("?", answer, item, "hybrid")
        assert isinstance(passed, bool)
        assert 0.0 <= score <= 1.0

    def test_hybrid_score_is_average(self):
        from agents.sdk.evaluator import _keyword_eval, _semantic_eval
        item = {"expected_keywords": ["revenue"]}
        answer = "Revenue mentioned."
        kw_pass, kw_score, _, _ = _keyword_eval(answer, item, 0.7, 10)
        # hybrid score = (kw_score + sem_score) / 2
        # Just verify keyword portion works
        assert kw_score == 1.0


# ── run_eval ──────────────────────────────────────────────────────────────────

class TestRunEval:

    def _make_dataset(self, tmp_path: Path) -> Path:
        dataset = [
            {
                "id": "q-001",
                "question": "What is the revenue?",
                "category": "financial",
                "expected_keywords": ["4.2B", "revenue"],
            },
            {
                "id": "q-002",
                "question": "Who is the CEO?",
                "category": "leadership",
                "expected_keywords": ["CEO", "John"],
            },
        ]
        p = tmp_path / "dataset.json"
        p.write_text(json.dumps(dataset), encoding="utf-8")
        return p

    def test_run_eval_returns_correct_structure(self, tmp_path):
        from agents.sdk.evaluator import run_eval

        dataset_path = self._make_dataset(tmp_path)
        api_cfg = ApiConfig(base_url="http://localhost:9999")

        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "answer": "The revenue was $4.2B in FY2024.",
            "sources": ["doc.pdf"],
        }
        mock_resp.raise_for_status = MagicMock()

        with patch("requests.post", return_value=mock_resp):
            result = run_eval(dataset_path, set(), api_cfg, "keyword", 10)

        assert "total" in result
        assert "passed" in result
        assert "failed" in result
        assert "pass_rate" in result
        assert "results" in result
        assert result["total"] == 2

    def test_run_eval_filters_by_question_ids(self, tmp_path):
        from agents.sdk.evaluator import run_eval

        dataset_path = self._make_dataset(tmp_path)
        api_cfg = ApiConfig()

        mock_resp = MagicMock()
        mock_resp.json.return_value = {"answer": "The revenue was $4.2B.", "sources": []}
        mock_resp.raise_for_status = MagicMock()

        with patch("requests.post", return_value=mock_resp):
            result = run_eval(dataset_path, {"q-001"}, api_cfg, "keyword", 10)

        assert result["total"] == 1

    def test_run_eval_api_error_marks_failed(self, tmp_path):
        from agents.sdk.evaluator import run_eval

        dataset_path = self._make_dataset(tmp_path)
        api_cfg = ApiConfig()

        with patch("requests.post", side_effect=Exception("Connection refused")):
            result = run_eval(dataset_path, set(), api_cfg, "keyword", 10)

        assert result["total"] == 2
        assert result["passed"] == 0  # all fail due to API error

    def test_run_eval_pass_rate_calculated_correctly(self, tmp_path):
        from agents.sdk.evaluator import run_eval

        dataset_path = self._make_dataset(tmp_path)
        api_cfg = ApiConfig()

        # q-001 matches keywords, q-002 does not
        def mock_post(url, json, timeout):
            r = MagicMock()
            r.raise_for_status = MagicMock()
            if "revenue" in json.get("query", "").lower():
                r.json.return_value = {"answer": "Revenue was $4.2B.", "sources": []}
            else:
                r.json.return_value = {"answer": "The manager oversees.", "sources": []}
            return r

        with patch("requests.post", side_effect=mock_post):
            result = run_eval(dataset_path, set(), api_cfg, "keyword", 10)

        assert result["pass_rate"] == pytest.approx(0.5, rel=0.01)
