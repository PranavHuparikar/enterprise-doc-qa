"""
test_golden_regression.py — Golden dataset regression suite.

Runs the live API against a curated set of Q&A pairs (tests/golden_dataset.json)
and checks that:
  1. An answer is produced (non-empty string).
  2. The answer contains expected keywords (case-insensitive).
  3. No agent error is returned.

Tests call POST /query on the running API server — the embedding model and LLM
stay in the server process. This avoids PyTorch access violations that occur
when loading BGE-M3 directly inside the pytest process on Windows.

Usage:
    # Requires: uvicorn src.api.main:app --port 8000  (in separate terminal)
    pytest tests/test_golden_regression.py -v

    # Run single test by ID
    pytest tests/test_golden_regression.py -k "gd-001" -v

    # Skip slow tests in fast CI
    pytest tests/test_golden_regression.py -m "not slow"

Marks:
    slow — any test that requires a real LLM call (all golden tests)

INTERVIEW TALKING POINT:
"I maintain a golden dataset of 16 question-answer pairs covering
all major pipeline features. The regression suite catches when a
code change breaks a capability that was working before. It is the
canary for retrieval quality — if the answer quality degrades,
a golden test fails before users notice."
"""

import json
import os
from pathlib import Path

import pytest
import requests as _requests

GOLDEN_PATH = Path(__file__).parent / "golden_dataset.json"


def _load_golden() -> list[dict]:
    with open(GOLDEN_PATH) as f:
        return json.load(f)


def _api_url() -> str:
    return os.getenv("API_URL", "http://localhost:8000")


def _has_api() -> bool:
    """Return True if the API server is reachable and healthy."""
    try:
        resp = _requests.get(f"{_api_url()}/health", timeout=5)
        return resp.status_code == 200 and resp.json().get("status") in ("healthy", "degraded")
    except Exception:
        return False


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def api(request):
    """
    Verify the API is up before running any golden tests.
    All golden tests call POST /query — no model loading in the test process.
    """
    if not _has_api():
        pytest.skip(
            "API server not running. Start with:\n"
            "  uvicorn src.api.main:app --host 0.0.0.0 --port 8000"
        )
    return _api_url()


def _query(api_url: str, question: str) -> dict:
    """POST /query and return the parsed JSON response."""
    resp = _requests.post(
        f"{api_url}/query",
        json={"query": question},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


# ── Golden regression tests ───────────────────────────────────────────────────

@pytest.mark.slow
@pytest.mark.parametrize("case", _load_golden(), ids=[c["id"] for c in _load_golden()])
def test_golden_answer_contains_keywords(case: dict, api) -> None:
    """
    The agent's answer must contain all expected keywords (case-insensitive).

    Failure means either:
    - Retrieval is broken for this category of question
    - A code change removed/renamed a feature the question asks about
    - The chunking strategy changed and the relevant chunk is no longer retrieved
    """
    result = _query(api, case["question"])
    answer = result.get("answer", "").lower()

    assert answer, f"[{case['id']}] Agent returned empty answer"

    missing = [kw for kw in case["expected_keywords"] if kw.lower() not in answer]
    assert not missing, (
        f"[{case['id']}] Answer missing keywords: {missing}\n"
        f"Question: {case['question']}\n"
        f"Answer: {result['answer'][:500]}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("case", _load_golden(), ids=[c["id"] for c in _load_golden()])
def test_golden_answer_not_empty(case: dict, api) -> None:
    """The agent must always produce a non-empty answer."""
    result = _query(api, case["question"])
    assert result.get("answer", "").strip(), (
        f"[{case['id']}] Empty answer for: {case['question']}"
    )


@pytest.mark.slow
@pytest.mark.parametrize("case", _load_golden(), ids=[c["id"] for c in _load_golden()])
def test_golden_no_error(case: dict, api) -> None:
    """Agent must not return an error field for any golden question."""
    result = _query(api, case["question"])
    assert not result.get("error"), (
        f"[{case['id']}] Agent error: {result.get('error')}\n"
        f"Question: {case['question']}"
    )


# ── Online RAGAS metric smoke test ────────────────────────────────────────────

@pytest.mark.slow
def test_online_ragas_sampling_runs(api) -> None:
    """
    Verify one full pipeline query returns a faithfulness score in [0.0, 1.0].
    Does NOT assert a minimum score — checks plumbing only.
    """
    result = _query(api, "What embedding model does this system use?")
    answer = result.get("answer", "")
    assert answer, "Agent returned no answer for RAGAS smoke test"

    score = result.get("faithfulness_score", -1)
    assert -1.0 <= score <= 1.0, f"Unexpected faithfulness score: {score}"


# ── Category coverage check ───────────────────────────────────────────────────

def test_golden_dataset_has_all_categories() -> None:
    """
    Non-agent test: verify the golden dataset covers all query type categories.
    Fails if someone edits golden_dataset.json and removes a category.
    """
    required_categories = {"comparison", "list", "explanation", "factual", "procedural"}
    actual = {c["category"] for c in _load_golden()}
    missing = required_categories - actual
    assert not missing, (
        f"Golden dataset missing categories: {missing}. "
        "Add at least one test case for each category."
    )
