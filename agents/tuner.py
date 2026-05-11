"""
agents/tuner.py — Autonomous parameter tuning loop.

Strategy per iteration:
  1. Evaluate  : run all 16 golden questions → collect faithfulness scores
  2. Diagnose  : find lowest-scoring questions
  3. Suggest   : Claude picks one parameter to adjust and by how much
  4. Apply     : PATCH /tuner/params (no server restart needed)
  5. Re-evaluate
  6. Compare   : if avg faithfulness improved → keep; else → revert
  7. Repeat up to MAX_ITERATIONS or until 2 consecutive non-improvements

The tuner treats the golden regression suite as its fitness function and
treats PATCH /tuner/params as its actuator. It is the eval→diagnose→patch
→test→keep/revert loop described in the project architecture.

Usage:
    # Requires: uvicorn src.api.main:app --port 8000 (in separate terminal)
    python -m agents.tuner
    python -m agents.tuner --iterations 8 --api http://localhost:8000

INTERVIEW TALKING POINT:
"The tuner closes the feedback loop — it's the same idea as fine-tuning,
but at the system level: hill-climb over config space using the golden
faithfulness score as the loss function. Each iteration is one gradient
step, except the gradient is Claude's judgment about which parameter
to adjust and in which direction."
"""

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import anthropic
import requests

# ── Golden questions (mirrors tests/golden_dataset.json) ─────────────────────

_GOLDEN_PATH = Path(__file__).parent.parent / "tests" / "golden_dataset.json"


def _load_golden_questions() -> list[str]:
    with open(_GOLDEN_PATH) as f:
        return [case["question"] for case in json.load(f)]


# ── Parameter metadata (mirrors /tuner/params in main.py) ────────────────────

TUNABLE_PARAMS_DOC = """
Available parameters and valid ranges:
- hybrid_alpha: float 0.0–1.0
    0.0 = pure BM25 (keyword), 1.0 = pure dense (semantic), 0.5 = balanced.
    Increase when questions use exact tokens (IDs, codes).
    Decrease when questions are conceptual / paraphrased.
- retrieval_top_k: int 3–15
    Number of chunks passed to the LLM after reranking.
    More chunks = more context but more noise and higher cost.
- reranker_candidate_k: int 5–30
    Number of candidates the cross-encoder sees before returning top_k.
    Higher = better reranking precision, slower.
- enable_contextual_compression: bool
    LLM extracts only the query-relevant excerpt from each chunk.
    Reduces prompt tokens and hallucination at the cost of one extra LLM call.
- enable_crag: bool
    Grade each chunk as relevant/irrelevant/ambiguous; drop irrelevant ones.
    Triggers web search fallback if too few relevant chunks survive.
    Reduces hallucination; adds latency.
"""


# ── API helpers ───────────────────────────────────────────────────────────────

def _check_api(api_url: str) -> bool:
    try:
        r = requests.get(f"{api_url}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def get_params(api_url: str) -> dict:
    return requests.get(f"{api_url}/tuner/params", timeout=10).json()


def apply_params(api_url: str, updates: dict) -> dict:
    resp = requests.patch(
        f"{api_url}/tuner/params",
        json={"params": updates},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()["current"]


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(api_url: str, questions: list[str]) -> dict:
    """
    POST /query for every golden question.
    Returns avg faithfulness score and per-question breakdown.
    """
    results = []
    for q in questions:
        try:
            resp = requests.post(
                f"{api_url}/query",
                json={"query": q},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            results.append({
                "question": q,
                "faithfulness": data.get("faithfulness_score", 0.0),
                "answer_preview": data.get("answer", "")[:120],
                "error": data.get("error", ""),
            })
        except Exception as e:
            results.append({
                "question": q,
                "faithfulness": 0.0,
                "answer_preview": "",
                "error": str(e),
            })

    valid = [r["faithfulness"] for r in results if r.get("faithfulness", -1) >= 0]
    avg = sum(valid) / len(valid) if valid else 0.0
    return {"avg_faithfulness": avg, "questions": results}


# ── Unit test gate ───────────────────────────────────────────────────────────

def run_unit_tests() -> tuple[bool, str]:
    """
    Run the 358 unit/integration tests (excludes golden regression tests).
    Returns (all_passed, summary_line).

    Runs first after every parameter change — fast fail before the slow
    4-minute faithfulness evaluation. A parameter that breaks any unit test
    is reverted immediately regardless of faithfulness impact.
    """
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "tests/",
            "--ignore=tests/test_golden_regression.py",
            "-q", "--tb=no", "--no-header",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    output = (result.stdout + result.stderr).strip()
    summary = output.splitlines()[-1] if output.splitlines() else "no output"
    return result.returncode == 0, summary


# ── Claude suggestion ─────────────────────────────────────────────────────────

def ask_claude(
    client: anthropic.Anthropic,
    current_params: dict,
    eval_result: dict,
    history: list[dict],
) -> dict | None:
    """
    Ask Claude which parameter to adjust to improve faithfulness.
    Returns {"param": ..., "value": ..., "reason": ...} or None.
    """
    worst = sorted(
        eval_result["questions"],
        key=lambda x: x.get("faithfulness", 0),
    )[:5]

    history_text = ""
    if history:
        history_text = "\nPrevious iterations:\n" + "\n".join(
            f"  - Set {h['param']}={h['value']}: "
            + (f"REVERTED (broke unit tests)" if h.get("broke_tests") else
               f"score {h['before']:.3f} → {h['after']:.3f} ({'KEPT' if h['kept'] else 'REVERTED no improvement'})")
            for h in history
        )

    prompt = f"""You are an expert RAG system engineer tuning a production system.

Current parameters:
{json.dumps(current_params, indent=2)}

Current average faithfulness score: {eval_result['avg_faithfulness']:.3f} (higher is better, max 1.0)

5 lowest-scoring questions:
{json.dumps([{"question": q["question"], "faithfulness": q["faithfulness"], "error": q.get("error","")} for q in worst], indent=2)}
{history_text}

{TUNABLE_PARAMS_DOC}

Rules:
- Do NOT suggest a parameter that was just reverted (it didn't help).
- Do NOT suggest a value outside the stated range.
- Make one targeted change — not a broad sweep.
- If most questions are failing with errors, increase retrieval_top_k first.
- If faithfulness is low overall, try enabling enable_crag=true.
- If faithfulness is low and CRAG is already on, try enable_contextual_compression=true.

Respond with ONLY a JSON object, no explanation outside the JSON:
{{"param": "parameter_name", "value": new_value, "reason": "one sentence explaining why"}}"""

    try:
        response = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text.strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())
    except Exception as e:
        print(f"[Tuner] Claude error: {e}")
    return None


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_tuner(api_url: str, max_iterations: int = 5) -> tuple[float, dict]:
    client = anthropic.Anthropic()
    questions = _load_golden_questions()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    report_lines = [f"# Autonomous Parameter Tuner — {timestamp}\n"]

    print(f"[Tuner] API: {api_url}  |  Questions: {len(questions)}  |  Max iterations: {max_iterations}")

    # ── Baseline ──────────────────────────────────────────────────────────────
    print("[Tuner] Evaluating baseline (this takes ~4 min for 16 questions)…")
    baseline = evaluate(api_url, questions)
    current_params = get_params(api_url)
    best_score = baseline["avg_faithfulness"]

    print(f"[Tuner] Baseline avg faithfulness: {best_score:.3f}")
    report_lines += [
        f"**Baseline avg faithfulness:** {best_score:.3f}",
        f"**Initial params:** `{json.dumps(current_params)}`\n",
    ]

    history: list[dict] = []
    no_improve_streak = 0

    for iteration in range(1, max_iterations + 1):
        print(f"\n[Tuner] ── Iteration {iteration}/{max_iterations} ──")
        report_lines.append(f"\n## Iteration {iteration}\n")

        suggestion = ask_claude(client, current_params, baseline, history)
        if not suggestion:
            print("[Tuner] No suggestion from Claude. Stopping.")
            break

        param = suggestion.get("param")
        value = suggestion.get("value")
        reason = suggestion.get("reason", "")

        if param not in current_params:
            print(f"[Tuner] Unknown param '{param}'. Skipping.")
            continue

        old_value = current_params[param]
        print(f"[Tuner] Suggestion: {param} = {value}  (was {old_value})")
        print(f"[Tuner] Reason: {reason}")
        report_lines += [
            f"**Suggestion:** `{param}` `{old_value}` → `{value}`",
            f"**Reason:** {reason}",
        ]

        # Apply
        try:
            current_params = apply_params(api_url, {param: value})
        except Exception as e:
            print(f"[Tuner] Apply failed: {e}")
            report_lines.append(f"**Result:** FAILED to apply — {e}\n")
            continue

        # ── Gate 1: unit tests (fast — ~58s) ─────────────────────────────────
        print("[Tuner] Running 358 unit tests…")
        tests_ok, test_summary = run_unit_tests()
        print(f"[Tuner] Unit tests: {test_summary}")
        report_lines.append(f"**Unit tests:** `{test_summary}`")

        if not tests_ok:
            print(f"[Tuner] Unit tests FAILED → reverting {param} → {old_value}")
            report_lines.append("**Decision:** REVERT (unit tests broken) ✗\n")
            current_params = apply_params(api_url, {param: old_value})
            history.append({
                "param": param, "value": value,
                "before": best_score, "after": best_score,
                "kept": False, "broke_tests": True,
            })
            no_improve_streak += 1
            if no_improve_streak >= 2:
                print("[Tuner] 2 consecutive failures. Stopping early.")
                break
            continue

        # ── Gate 2: faithfulness evaluation (slow — ~4 min) ──────────────────
        print("[Tuner] Unit tests passed. Evaluating faithfulness…")
        new_eval = evaluate(api_url, questions)
        new_score = new_eval["avg_faithfulness"]
        delta = new_score - best_score
        print(f"[Tuner] Faithfulness: {best_score:.3f} → {new_score:.3f}  (Δ{delta:+.3f})")
        report_lines.append(f"**Faithfulness:** `{best_score:.3f}` → `{new_score:.3f}` (Δ`{delta:+.3f}`)")

        kept = new_score > best_score
        history.append({
            "param": param, "value": value,
            "before": best_score, "after": new_score,
            "kept": kept, "broke_tests": False,
        })

        if kept:
            print(f"[Tuner] IMPROVED → keeping {param}={value}")
            report_lines.append("**Decision:** KEEP ✓\n")
            best_score = new_score
            baseline = new_eval
            no_improve_streak = 0
        else:
            print(f"[Tuner] No improvement → reverting {param} → {old_value}")
            report_lines.append("**Decision:** REVERT (no improvement) ✗\n")
            current_params = apply_params(api_url, {param: old_value})
            no_improve_streak += 1
            if no_improve_streak >= 2:
                print("[Tuner] 2 consecutive non-improvements. Stopping early.")
                break

    # ── Final report ──────────────────────────────────────────────────────────
    improvement = best_score - baseline.get("avg_faithfulness", best_score)
    report_lines += [
        "\n## Summary\n",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Baseline faithfulness | {history[0]['before']:.3f if history else best_score:.3f} |",
        f"| Final faithfulness    | {best_score:.3f} |",
        f"| Iterations run        | {len(history)} |",
        f"| Parameters kept       | {sum(1 for h in history if h['kept'])} |",
        f"| Reverted (no improve) | {sum(1 for h in history if not h['kept'] and not h.get('broke_tests'))} |",
        f"| Reverted (broke tests)| {sum(1 for h in history if h.get('broke_tests'))} |",
        f"\n**Final params:** `{json.dumps(current_params)}`",
    ]

    report_path = (
        Path("monitoring/reports")
        / f"tuner_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n[Tuner] Done. Final score: {best_score:.3f}")
    print(f"[Tuner] Report: {report_path}")

    return best_score, current_params


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autonomous RAG parameter tuner")
    parser.add_argument("--api", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--iterations", type=int, default=int(os.getenv("TUNER_MAX_ITERATIONS", "5")))
    args = parser.parse_args()

    if not _check_api(args.api):
        print(f"[Tuner] ERROR: API not reachable at {args.api}")
        print("Start the server first: uvicorn src.api.main:app --port 8000")
        sys.exit(1)

    run_tuner(args.api, args.iterations)
