"""
eval_agent.py — Golden dataset regression agent.

Runs every question in tests/golden_dataset.json against the live API,
scores each answer (keyword match + Claude semantic judge), compares to
the previous run baseline, and writes a markdown + JSON report.

Usage:
    python agents/eval_agent.py [--api-url http://localhost:8000] [--no-claude]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import requests

from agents.config import (
    API_URL, GOLDEN_DATASET, REPORT_DIR, EVAL_HISTORY,
    ANTHROPIC_MODEL, MIN_KEYWORD_PASS_RATE, HTTP_TIMEOUT,
)


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_keyword(answer: str, keywords: list[str]) -> dict:
    """Check what fraction of expected keywords appear in the answer (case-insensitive)."""
    if not keywords:
        return {"matched": 0, "total": 0, "rate": 1.0, "missing": []}
    lower = answer.lower()
    matched = [k for k in keywords if k.lower() in lower]
    missing = [k for k in keywords if k.lower() not in lower]
    return {
        "matched": len(matched),
        "total": len(keywords),
        "rate": len(matched) / len(keywords),
        "missing": missing,
    }


def score_semantic(question: str, answer: str, expected_keywords: list[str]) -> float:
    """
    Use Claude to judge answer quality on a 0.0–1.0 scale.
    Returns -1.0 if ANTHROPIC_API_KEY is not set.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("LANGCHAIN_API_KEY", "")
    # Require explicit Anthropic key
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return -1.0

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        prompt = (
            f"Question: {question}\n"
            f"Expected topics: {', '.join(expected_keywords)}\n"
            f"Answer: {answer}\n\n"
            "Rate the answer quality from 0.0 (completely wrong/empty) to 1.0 (complete, accurate, "
            "covers expected topics). Reply with only the decimal number, nothing else."
        )
        msg = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}],
        )
        return float(msg.content[0].text.strip())
    except Exception as e:
        print(f"  [Claude judge failed: {e}]")
        return -1.0


# ── API call ──────────────────────────────────────────────────────────────────

def query_api(question: str, api_url: str) -> dict:
    """POST a question to the live /query endpoint."""
    try:
        r = requests.post(
            f"{api_url}/query",
            json={"query": question, "pipeline": {}},
            timeout=HTTP_TIMEOUT,
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.Timeout:
        return {"answer": "", "sources": [], "error": "timeout"}
    except Exception as e:
        return {"answer": "", "sources": [], "error": str(e)}


# ── Main runner ───────────────────────────────────────────────────────────────

def run(api_url: str = API_URL, use_claude: bool = True) -> dict:
    """Run full evaluation. Returns results dict."""
    if not GOLDEN_DATASET.exists():
        print(f"Golden dataset not found: {GOLDEN_DATASET}")
        return {}

    dataset = json.loads(GOLDEN_DATASET.read_text())
    print(f"Loaded {len(dataset)} golden questions from {GOLDEN_DATASET.name}")

    # Check API health
    try:
        health = requests.get(f"{api_url}/health", timeout=10).json()
        print(f"API health: {health.get('status', 'unknown')}")
    except Exception as e:
        print(f"API unreachable: {e}")
        return {"error": "API unreachable", "api_url": api_url}

    results = []
    passed = 0
    failed = 0

    for i, item in enumerate(dataset, 1):
        qid = item["id"]
        question = item["question"]
        keywords = item.get("expected_keywords", [])
        category = item.get("category", "general")

        print(f"  [{i:02d}/{len(dataset)}] {qid}: {question[:60]}…")

        t0 = time.time()
        response = query_api(question, api_url)
        elapsed = round(time.time() - t0, 2)

        answer = response.get("answer", "")
        sources = response.get("sources", [])
        api_error = response.get("error", "")

        kw = score_keyword(answer, keywords)
        semantic = score_semantic(question, answer, keywords) if use_claude else -1.0

        pass_kw = kw["rate"] >= MIN_KEYWORD_PASS_RATE
        pass_overall = pass_kw and not api_error and len(answer) > 20

        if pass_overall:
            passed += 1
            status = "PASS"
        else:
            failed += 1
            status = "FAIL"

        print(f"    → {status} | kw={kw['rate']:.0%} | semantic={semantic:.2f} | {elapsed}s")
        if kw["missing"]:
            print(f"    missing: {kw['missing']}")

        results.append({
            "id": qid,
            "category": category,
            "question": question,
            "answer": answer[:500],
            "sources": sources,
            "status": status,
            "keyword_rate": kw["rate"],
            "keyword_matched": kw["matched"],
            "keyword_total": kw["total"],
            "missing_keywords": kw["missing"],
            "semantic_score": semantic,
            "elapsed_seconds": elapsed,
            "api_error": api_error,
        })

    total = len(results)
    pass_rate = passed / total if total else 0
    avg_kw = sum(r["keyword_rate"] for r in results) / total if total else 0
    avg_sem = sum(r["semantic_score"] for r in results if r["semantic_score"] >= 0)
    sem_count = sum(1 for r in results if r["semantic_score"] >= 0)
    avg_sem = avg_sem / sem_count if sem_count else -1.0

    summary = {
        "timestamp": datetime.utcnow().isoformat(),
        "api_url": api_url,
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(pass_rate, 3),
        "avg_keyword_rate": round(avg_kw, 3),
        "avg_semantic_score": round(avg_sem, 3),
        "results": results,
    }

    # ── Save report ───────────────────────────────────────────────────────────
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"eval_{ts}.json"
    json_path.write_text(json.dumps(summary, indent=2))

    # ── Compare to baseline ───────────────────────────────────────────────────
    delta_msg = ""
    if EVAL_HISTORY.exists():
        history = json.loads(EVAL_HISTORY.read_text())
        if history:
            prev = history[-1]
            delta_pass = pass_rate - prev.get("pass_rate", 0)
            delta_kw = avg_kw - prev.get("avg_keyword_rate", 0)
            delta_msg = (
                f"\nRegression vs previous run:\n"
                f"  Pass rate: {delta_pass:+.1%} "
                f"({'✅' if delta_pass >= 0 else '⚠️ REGRESSION'})\n"
                f"  Keyword coverage: {delta_kw:+.1%}"
            )
        history.append({
            "timestamp": summary["timestamp"],
            "pass_rate": pass_rate,
            "avg_keyword_rate": avg_kw,
            "avg_semantic_score": avg_sem,
            "total": total,
            "passed": passed,
            "failed": failed,
        })
    else:
        history = [{
            "timestamp": summary["timestamp"],
            "pass_rate": pass_rate,
            "avg_keyword_rate": avg_kw,
            "avg_semantic_score": avg_sem,
            "total": total,
            "passed": passed,
            "failed": failed,
        }]
    EVAL_HISTORY.write_text(json.dumps(history, indent=2))

    # ── Markdown report ───────────────────────────────────────────────────────
    md_lines = [
        f"# Eval Report — {ts}",
        f"\n**API:** {api_url}  ",
        f"**Pass rate:** {pass_rate:.1%} ({passed}/{total})  ",
        f"**Avg keyword coverage:** {avg_kw:.1%}  ",
        f"**Avg semantic score:** {avg_sem:.2f}",
        delta_msg,
        "\n## Results\n",
        "| ID | Category | Status | KW% | Semantic | Time | Missing Keywords |",
        "|----|----------|--------|-----|----------|------|-----------------|",
    ]
    for r in results:
        sem = f"{r['semantic_score']:.2f}" if r["semantic_score"] >= 0 else "—"
        missing = ", ".join(r["missing_keywords"]) or "—"
        icon = "✅" if r["status"] == "PASS" else "❌"
        md_lines.append(
            f"| {r['id']} | {r['category']} | {icon} {r['status']} "
            f"| {r['keyword_rate']:.0%} | {sem} | {r['elapsed_seconds']}s | {missing} |"
        )

    # Failed details
    failed_items = [r for r in results if r["status"] == "FAIL"]
    if failed_items:
        md_lines.append("\n## Failed Cases\n")
        for r in failed_items:
            md_lines.append(f"### {r['id']}: {r['question']}")
            md_lines.append(f"**Answer:** {r['answer'][:300] or '(empty)'}\n")
            if r["api_error"]:
                md_lines.append(f"**Error:** {r['api_error']}\n")

    md_path = REPORT_DIR / f"eval_{ts}.md"
    md_path.write_text("\n".join(md_lines))

    print(f"\n{'='*60}")
    print(f"EVAL COMPLETE: {passed}/{total} passed ({pass_rate:.1%})")
    print(f"Reports: {json_path.name}, {md_path.name}")
    if delta_msg:
        print(delta_msg)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Golden dataset eval agent")
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--no-claude", action="store_true", help="Skip Claude semantic scoring")
    args = parser.parse_args()
    run(api_url=args.api_url, use_claude=not args.no_claude)
