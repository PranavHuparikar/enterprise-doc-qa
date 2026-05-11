"""
nightly_eval.py — RAGAS evaluation + metrics trending agent.

Triggers /eval/generate and /eval/run on the live API, saves results to
monitoring/eval_history.json, compares to previous run, and alerts when
any metric drops below threshold.

Usage:
    python agents/nightly_eval.py [--api-url http://localhost:8000]
    Schedule with cron:  0 2 * * * cd /app && python agents/nightly_eval.py
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import requests

from agents.config import (
    API_URL, EVAL_HISTORY, REPORT_DIR,
    FAITHFULNESS_ALERT_THRESHOLD, RAGAS_DROP_ALERT, HTTP_TIMEOUT,
)

RAGAS_HISTORY = EVAL_HISTORY.parent / "ragas_history.json"


# ── API helpers ───────────────────────────────────────────────────────────────

def _post(url: str, json_body: dict, timeout: int = HTTP_TIMEOUT) -> dict:
    r = requests.post(url, json=json_body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _get(url: str, timeout: int = 30) -> dict:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()


# ── Metric comparison ─────────────────────────────────────────────────────────

def compare_to_baseline(current: dict, history: list[dict]) -> list[str]:
    """Return list of alert messages if metrics regressed."""
    alerts = []
    if not history:
        return alerts

    prev = history[-1].get("metrics", {})
    key_metrics = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]

    for metric in key_metrics:
        curr_val = current.get(metric)
        prev_val = prev.get(metric)
        if curr_val is None or prev_val is None:
            continue
        drop = prev_val - curr_val
        if drop > RAGAS_DROP_ALERT:
            alerts.append(
                f"⚠️  {metric}: {prev_val:.3f} → {curr_val:.3f} (dropped {drop:.3f})"
            )
        if metric == "faithfulness" and curr_val < FAITHFULNESS_ALERT_THRESHOLD:
            alerts.append(
                f"🚨 faithfulness ({curr_val:.3f}) is below alert threshold "
                f"({FAITHFULNESS_ALERT_THRESHOLD})"
            )
    return alerts


# ── Main runner ───────────────────────────────────────────────────────────────

def run(api_url: str = API_URL, generate: bool = True) -> dict:
    print(f"RAGAS eval agent — API: {api_url}")

    # 1. Health check
    try:
        health = _get(f"{api_url}/health")
        print(f"API health: {health.get('status', 'unknown')}")
    except Exception as e:
        print(f"API unreachable: {e}")
        return {"error": str(e)}

    # 2. Optionally generate eval dataset
    if generate:
        print("Generating eval dataset (/eval/generate)…")
        try:
            gen_result = _post(f"{api_url}/eval/generate", {}, timeout=300)
            n_generated = gen_result.get("count", 0)
            print(f"  Generated {n_generated} eval pairs")
        except requests.exceptions.Timeout:
            print("  /eval/generate timed out — using existing dataset")
        except Exception as e:
            print(f"  /eval/generate failed: {e} — using existing dataset")
    else:
        print("Skipping dataset generation (--no-generate)")

    # 3. Run RAGAS evaluation
    print("Running RAGAS evaluation (/eval/run)…")
    t0 = time.time()
    try:
        eval_result = _post(f"{api_url}/eval/run", {}, timeout=600)
    except requests.exceptions.Timeout:
        print("  /eval/run timed out (>10 min). Consider reducing eval dataset size.")
        return {"error": "eval timeout"}
    except Exception as e:
        print(f"  /eval/run failed: {e}")
        return {"error": str(e)}

    elapsed = round(time.time() - t0, 1)
    print(f"  Eval completed in {elapsed}s")

    # Extract metrics from response (structure depends on implementation)
    metrics = {}
    if isinstance(eval_result, dict):
        # Try common response shapes
        metrics = (
            eval_result.get("scores")
            or eval_result.get("metrics")
            or eval_result.get("results")
            or {}
        )
        if not isinstance(metrics, dict):
            metrics = {}

    print("  Metrics:")
    for k, v in metrics.items():
        print(f"    {k}: {v:.3f}" if isinstance(v, float) else f"    {k}: {v}")

    # 4. Load history and compare
    history: list[dict] = []
    if RAGAS_HISTORY.exists():
        try:
            history = json.loads(RAGAS_HISTORY.read_text())
        except Exception:
            history = []

    alerts = compare_to_baseline(metrics, history)
    if alerts:
        print("\n🚨 ALERTS:")
        for alert in alerts:
            print(f"  {alert}")
    else:
        print("  ✅ No regressions detected")

    # 5. Save to history
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "api_url": api_url,
        "metrics": metrics,
        "elapsed_seconds": elapsed,
        "raw_response": eval_result if isinstance(eval_result, dict) else {},
    }
    history.append(entry)
    RAGAS_HISTORY.write_text(json.dumps(history, indent=2))

    # 6. Write reports
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    md_lines = [
        f"# RAGAS Eval Report — {ts}",
        f"\n**API:** {api_url}  ",
        f"**Elapsed:** {elapsed}s",
        "\n## Metrics\n",
        "| Metric | Score | Status |",
        "|--------|-------|--------|",
    ]
    thresholds = {"faithfulness": 0.6, "answer_relevancy": 0.7, "context_recall": 0.6}
    for k, v in metrics.items():
        threshold = thresholds.get(k)
        if isinstance(v, float):
            if threshold:
                status = "✅" if v >= threshold else "⚠️ Below threshold"
            else:
                status = "—"
            md_lines.append(f"| {k} | {v:.3f} | {status} |")

    if alerts:
        md_lines.append("\n## 🚨 Alerts\n")
        for alert in alerts:
            md_lines.append(f"- {alert}")

    # Trend table (last 5 runs)
    if len(history) >= 2:
        md_lines.append("\n## Trend (last 5 runs)\n")
        md_lines.append("| Timestamp | Faithfulness | Relevancy | Recall |")
        md_lines.append("|-----------|-------------|-----------|--------|")
        for h in history[-5:]:
            m = h.get("metrics", {})
            md_lines.append(
                f"| {h['timestamp'][:16]} "
                f"| {m.get('faithfulness', '—'):.3f if isinstance(m.get('faithfulness'), float) else '—'} "
                f"| {m.get('answer_relevancy', '—'):.3f if isinstance(m.get('answer_relevancy'), float) else '—'} "
                f"| {m.get('context_recall', '—'):.3f if isinstance(m.get('context_recall'), float) else '—'} |"
            )

    md_path = REPORT_DIR / f"ragas_{ts}.md"
    md_path.write_text("\n".join(md_lines))
    (REPORT_DIR / f"ragas_{ts}.json").write_text(json.dumps(entry, indent=2))

    print(f"\nReports: {md_path.name}")

    return {
        "timestamp": entry["timestamp"],
        "metrics": metrics,
        "alerts": alerts,
        "report": str(md_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAGAS nightly eval agent")
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--no-generate", dest="generate", action="store_false",
                        help="Skip /eval/generate, use existing dataset")
    args = parser.parse_args()
    run(api_url=args.api_url, generate=args.generate)
