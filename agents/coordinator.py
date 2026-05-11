"""
coordinator.py — Multi-agent coordinator.

Runs any combination of the 4 specialist agents, collects their results,
and writes a single master report. Agents run sequentially by default;
use --parallel to run eval + log + ragas concurrently (UI tester always last).

Usage:
    python agents/coordinator.py --all
    python agents/coordinator.py --agents eval log
    python agents/coordinator.py --agents eval ui --parallel
    python agents/coordinator.py --all --api-url http://prod:8000 --ui-url http://prod:8501
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from agents.config import API_URL, STREAMLIT_URL, REPORT_DIR


# ── Agent wrappers ────────────────────────────────────────────────────────────

def _run_eval(api_url: str, use_claude: bool) -> tuple[str, dict]:
    from agents.eval_agent import run
    return "eval", run(api_url=api_url, use_claude=use_claude)


def _run_log(log_file: Path, last_n: int) -> tuple[str, dict]:
    from agents.log_monitor import scan
    return "log_monitor", scan(log_file=log_file, last_n=last_n, from_stdin=False)


def _run_ui(ui_url: str, headless: bool, screenshots: bool) -> tuple[str, dict]:
    from agents.ui_tester import run
    return "ui_tester", run(base_url=ui_url, headless=headless, screenshots=screenshots)


def _run_ragas(api_url: str, generate: bool) -> tuple[str, dict]:
    from agents.nightly_eval import run
    return "ragas_eval", run(api_url=api_url, generate=generate)


# ── Master report ─────────────────────────────────────────────────────────────

def _master_report(all_results: dict[str, dict], ts: str) -> Path:
    lines = [
        f"# Master Evaluation Report — {ts}",
        f"\n**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        "\n---\n",
    ]

    # Summary table
    lines.append("## Summary\n")
    lines.append("| Agent | Status | Key Metric |")
    lines.append("|-------|--------|-----------|")

    for agent_name, result in all_results.items():
        if "error" in result:
            lines.append(f"| {agent_name} | ❌ Error | {result['error']} |")
            continue

        if agent_name == "eval":
            passed = result.get("passed", 0)
            total = result.get("total", 0)
            rate = result.get("pass_rate", 0)
            lines.append(f"| {agent_name} | {'✅' if rate >= 0.7 else '⚠️'} | {passed}/{total} passed ({rate:.0%}) |")

        elif agent_name == "log_monitor":
            errors = result.get("errors", 0)
            warnings = result.get("warnings", 0)
            status = "✅" if errors == 0 else "❌"
            lines.append(f"| {agent_name} | {status} | {errors} errors, {warnings} warnings |")

        elif agent_name == "ui_tester":
            passed = result.get("passed", 0)
            total = result.get("total", 0)
            status = "✅" if result.get("failed", 1) == 0 else "❌"
            lines.append(f"| {agent_name} | {status} | {passed}/{total} UI tests passed |")

        elif agent_name == "ragas_eval":
            metrics = result.get("metrics", {})
            faith = metrics.get("faithfulness", None)
            faith_str = f"{faith:.3f}" if faith is not None else "—"
            alerts = result.get("alerts", [])
            status = "✅" if not alerts else "⚠️"
            lines.append(f"| {agent_name} | {status} | faithfulness={faith_str}, {len(alerts)} alerts |")

    # Detail sections
    lines.append("\n---\n")
    for agent_name, result in all_results.items():
        lines.append(f"\n## {agent_name.replace('_', ' ').title()}\n")

        if "error" in result:
            lines.append(f"> ❌ **Error:** {result['error']}\n")
            continue

        if agent_name == "eval":
            lines.append(f"- Pass rate: {result.get('pass_rate', 0):.1%}")
            lines.append(f"- Avg keyword coverage: {result.get('avg_keyword_rate', 0):.1%}")
            lines.append(f"- Avg semantic score: {result.get('avg_semantic_score', -1):.2f}")
            failed_ids = [r["id"] for r in result.get("results", []) if r["status"] == "FAIL"]
            if failed_ids:
                lines.append(f"- Failed: {', '.join(failed_ids)}")

        elif agent_name == "log_monitor":
            lines.append(f"- Total issues: {result.get('issues', 0)}")
            lines.append(f"- Errors: {result.get('errors', 0)}")
            lines.append(f"- Warnings: {result.get('warnings', 0)}")
            if result.get("analysis"):
                lines.append(f"\n**Claude Analysis:**\n\n{result['analysis'][:600]}")

        elif agent_name == "ui_tester":
            for r in result.get("results", []):
                icon = "✅" if r["passed"] else "❌"
                lines.append(f"- {icon} {r['name']}: {r['message'][:100]}")

        elif agent_name == "ragas_eval":
            metrics = result.get("metrics", {})
            for k, v in metrics.items():
                lines.append(f"- {k}: {v:.3f}" if isinstance(v, float) else f"- {k}: {v}")
            for alert in result.get("alerts", []):
                lines.append(f"- {alert}")

    md_path = REPORT_DIR / f"master_{ts}.md"
    md_path.write_text("\n".join(lines))
    return md_path


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-agent evaluation coordinator")
    parser.add_argument("--all", action="store_true", help="Run all 4 agents")
    parser.add_argument("--agents", nargs="+",
                        choices=["eval", "log", "ui", "ragas"],
                        help="Specific agents to run")
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--ui-url", default=STREAMLIT_URL)
    parser.add_argument("--parallel", action="store_true",
                        help="Run eval/log/ragas agents concurrently")
    parser.add_argument("--no-claude", action="store_true",
                        help="Skip Claude-powered scoring in eval agent")
    parser.add_argument("--no-generate", action="store_true",
                        help="Skip /eval/generate in RAGAS agent")
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--no-headless", action="store_true",
                        help="Show browser window during UI tests")
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()

    if not args.all and not args.agents:
        parser.error("Specify --all or --agents")

    agents_to_run = set(args.agents or [])
    if args.all:
        agents_to_run = {"eval", "log", "ui", "ragas"}

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    print(f"\n{'='*60}")
    print(f"COORDINATOR — {ts}")
    print(f"Agents: {sorted(agents_to_run)}")
    print(f"API: {args.api_url}   UI: {args.ui_url}")
    print(f"{'='*60}\n")

    from agents.config import LOG_FILE
    log_file = args.log_file or LOG_FILE

    # Build task list (UI tester always runs last — it's browser-based)
    background_agents = {a for a in agents_to_run if a != "ui"}
    all_results: dict[str, dict] = {}

    # Run background agents (possibly parallel)
    tasks = []
    if "eval" in background_agents:
        tasks.append(("eval", _run_eval, {"api_url": args.api_url, "use_claude": not args.no_claude}))
    if "log" in background_agents:
        tasks.append(("log", _run_log, {"log_file": log_file, "last_n": 500}))
    if "ragas" in background_agents:
        tasks.append(("ragas", _run_ragas, {"api_url": args.api_url, "generate": not args.no_generate}))

    if args.parallel and len(tasks) > 1:
        print(f"Running {len(tasks)} agents in parallel…\n")
        with ThreadPoolExecutor(max_workers=len(tasks)) as ex:
            futures = {ex.submit(fn, **kwargs): label for label, fn, kwargs in tasks}
            for future in as_completed(futures):
                label = futures[future]
                try:
                    _, result = future.result()
                    all_results[label] = result
                    print(f"\n[{label}] ✅ done")
                except Exception as e:
                    all_results[label] = {"error": str(e)}
                    print(f"\n[{label}] ❌ {e}")
    else:
        for label, fn, kwargs in tasks:
            print(f"\n{'─'*40}")
            print(f"Running agent: {label}")
            print(f"{'─'*40}")
            t0 = time.time()
            try:
                _, result = fn(**kwargs)
                all_results[label] = result
                print(f"[{label}] done in {time.time()-t0:.1f}s")
            except Exception as e:
                all_results[label] = {"error": str(e)}
                print(f"[{label}] FAILED: {e}")

    # UI tester last (always sequential — browser needs focus)
    if "ui" in agents_to_run:
        print(f"\n{'─'*40}")
        print("Running agent: ui_tester")
        print(f"{'─'*40}")
        try:
            _, result = _run_ui(
                ui_url=args.ui_url,
                headless=not args.no_headless,
                screenshots=args.screenshots,
            )
            all_results["ui_tester"] = result
        except Exception as e:
            all_results["ui_tester"] = {"error": str(e)}
            print(f"[ui_tester] FAILED: {e}")

    # Master report
    print(f"\n{'='*60}")
    master = _master_report(all_results, ts)
    print(f"MASTER REPORT: {master}")
    print(f"{'='*60}\n")

    # Save raw results
    (REPORT_DIR / f"master_{ts}.json").write_text(
        json.dumps(all_results, indent=2, default=str)
    )

    # Exit code: 1 if any agent failed or had errors
    has_failure = any("error" in r for r in all_results.values())
    sys.exit(1 if has_failure else 0)


if __name__ == "__main__":
    main()
