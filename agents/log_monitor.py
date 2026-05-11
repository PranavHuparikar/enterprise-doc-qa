"""
log_monitor.py — Log analysis and error classification agent.

Two modes:
  scan    — read last N lines of the log file (or stdin), classify errors with Claude
  watch   — tail the log file continuously, alert on new errors in real-time

Usage:
    python agents/log_monitor.py scan [--lines 500] [--log-file logs/app.log]
    python agents/log_monitor.py watch [--log-file logs/app.log]
    cat server.log | python agents/log_monitor.py scan --stdin
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from agents.config import ANTHROPIC_MODEL, LOG_FILE, REPORT_DIR


# ── Log parsing ───────────────────────────────────────────────────────────────

_LOG_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*\|\s*"
    r"(?P<level>\w+)\s*\|\s*"
    r"(?P<module>[^\|]+?)\s*\|\s*"
    r"(?P<msg>.+)"
)


def parse_lines(lines: list[str]) -> list[dict]:
    parsed = []
    for line in lines:
        m = _LOG_RE.match(line.strip())
        if m:
            parsed.append({
                "ts": m.group("ts"),
                "level": m.group("level").upper(),
                "module": m.group("module").strip(),
                "msg": m.group("msg").strip(),
            })
    return parsed


def extract_issues(parsed: list[dict]) -> list[dict]:
    return [p for p in parsed if p["level"] in ("ERROR", "WARNING", "CRITICAL")]


# ── Claude analysis ───────────────────────────────────────────────────────────

def analyse_with_claude(issues: list[dict]) -> str:
    """Send grouped issues to Claude for triage and fix suggestions."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return "(Set ANTHROPIC_API_KEY to enable Claude log analysis)"

    # Group by module and level for concise context
    grouped: dict[str, list[str]] = defaultdict(list)
    for issue in issues[:50]:  # cap at 50 issues to stay within token budget
        grouped[issue["module"]].append(f"[{issue['level']}] {issue['msg']}")

    context = "\n".join(
        f"Module: {mod}\n" + "\n".join(f"  {m}" for m in msgs[:5])
        for mod, msgs in grouped.items()
    )

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=800,
            messages=[{
                "role": "user",
                "content": (
                    "You are a backend engineer reviewing log errors for an enterprise RAG system "
                    "(FastAPI + LangGraph + Pinecone + Celery).\n\n"
                    f"Log issues:\n{context}\n\n"
                    "For each module with errors:\n"
                    "1. Classify severity: CRITICAL / HIGH / LOW\n"
                    "2. Identify root cause (one sentence)\n"
                    "3. Suggested fix (one sentence)\n"
                    "Format as a bullet list. Be concise."
                ),
            }],
        )
        return msg.content[0].text.strip()
    except Exception as e:
        return f"(Claude analysis failed: {e})"


# ── Report generation ─────────────────────────────────────────────────────────

def generate_report(issues: list[dict], claude_analysis: str, source: str) -> Path:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    by_level: dict[str, list[dict]] = defaultdict(list)
    by_module: dict[str, list[dict]] = defaultdict(list)
    for issue in issues:
        by_level[issue["level"]].append(issue)
        by_module[issue["module"]].append(issue)

    lines = [
        f"# Log Monitor Report — {ts}",
        f"\n**Source:** {source}  ",
        f"**Total issues:** {len(issues)}  ",
        f"**Errors:** {len(by_level.get('ERROR', []))}  ",
        f"**Warnings:** {len(by_level.get('WARNING', []))}  ",
        f"**Critical:** {len(by_level.get('CRITICAL', []))}",
        "\n## Claude Analysis\n",
        claude_analysis,
        "\n## Issues by Module\n",
    ]

    for module, module_issues in sorted(by_module.items()):
        lines.append(f"\n### `{module}` ({len(module_issues)} issues)\n")
        for issue in module_issues[:10]:
            icon = "🔴" if issue["level"] == "ERROR" else "🟡"
            lines.append(f"- {icon} `{issue['ts']}` — {issue['msg'][:120]}")
        if len(module_issues) > 10:
            lines.append(f"  _(+ {len(module_issues) - 10} more)_")

    lines.append("\n## Recent Errors (chronological)\n")
    for issue in [i for i in issues if i["level"] == "ERROR"][-20:]:
        lines.append(f"- `{issue['ts']}` **{issue['module']}**: {issue['msg'][:150]}")

    md_path = REPORT_DIR / f"log_{ts}.md"
    md_path.write_text("\n".join(lines))

    json_path = REPORT_DIR / f"log_{ts}.json"
    json_path.write_text(json.dumps({
        "timestamp": ts,
        "source": source,
        "total_issues": len(issues),
        "by_level": {k: len(v) for k, v in by_level.items()},
        "issues": issues[:200],
    }, indent=2))

    return md_path


# ── Scan mode ─────────────────────────────────────────────────────────────────

def scan(log_file: Path | None, last_n: int, from_stdin: bool) -> dict:
    if from_stdin:
        raw = sys.stdin.readlines()
        source = "stdin"
    elif log_file and log_file.exists():
        with open(log_file) as f:
            all_lines = f.readlines()
        raw = all_lines[-last_n:]
        source = str(log_file)
    else:
        print(f"Log file not found: {log_file}")
        print("Tip: start the API with: uvicorn src.api.main:app > logs/app.log 2>&1")
        return {"error": "log file not found"}

    parsed = parse_lines(raw)
    issues = extract_issues(parsed)

    print(f"Scanned {len(raw)} lines → {len(parsed)} structured → {len(issues)} issues")

    if not issues:
        print("✅ No errors or warnings found.")
        return {"issues": 0}

    print(f"  Errors: {sum(1 for i in issues if i['level'] == 'ERROR')}")
    print(f"  Warnings: {sum(1 for i in issues if i['level'] == 'WARNING')}")
    print("Sending to Claude for analysis…")

    analysis = analyse_with_claude(issues)
    print("\n" + analysis)

    report = generate_report(issues, analysis, source)
    print(f"\nReport saved: {report}")

    return {
        "issues": len(issues),
        "errors": sum(1 for i in issues if i["level"] == "ERROR"),
        "warnings": sum(1 for i in issues if i["level"] == "WARNING"),
        "report": str(report),
        "analysis": analysis,
    }


# ── Watch mode ────────────────────────────────────────────────────────────────

def watch(log_file: Path, alert_threshold: int = 3) -> None:
    """Tail log file and alert when error count crosses threshold in a time window."""
    print(f"Watching {log_file} — press Ctrl+C to stop")
    if not log_file.exists():
        print(f"Log file not found: {log_file}. Waiting for it to appear…")

    seen_errors: list[dict] = []
    last_alert_at = 0.0

    while True:
        try:
            if not log_file.exists():
                time.sleep(2)
                continue

            with open(log_file) as f:
                lines = f.readlines()[-200:]

            parsed = parse_lines(lines)
            new_errors = [p for p in parsed if p["level"] in ("ERROR", "CRITICAL")]

            # Check for errors in last 60 seconds
            now_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            recent = [
                e for e in new_errors
                if e["ts"] > now_str[:16]  # same minute window (cheap compare)
            ]

            if len(recent) >= alert_threshold and time.time() - last_alert_at > 120:
                print(f"\n🚨 ALERT: {len(recent)} errors in current window")
                for e in recent[-5:]:
                    print(f"  [{e['module']}] {e['msg'][:100]}")
                last_alert_at = time.time()
                # Quick Claude triage for real-time alerts
                analysis = analyse_with_claude(recent)
                print("\nQuick triage:", analysis[:400])

            time.sleep(5)

        except KeyboardInterrupt:
            print("\nStopping log watcher.")
            break
        except Exception as e:
            print(f"Watch error: {e}")
            time.sleep(5)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Log monitor agent")
    sub = parser.add_subparsers(dest="mode", required=True)

    scan_p = sub.add_parser("scan", help="Scan last N lines of log file")
    scan_p.add_argument("--lines", type=int, default=500)
    scan_p.add_argument("--log-file", type=Path, default=LOG_FILE)
    scan_p.add_argument("--stdin", action="store_true")

    watch_p = sub.add_parser("watch", help="Tail log file and alert on errors")
    watch_p.add_argument("--log-file", type=Path, default=LOG_FILE)
    watch_p.add_argument("--threshold", type=int, default=3,
                         help="Alert when this many errors appear in a time window")

    args = parser.parse_args()

    if args.mode == "scan":
        scan(args.log_file, args.lines, args.stdin)
    else:
        watch(args.log_file, args.threshold)
