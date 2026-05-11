"""
tools.py — All tool implementations available to SDK agents.

Each function is a real implementation that talks to the live API,
reads files, or inspects the codebase. Tool defs (Anthropic schema dicts)
are grouped by the agent that uses them.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import requests

from agents.config import (
    API_URL, GOLDEN_DATASET, EVAL_HISTORY, REPORT_DIR,
    HTTP_TIMEOUT, MIN_KEYWORD_PASS_RATE,
)
from agents.sdk.eval_config import get_eval_config

ROOT = Path(__file__).parent.parent.parent
ENV_FILE = ROOT / ".env"
LOG_FILE = ROOT / "logs" / "app.log"
RAGAS_HISTORY = ROOT / "monitoring" / "ragas_history.json"
SAFE_CONFIG_KEYS = {
    "RETRIEVAL_SCORE_THRESHOLD", "RETRIEVAL_TOP_K", "CHUNK_SIZE", "CHUNK_OVERLAP",
    "AGENT_MAX_ITERATIONS", "LLM_TEMPERATURE", "CACHE_SIMILARITY_THRESHOLD",
}


# ═══════════════════════════════════════════════════════════════════════════════
# EVAL AGENT TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

def query_live_api(question: str, pipeline_opts: str = "{}") -> str:
    """POST question to the configured /query endpoint, return answer + metadata."""
    cfg = get_eval_config().api
    try:
        opts = json.loads(pipeline_opts) if isinstance(pipeline_opts, str) else pipeline_opts
        body = {cfg.query_field: question}
        if opts:
            body["pipeline"] = opts
        t0 = time.time()
        r = requests.post(
            f"{cfg.base_url}{cfg.query_endpoint}",
            json=body,
            timeout=cfg.timeout_seconds,
        )
        elapsed = round(time.time() - t0, 2)
        r.raise_for_status()
        data = r.json()
        return json.dumps({
            "answer": data.get(cfg.answer_field, "")[:600],
            "sources": data.get(cfg.sources_field, []),
            "cache_hit": data.get("cache_hit", False),
            "faithfulness_score": data.get("faithfulness_score", -1),
            "chunk_scores_count": len(data.get("chunk_scores", [])),
            "warnings": data.get("warnings", []),
            "elapsed_seconds": elapsed,
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


def run_golden_eval(question_ids: str = "") -> str:
    """
    Run golden dataset questions against the configured API.
    question_ids: comma-separated IDs to run subset, empty = all.
    Supports keyword / semantic / llm_judge / hybrid eval strategies.
    Returns JSON with pass/fail per question.
    """
    from agents.sdk.evaluator import run_eval

    project_cfg = get_eval_config()
    dataset_path = ROOT / project_cfg.golden_dataset_path
    if not dataset_path.exists():
        # Fallback to legacy location
        dataset_path = GOLDEN_DATASET
    if not dataset_path.exists():
        return json.dumps({"error": f"Golden dataset not found: {dataset_path}"})

    ids_filter = {q.strip() for q in question_ids.split(",") if q.strip()}
    try:
        result = run_eval(
            dataset_path=dataset_path,
            question_ids=ids_filter,
            api_cfg=project_cfg.api,
            eval_strategy=project_cfg.eval.strategy,
            min_answer_length=project_cfg.eval.min_answer_length,
        )
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def get_eval_baseline() -> str:
    """Return the most recent eval run from history for comparison."""
    if not EVAL_HISTORY.exists():
        return json.dumps({"message": "No baseline found — this is the first run."})
    history = json.loads(EVAL_HISTORY.read_text())
    if not history:
        return json.dumps({"message": "History is empty."})
    return json.dumps(history[-1], indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# LOG AGENT TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

def read_recent_logs(lines: int = 300) -> str:
    """Read last N lines from the API server log file."""
    log = Path(os.environ.get("LOG_FILE", str(LOG_FILE)))
    if not log.exists():
        return f"Log file not found: {log}. Start API with: uvicorn ... > logs/app.log 2>&1"
    with open(log) as f:
        all_lines = f.readlines()
    tail = all_lines[-lines:]
    return "".join(tail)


def search_log_pattern(pattern: str, level: str = "") -> str:
    """Search log lines matching a regex pattern, optionally filtered by level (ERROR/WARNING)."""
    log = Path(os.environ.get("LOG_FILE", str(LOG_FILE)))
    if not log.exists():
        return f"Log file not found: {log}"
    with open(log) as f:
        all_lines = f.readlines()
    matches = []
    for line in all_lines:
        if level and level.upper() not in line:
            continue
        if re.search(pattern, line, re.IGNORECASE):
            matches.append(line.strip())
    return "\n".join(matches[-50:]) if matches else f"No matches for pattern='{pattern}'"


def get_api_health() -> str:
    """Get current API health, stats, and cache stats."""
    cfg = get_eval_config().api
    results = {}
    for endpoint in [
        cfg.health_endpoint,
        cfg.stats_endpoint,
        cfg.cache_stats_endpoint,
    ]:
        if not endpoint:
            continue
        try:
            r = requests.get(f"{cfg.base_url}{endpoint}", timeout=10)
            results[endpoint] = r.json()
        except Exception as e:
            results[endpoint] = {"error": str(e)}
    return json.dumps(results, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC AGENT TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

def debug_retrieval(query: str) -> str:
    """
    Call the debug search endpoint to get raw retrieval scores before threshold filtering.
    Shows what the vector store actually found and what scores it returned.
    """
    cfg = get_eval_config().api
    if not cfg.debug_search_endpoint:
        return json.dumps({"error": "debug_search_endpoint not configured"})
    try:
        r = requests.get(
            f"{cfg.base_url}{cfg.debug_search_endpoint}",
            params={cfg.debug_search_query_param: query, "top_k": 10},
            timeout=HTTP_TIMEOUT,
        )
        r.raise_for_status()
        return json.dumps(r.json(), indent=2)
    except Exception as e:
        return f"Debug search failed: {e}"


def get_vector_store_stats() -> str:
    """Get vector store statistics — total chunks, index info."""
    try:
        r = requests.get(f"{API_URL}/stats", timeout=15)
        r.raise_for_status()
        return json.dumps(r.json(), indent=2)
    except Exception as e:
        return f"Stats fetch failed: {e}"


def get_current_config() -> str:
    """Read the current .env settings relevant to retrieval performance."""
    relevant_keys = {
        "RETRIEVAL_SCORE_THRESHOLD", "RETRIEVAL_TOP_K", "CHUNK_SIZE", "CHUNK_OVERLAP",
        "LLM_MODEL", "EMBEDDING_MODEL", "VECTOR_STORE_TYPE", "HYBRID_ALPHA",
        "USE_RRF", "ENABLE_RERANKING", "ENABLE_QUERY_OPTIMIZATION",
        "ENABLE_CRAG", "AGENT_MAX_ITERATIONS", "ENABLE_FAITHFULNESS_CHECK",
        "CACHE_SIMILARITY_THRESHOLD", "LLM_TEMPERATURE",
    }
    if not ENV_FILE.exists():
        return "No .env file found."
    config = {}
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if key in relevant_keys:
            config[key] = val.strip()
    return json.dumps(config, indent=2)


def propose_config_fix(setting: str, recommended_value: str, reason: str) -> str:
    """
    Propose a configuration change. Only SAFE_CONFIG_KEYS are allowed.
    Returns a structured proposal — the orchestrator decides whether to apply it.
    """
    setting = setting.upper().strip()
    if setting not in SAFE_CONFIG_KEYS:
        return json.dumps({
            "approved": False,
            "reason": f"'{setting}' is not in the safe-to-modify list: {sorted(SAFE_CONFIG_KEYS)}",
        })
    # Read current value
    current = "not set"
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if line.strip().startswith(setting + "="):
                current = line.split("=", 1)[1].strip()
                break
    return json.dumps({
        "approved": True,
        "setting": setting,
        "current_value": current,
        "recommended_value": recommended_value,
        "reason": reason,
        "instruction": "Pass this proposal to apply_config_fix in the orchestrator.",
    })


# ═══════════════════════════════════════════════════════════════════════════════
# RAGAS AGENT TOOLS
# ═══════════════════════════════════════════════════════════════════════════════

def run_quick_ragas() -> str:
    """Trigger /eval/run on the existing dataset (no generation). Returns RAGAS metrics."""
    try:
        r = requests.post(f"{API_URL}/eval/run", json={}, timeout=600)
        r.raise_for_status()
        return json.dumps(r.json(), indent=2)
    except requests.exceptions.Timeout:
        return json.dumps({"error": "RAGAS eval timed out (>10 min)"})
    except Exception as e:
        return json.dumps({"error": str(e)})


def get_ragas_history() -> str:
    """Read historical RAGAS scores to detect trends."""
    if not RAGAS_HISTORY.exists():
        return json.dumps({"message": "No RAGAS history found."})
    history = json.loads(RAGAS_HISTORY.read_text())
    return json.dumps(history[-5:], indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR TOOLS — apply fixes, write reports
# ═══════════════════════════════════════════════════════════════════════════════

def apply_config_fix(setting: str, new_value: str, reason: str) -> str:
    """
    Apply a safe configuration change to .env.
    Only keys in SAFE_CONFIG_KEYS are permitted.
    Backs up .env before modifying.
    """
    setting = setting.upper().strip()
    if setting not in SAFE_CONFIG_KEYS:
        return f"BLOCKED: '{setting}' is not in the safe list."

    if not ENV_FILE.exists():
        return "No .env file found — cannot apply fix."

    # Backup
    backup = ENV_FILE.with_suffix(".env.bak")
    backup.write_text(ENV_FILE.read_text())

    lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    # Strip reason to ASCII to avoid encoding issues in .env files on Windows
    safe_reason = reason.encode("ascii", errors="replace").decode("ascii")
    new_lines = []
    applied = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(setting + "=") or stripped.startswith(f"# {setting}="):
            new_lines.append(f"{setting}={new_value}  # auto-fixed: {safe_reason}")
            applied = True
        else:
            new_lines.append(line)

    if not applied:
        new_lines.append(f"\n{setting}={new_value}  # auto-added: {safe_reason}")

    ENV_FILE.write_text("\n".join(new_lines), encoding="utf-8")
    return (
        f"✅ Applied: {setting}={new_value}\n"
        f"Reason: {reason}\n"
        f"Backup: {backup}\n"
        "NOTE: API server must be restarted for changes to take effect."
    )


def write_improvement_report(
    findings: str,
    fixes_applied: str,
    performance_delta: str,
    next_steps: str,
) -> str:
    """Write the final master improvement report to monitoring/reports/."""
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    md = "\n".join([
        f"# Autonomous Improvement Report — {ts}",
        f"\n**Generated by:** Multi-Agent Orchestrator  ",
        f"**Timestamp:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        "\n## Findings\n",
        findings,
        "\n## Fixes Applied\n",
        fixes_applied,
        "\n## Performance Delta\n",
        performance_delta,
        "\n## Next Steps\n",
        next_steps,
    ])
    path = REPORT_DIR / f"improvement_{ts}.md"
    path.write_text(md, encoding="utf-8")
    return f"Report written to: {path}"
