"""
orchestrator.py — Multi-agent orchestrator with blackboard shared state.

Improvements over v1:
  1. Blackboard pattern: `shared_state` dict accumulates findings from every
     sub-agent and is injected into each subsequent agent's task message.
     Agents don't re-discover what previous agents already found.

  2. Parallel sub-agents: DiagnosticAgent and LogAgent are independent — they
     both need the eval results but not each other. They now run concurrently
     via ThreadPoolExecutor, cutting wall-clock time by ~50% on that phase.

  3. Retry delegation: AgentRunner handles transient API errors internally
     (rate limits, 529s) with exponential backoff — orchestrator never needs
     to retry at this level.

  4. Structured result parsing: orchestrator extracts key facts (pass rate,
     failing IDs) from sub-agent text using lightweight regex so it can make
     informed routing decisions rather than passing raw blobs.

Flow:
  1. EvalAgent     → pass rate + failing question IDs            [sequential — baseline]
  2. DiagnosticAgent + LogAgent                                  [PARALLEL — independent]
  3. apply_config_fix (if proposed)
  4. verify_improvement (re-eval)
  5. RagasAgent (optional)
  6. write_improvement_report
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from agents.sdk.base import AgentRunner
from agents.sdk.agents import (
    make_eval_agent,
    make_log_agent,
    make_diagnostic_agent,
    make_ragas_agent,
)
from agents.sdk import tools as T


# ── Shared-state helpers ──────────────────────────────────────────────────────

def _extract_pass_rate(text: str) -> float | None:
    """Parse pass rate from agent report text (e.g. '87.5%' or '0.875')."""
    m = re.search(r"pass.?rate[:\s]+([0-9]+\.?[0-9]*)%", text, re.IGNORECASE)
    if m:
        return round(float(m.group(1)) / 100, 3)
    m = re.search(r"([0-9]+\.?[0-9]*)\s*/\s*([0-9]+)\s+passed", text, re.IGNORECASE)
    if m:
        return round(int(m.group(1)) / int(m.group(2)), 3)
    return None


def _extract_failing_ids(text: str) -> list[str]:
    """Extract question IDs mentioned as failed (e.g. gd-001, gd-004)."""
    return re.findall(r"\bgd-\d{3}\b", text)


# ── Sub-agent wrappers ────────────────────────────────────────────────────────

def _run_eval(task: str, shared_state: dict, verbose: bool) -> str:
    agent = make_eval_agent(verbose=verbose)
    return agent.run(task, shared_state=shared_state)


def _run_log(focus: str, shared_state: dict, verbose: bool) -> str:
    agent = make_log_agent(verbose=verbose)
    return agent.run(focus, shared_state=shared_state)


def _run_diagnostic(issue: str, shared_state: dict, verbose: bool) -> str:
    agent = make_diagnostic_agent(verbose=verbose)
    return agent.run(issue, shared_state=shared_state)


def _run_ragas(task: str, shared_state: dict, verbose: bool) -> str:
    agent = make_ragas_agent(verbose=verbose)
    return agent.run(task, shared_state=shared_state)


# ── Orchestrator tool schemas ─────────────────────────────────────────────────

ORCHESTRATOR_TOOLS = [
    {
        "name": "run_eval_agent",
        "description": (
            "Run the Evaluation Agent to test the live API against the golden question dataset. "
            "Returns pass rate, failing question IDs, missing keywords, and comparison to baseline. "
            "Always start here."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Task for the eval agent"},
            },
            "required": ["task"],
        },
    },
    {
        "name": "run_parallel_diagnosis",
        "description": (
            "Run DiagnosticAgent and LogAgent in PARALLEL (they are independent). "
            "Use this instead of calling them separately — it saves ~50% time. "
            "Provide both the diagnostic issue and the log focus in one call."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "diagnostic_issue": {
                    "type": "string",
                    "description": "Issue for DiagnosticAgent (e.g. 'gd-001, gd-004 return 0 sources')",
                },
                "log_focus": {
                    "type": "string",
                    "description": "Focus for LogAgent (e.g. 'retrieval errors and threshold warnings')",
                },
            },
            "required": ["diagnostic_issue", "log_focus"],
        },
    },
    {
        "name": "run_log_agent",
        "description": "Run LogAgent alone (use run_parallel_diagnosis when also needing DiagnosticAgent).",
        "input_schema": {
            "type": "object",
            "properties": {
                "focus": {"type": "string"},
            },
            "required": ["focus"],
        },
    },
    {
        "name": "run_diagnostic_agent",
        "description": "Run DiagnosticAgent alone (use run_parallel_diagnosis when also needing LogAgent).",
        "input_schema": {
            "type": "object",
            "properties": {
                "issue": {"type": "string"},
            },
            "required": ["issue"],
        },
    },
    {
        "name": "run_ragas_agent",
        "description": (
            "Run RAGAS evaluation for faithfulness, answer relevancy, and context recall. "
            "Slower (5–10 min). Use after retrieval is confirmed working."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
            },
            "required": ["task"],
        },
    },
    {
        "name": "apply_config_fix",
        "description": (
            "Apply a safe configuration fix to .env. "
            "Only permitted for: RETRIEVAL_SCORE_THRESHOLD, RETRIEVAL_TOP_K, CHUNK_SIZE, "
            "CHUNK_OVERLAP, AGENT_MAX_ITERATIONS, LLM_TEMPERATURE, CACHE_SIMILARITY_THRESHOLD. "
            "Always explain why before applying."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "setting": {"type": "string"},
                "new_value": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["setting", "new_value", "reason"],
        },
    },
    {
        "name": "verify_improvement",
        "description": "Re-run eval to verify a fix improved pass rate. Always run after apply_config_fix.",
        "input_schema": {
            "type": "object",
            "properties": {
                "context": {"type": "string"},
            },
            "required": ["context"],
        },
    },
    {
        "name": "write_improvement_report",
        "description": "Write the final improvement report summarising all findings, fixes, and performance delta.",
        "input_schema": {
            "type": "object",
            "properties": {
                "findings": {"type": "string"},
                "fixes_applied": {"type": "string"},
                "performance_delta": {"type": "string"},
                "next_steps": {"type": "string"},
            },
            "required": ["findings", "fixes_applied", "performance_delta", "next_steps"],
        },
    },
]


# ── Tool handlers (closures over shared_state) ────────────────────────────────

def _make_tool_handlers(shared_state: dict, sub_verbose: bool) -> dict:
    """
    Build tool handler closures that capture `shared_state`.
    Each handler injects the current blackboard into the sub-agent and
    writes the agent's findings back to the blackboard after completion.
    """

    def run_eval_agent(task: str) -> str:
        result = _run_eval(task, shared_state, sub_verbose)
        shared_state["eval_report"] = result[:1000]
        pr = _extract_pass_rate(result)
        if pr is not None:
            shared_state["pass_rate"] = pr
        ids = _extract_failing_ids(result)
        if ids:
            shared_state["failing_ids"] = ", ".join(ids)
        return result

    def run_parallel_diagnosis(diagnostic_issue: str, log_focus: str) -> str:
        """Run DiagnosticAgent and LogAgent concurrently, merge results."""
        diag_result: str = ""
        log_result: str = ""

        with ThreadPoolExecutor(max_workers=2) as ex:
            f_diag = ex.submit(_run_diagnostic, diagnostic_issue, dict(shared_state), sub_verbose)
            f_log = ex.submit(_run_log, log_focus, dict(shared_state), sub_verbose)

            for future in as_completed([f_diag, f_log]):
                if future is f_diag:
                    diag_result = future.result()
                    shared_state["diagnostic_report"] = diag_result[:800]
                else:
                    log_result = future.result()
                    shared_state["log_report"] = log_result[:800]

        return (
            "=== DiagnosticAgent ===\n" + diag_result +
            "\n\n=== LogAgent ===\n" + log_result
        )

    def run_log_agent(focus: str) -> str:
        result = _run_log(focus, shared_state, sub_verbose)
        shared_state["log_report"] = result[:800]
        return result

    def run_diagnostic_agent(issue: str) -> str:
        result = _run_diagnostic(issue, shared_state, sub_verbose)
        shared_state["diagnostic_report"] = result[:800]
        return result

    def run_ragas_agent(task: str) -> str:
        result = _run_ragas(task, shared_state, sub_verbose)
        shared_state["ragas_report"] = result[:600]
        return result

    def verify_improvement(context: str) -> str:
        task = f"Re-run golden eval to verify improvement. Context: {context}"
        result = _run_eval(task, shared_state, sub_verbose)
        pr = _extract_pass_rate(result)
        if pr is not None:
            shared_state["pass_rate_after_fix"] = pr
            before = shared_state.get("pass_rate", "?")
            shared_state["improvement_delta"] = f"{before} → {pr}"
        return result

    return {
        "run_eval_agent": run_eval_agent,
        "run_parallel_diagnosis": run_parallel_diagnosis,
        "run_log_agent": run_log_agent,
        "run_diagnostic_agent": run_diagnostic_agent,
        "run_ragas_agent": run_ragas_agent,
        "apply_config_fix": T.apply_config_fix,
        "verify_improvement": verify_improvement,
        "write_improvement_report": T.write_improvement_report,
    }


# ── Orchestrator system prompt ────────────────────────────────────────────────

ORCHESTRATOR_PROMPT = """You are the Orchestrator for an Enterprise Document Q&A RAG system.
You coordinate specialist sub-agents to evaluate performance, diagnose issues, apply fixes,
and verify improvements — all autonomously.

IMPORTANT: Each sub-agent already receives context from previous agents via shared state.
Do NOT re-describe findings in your tool inputs — agents will read them automatically.

Your workflow:
1. ALWAYS start with run_eval_agent to establish a baseline pass rate.
2. If pass rate < 80% or specific questions fail:
   a. Use run_parallel_diagnosis (NOT separate calls) — it runs DiagnosticAgent and
      LogAgent concurrently, saving ~50% time. Provide both issues in one call.
3. If diagnostic_agent proposes a config fix:
   a. Apply it with apply_config_fix.
   b. Immediately run verify_improvement to measure the delta.
   c. If it made things worse, revert with another apply_config_fix.
4. After retrieval issues are resolved, run_ragas_agent for LLM quality metrics.
5. ALWAYS end with write_improvement_report.

Decision rules:
- If pass_rate >= 0.8 on first eval: skip diagnostics, run RAGAS quality check.
- If 0 sources in multiple answers: retrieval threshold is the first suspect.
- If answers exist but keywords are missing: LLM quality or reranking issue.
- Never apply a fix without running verify_improvement afterwards.
- Apply at most 2 config fixes per session to avoid over-tuning.
- Prefer run_parallel_diagnosis over separate run_log_agent + run_diagnostic_agent calls.

Be decisive. Make a call based on evidence, apply it, and verify.
Your final report must include before/after pass rates and metric deltas."""


# ── Entry point ───────────────────────────────────────────────────────────────

def run(
    goal: str = "Evaluate and improve RAG system performance",
    skip_ragas: bool = False,
    verbose: bool = True,
    sub_verbose: bool = False,
) -> str:
    """
    Run the full multi-agent orchestration loop.

    Args:
        goal:        The high-level task description.
        skip_ragas:  Skip RAGAS eval (faster, saves API calls).
        verbose:     Show orchestrator's tool calls.
        sub_verbose: Show sub-agents' tool calls (very detailed).
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise EnvironmentError(
            "Set ANTHROPIC_API_KEY before running. "
            "Get a key at console.anthropic.com."
        )

    print("\n" + "=" * 70)
    print("MULTI-AGENT ORCHESTRATOR — STARTING")
    print(f"Goal: {goal}")
    print(f"Skip RAGAS: {skip_ragas}")
    print("=" * 70 + "\n")

    if skip_ragas:
        goal += " (Skip the RAGAS eval step — focus on golden dataset and diagnostics only.)"

    # Shared blackboard — orchestrator owns it, sub-agents read it via injection
    shared_state: dict = {}

    orchestrator = AgentRunner(
        name="Orchestrator",
        system_prompt=ORCHESTRATOR_PROMPT,
        tools=ORCHESTRATOR_TOOLS,
        tool_handlers=_make_tool_handlers(shared_state, sub_verbose),
        model="claude-sonnet-4-6",
        max_iterations=30,
        max_tokens=8192,
        verbose=verbose,
        max_retries=3,
    )

    t0 = time.time()
    result = orchestrator.run(goal)
    elapsed = round(time.time() - t0, 1)

    print("\n" + "=" * 70)
    print(f"ORCHESTRATION COMPLETE in {elapsed}s")
    if shared_state.get("improvement_delta"):
        print(f"Pass rate: {shared_state['improvement_delta']}")
    print("=" * 70)
    print(result)

    return result
