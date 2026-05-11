"""
agents.py — Specialist agent definitions.

Each agent is an AgentRunner with:
  - A focused system prompt defining its role
  - A curated tool set (only what it needs)
  - A run(task) method that drives its tool-use loop

Agents are called as sub-agents by the orchestrator.
"""

from __future__ import annotations

from agents.sdk.base import AgentRunner
from agents.sdk import tools as T


# ═══════════════════════════════════════════════════════════════════════════════
# TOOL SCHEMAS (Anthropic format)
# ═══════════════════════════════════════════════════════════════════════════════

_QUERY_API = {
    "name": "query_live_api",
    "description": "Send a question to the live /query endpoint and return answer + metadata (sources, scores, faithfulness, elapsed time).",
    "input_schema": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The question to send"},
            "pipeline_opts": {"type": "string", "description": "JSON string of pipeline options (e.g. '{\"enable_cache\": false}'), default '{}'"},
        },
        "required": ["question"],
    },
}

_RUN_GOLDEN = {
    "name": "run_golden_eval",
    "description": "Run golden dataset questions against the live API. Returns pass/fail, keyword coverage, and answer previews for each question.",
    "input_schema": {
        "type": "object",
        "properties": {
            "question_ids": {"type": "string", "description": "Comma-separated IDs to run a subset (e.g. 'gd-001,gd-005'). Empty = run all."},
        },
        "required": [],
    },
}

_GET_BASELINE = {
    "name": "get_eval_baseline",
    "description": "Retrieve the most recent eval run from history to compare current performance against.",
    "input_schema": {"type": "object", "properties": {}, "required": []},
}

_READ_LOGS = {
    "name": "read_recent_logs",
    "description": "Read the last N lines from the API server log file.",
    "input_schema": {
        "type": "object",
        "properties": {
            "lines": {"type": "integer", "description": "How many lines to read (default 300)"},
        },
        "required": [],
    },
}

_SEARCH_LOGS = {
    "name": "search_log_pattern",
    "description": "Search the log file for lines matching a regex pattern. Optionally filter by log level (ERROR/WARNING).",
    "input_schema": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex pattern to search for"},
            "level": {"type": "string", "description": "Optional: filter to ERROR, WARNING, INFO, etc."},
        },
        "required": ["pattern"],
    },
}

_API_HEALTH = {
    "name": "get_api_health",
    "description": "Get current health status, vector store stats, and cache stats from the API.",
    "input_schema": {"type": "object", "properties": {}, "required": []},
}

_DEBUG_RETRIEVAL = {
    "name": "debug_retrieval",
    "description": "Call /debug/search to see raw retrieval scores for a query BEFORE threshold filtering. Essential for diagnosing 'no results' issues.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The query to debug"},
        },
        "required": ["query"],
    },
}

_VECTOR_STATS = {
    "name": "get_vector_store_stats",
    "description": "Get vector store statistics including total chunk count and index info.",
    "input_schema": {"type": "object", "properties": {}, "required": []},
}

_GET_CONFIG = {
    "name": "get_current_config",
    "description": "Read the current .env settings for retrieval, chunking, LLM, and caching.",
    "input_schema": {"type": "object", "properties": {}, "required": []},
}

_PROPOSE_FIX = {
    "name": "propose_config_fix",
    "description": "Propose a configuration change to fix a performance issue. Returns an approved/denied proposal for the orchestrator to review.",
    "input_schema": {
        "type": "object",
        "properties": {
            "setting": {"type": "string", "description": "The .env key to change (e.g. RETRIEVAL_SCORE_THRESHOLD)"},
            "recommended_value": {"type": "string", "description": "The new value to set"},
            "reason": {"type": "string", "description": "Why this change will improve performance"},
        },
        "required": ["setting", "recommended_value", "reason"],
    },
}

_RAGAS_RUN = {
    "name": "run_quick_ragas",
    "description": "Trigger RAGAS evaluation on the existing dataset. Returns faithfulness, answer_relevancy, and context_recall scores.",
    "input_schema": {"type": "object", "properties": {}, "required": []},
}

_RAGAS_HISTORY = {
    "name": "get_ragas_history",
    "description": "Read the last 5 RAGAS evaluation runs to detect performance trends.",
    "input_schema": {"type": "object", "properties": {}, "required": []},
}


# ═══════════════════════════════════════════════════════════════════════════════
# SPECIALIST AGENTS
# ═══════════════════════════════════════════════════════════════════════════════

def make_eval_agent(verbose: bool = True) -> AgentRunner:
    return AgentRunner(
        name="EvalAgent",
        system_prompt="""You are an evaluation specialist for an Enterprise Document Q&A RAG system.

Your job: test the live API against the golden dataset and report findings clearly.

Workflow:
1. Run run_golden_eval() to get pass/fail on all questions.
2. For any FAILED questions, call query_live_api() individually to get more detail.
3. Compare to get_eval_baseline() to identify regressions.
4. Summarise: overall pass rate, which categories fail most, what keywords are missing,
   whether failures are due to retrieval (0 sources), LLM quality, or timeouts.

Be specific: name exact question IDs, missing keywords, and failure patterns.
Keep your final report under 600 words. Use bullet points.""",
        tools=[_QUERY_API, _RUN_GOLDEN, _GET_BASELINE],
        tool_handlers={
            "query_live_api": T.query_live_api,
            "run_golden_eval": T.run_golden_eval,
            "get_eval_baseline": T.get_eval_baseline,
        },
        verbose=verbose,
    )


def make_log_agent(verbose: bool = True) -> AgentRunner:
    return AgentRunner(
        name="LogAgent",
        system_prompt="""You are a log analysis specialist for an Enterprise RAG API (FastAPI + LangGraph + Pinecone).

Your job: find actionable error patterns in the logs and explain their impact.

Workflow:
1. Call get_api_health() to see current system state.
2. Call read_recent_logs() to scan recent activity.
3. Use search_log_pattern() to find specific ERROR/WARNING patterns.
4. Identify: which modules are failing, error frequency, any patterns around specific endpoints.
5. Summarise: top 3 error categories, likely root causes, and impact on user queries.

Be concise. Focus on errors that directly affect query quality or ingestion reliability.""",
        tools=[_READ_LOGS, _SEARCH_LOGS, _API_HEALTH],
        tool_handlers={
            "read_recent_logs": T.read_recent_logs,
            "search_log_pattern": T.search_log_pattern,
            "get_api_health": T.get_api_health,
        },
        verbose=verbose,
    )


def make_diagnostic_agent(verbose: bool = True) -> AgentRunner:
    return AgentRunner(
        name="DiagnosticAgent",
        system_prompt="""You are a retrieval diagnostic specialist for an Enterprise RAG system.

Your job: investigate why specific queries fail to retrieve relevant documents.

Workflow:
1. Call get_current_config() to understand current threshold and retrieval settings.
2. Call get_vector_store_stats() to verify documents are indexed.
3. Call debug_retrieval() with 2–3 representative failing queries to see raw scores.
4. Analyse: are raw scores above 0 (index has data) but below threshold (filtering too aggressively)?
   Or are scores genuinely low (embedding mismatch, wrong query)?
5. If threshold is the issue, call propose_config_fix() with a specific recommended value.
6. Summarise findings and proposals clearly.

The most common issues:
- RETRIEVAL_SCORE_THRESHOLD too high (0.3 with RRF = everything filtered)
- Empty vector index (no documents ingested)
- BM25/hybrid score scale mismatch with cosine threshold""",
        tools=[_DEBUG_RETRIEVAL, _VECTOR_STATS, _GET_CONFIG, _PROPOSE_FIX],
        tool_handlers={
            "debug_retrieval": T.debug_retrieval,
            "get_vector_store_stats": T.get_vector_store_stats,
            "get_current_config": T.get_current_config,
            "propose_config_fix": T.propose_config_fix,
        },
        verbose=verbose,
    )


def make_ragas_agent(verbose: bool = True) -> AgentRunner:
    return AgentRunner(
        name="RagasAgent",
        system_prompt="""You are a RAGAS evaluation specialist for an Enterprise RAG system.

Your job: run RAGAS metrics and interpret faithfulness, relevancy, and recall scores.

Workflow:
1. Call get_ragas_history() to see trend over previous runs.
2. Call run_quick_ragas() to get current scores.
3. Compare: did any metric drop significantly?
4. Interpret: faithfulness < 0.6 = hallucination risk, recall < 0.6 = missing context.
5. If faithfulness is low but retrieval seems fine, the LLM is fabricating.
   If recall is low, the retrieval threshold is too strict.
6. Report: metric values, trend direction, specific concerns, and recommended action.

Note: RAGAS eval can take 5–10 minutes. Be patient.""",
        tools=[_RAGAS_RUN, _RAGAS_HISTORY],
        tool_handlers={
            "run_quick_ragas": T.run_quick_ragas,
            "get_ragas_history": T.get_ragas_history,
        },
        verbose=verbose,
    )
