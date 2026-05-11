"""
eval_config.py — Generalized configuration for the multi-agent RAG evaluator.

Supports any RAG system that exposes an HTTP query endpoint.
Configure once per project; the eval/diagnostic/log agents reuse the same
AgentRunner and orchestrator logic unchanged.

Usage:
    # Project-specific config file (JSON or YAML)
    eval_config.json:
    {
        "project_name": "My RAG System",
        "api": {
            "base_url": "http://localhost:8000",
            "query_endpoint": "/query",
            "query_field": "query",
            "answer_field": "answer",
            "sources_field": "sources",
            "health_endpoint": "/health"
        },
        "eval": {
            "strategy": "hybrid",
            "keyword_pass_rate": 0.7,
            "min_answer_length": 20
        },
        "golden_dataset": "tests/golden_dataset.json"
    }

    # Or pass as environment variables:
    RAG_EVAL_CONFIG=path/to/eval_config.json python -m agents.sdk.run

Golden dataset format (project-agnostic):
    [
        {
            "id": "q-001",
            "question": "What is the chunk size?",
            "category": "config",
            "expected_keywords": ["512", "chunk", "size"],
            "expected_answer": "The chunk size is 512 tokens.",   # optional
            "tags": ["technical"]
        }
    ]

Eval strategies:
    keyword  — expected_keywords present in answer (current default)
    semantic — cosine similarity between answer and expected_answer (requires sentence-transformers)
    llm_judge — Claude grades answer quality against expected_answer (most accurate, costs tokens)
    hybrid   — keyword + semantic, both must pass
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

EvalStrategy = Literal["keyword", "semantic", "llm_judge", "hybrid"]


@dataclass
class ApiConfig:
    base_url: str = "http://localhost:8000"
    query_endpoint: str = "/query"
    query_field: str = "query"
    answer_field: str = "answer"
    sources_field: str = "sources"
    health_endpoint: str = "/health"
    stats_endpoint: str = "/stats"
    cache_stats_endpoint: str = "/cache/stats"
    debug_search_endpoint: str = "/debug/search"
    debug_search_query_param: str = "q"
    timeout_seconds: int = 60


@dataclass
class EvalConfig:
    strategy: EvalStrategy = "keyword"
    keyword_pass_rate: float = 0.7
    min_answer_length: int = 20
    semantic_threshold: float = 0.75
    llm_judge_model: str = "claude-haiku-4-5-20251001"
    llm_judge_pass_score: float = 0.7


@dataclass
class ProjectEvalConfig:
    project_name: str = "RAG System"
    api: ApiConfig = field(default_factory=ApiConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    golden_dataset_path: str = "tests/golden_dataset.json"
    eval_history_path: str = "monitoring/eval_history.json"
    report_dir: str = "monitoring/reports"
    log_file: str = "logs/app.log"

    @classmethod
    def from_dict(cls, d: dict) -> "ProjectEvalConfig":
        api_d = d.get("api", {})
        eval_d = d.get("eval", {})
        return cls(
            project_name=d.get("project_name", "RAG System"),
            api=ApiConfig(**{k: v for k, v in api_d.items() if k in ApiConfig.__dataclass_fields__}),
            eval=EvalConfig(**{k: v for k, v in eval_d.items() if k in EvalConfig.__dataclass_fields__}),
            golden_dataset_path=d.get("golden_dataset", "tests/golden_dataset.json"),
            eval_history_path=d.get("eval_history", "monitoring/eval_history.json"),
            report_dir=d.get("report_dir", "monitoring/reports"),
            log_file=d.get("log_file", "logs/app.log"),
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> "ProjectEvalConfig":
        """
        Load config from JSON file. Falls back to defaults if not found.
        Checks: explicit path → RAG_EVAL_CONFIG env var → eval_config.json in cwd.
        """
        if path is None:
            path = os.environ.get("RAG_EVAL_CONFIG", "eval_config.json")

        p = Path(path)
        if p.exists():
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

        return cls()  # defaults — works for this project out of the box


# Module-level singleton — loaded once, reused by all tools
_config: ProjectEvalConfig | None = None


def get_eval_config() -> ProjectEvalConfig:
    global _config
    if _config is None:
        _config = ProjectEvalConfig.load()
    return _config


def set_eval_config(cfg: ProjectEvalConfig) -> None:
    """Override config at runtime (e.g. from CLI args)."""
    global _config
    _config = cfg
