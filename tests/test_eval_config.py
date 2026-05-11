"""Tests for agents/sdk/eval_config.py — ProjectEvalConfig, get/set_eval_config."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest


# Reset the module-level singleton before each test so tests don't bleed into each other.
@pytest.fixture(autouse=True)
def _reset_singleton():
    import agents.sdk.eval_config as mod
    original = mod._config
    mod._config = None
    yield
    mod._config = original


class TestApiConfig:

    def test_defaults(self):
        from agents.sdk.eval_config import ApiConfig
        cfg = ApiConfig()
        assert cfg.base_url == "http://localhost:8000"
        assert cfg.query_endpoint == "/query"
        assert cfg.query_field == "query"
        assert cfg.answer_field == "answer"
        assert cfg.sources_field == "sources"
        assert cfg.debug_search_query_param == "q"
        assert cfg.timeout_seconds == 60

    def test_custom_values(self):
        from agents.sdk.eval_config import ApiConfig
        cfg = ApiConfig(base_url="http://myapp:9000", query_endpoint="/ask", timeout_seconds=30)
        assert cfg.base_url == "http://myapp:9000"
        assert cfg.query_endpoint == "/ask"
        assert cfg.timeout_seconds == 30


class TestEvalConfig:

    def test_defaults(self):
        from agents.sdk.eval_config import EvalConfig
        cfg = EvalConfig()
        assert cfg.strategy == "keyword"
        assert cfg.keyword_pass_rate == 0.7
        assert cfg.min_answer_length == 20
        assert cfg.semantic_threshold == 0.75
        assert cfg.llm_judge_pass_score == 0.7

    def test_strategy_override(self):
        from agents.sdk.eval_config import EvalConfig
        cfg = EvalConfig(strategy="hybrid", keyword_pass_rate=0.9)
        assert cfg.strategy == "hybrid"
        assert cfg.keyword_pass_rate == 0.9


class TestProjectEvalConfigFromDict:

    def test_minimal_dict_uses_defaults(self):
        from agents.sdk.eval_config import ProjectEvalConfig
        cfg = ProjectEvalConfig.from_dict({})
        assert cfg.project_name == "RAG System"
        assert cfg.api.base_url == "http://localhost:8000"
        assert cfg.eval.strategy == "keyword"

    def test_full_dict_parsed_correctly(self):
        from agents.sdk.eval_config import ProjectEvalConfig
        d = {
            "project_name": "My RAG",
            "api": {
                "base_url": "http://myserver:7000",
                "query_endpoint": "/v1/query",
                "query_field": "q",
                "answer_field": "response",
                "sources_field": "refs",
                "timeout_seconds": 45,
            },
            "eval": {
                "strategy": "llm_judge",
                "keyword_pass_rate": 0.8,
                "min_answer_length": 30,
                "semantic_threshold": 0.8,
            },
            "golden_dataset": "tests/my_dataset.json",
            "report_dir": "reports/",
        }
        cfg = ProjectEvalConfig.from_dict(d)
        assert cfg.project_name == "My RAG"
        assert cfg.api.base_url == "http://myserver:7000"
        assert cfg.api.query_field == "q"
        assert cfg.api.timeout_seconds == 45
        assert cfg.eval.strategy == "llm_judge"
        assert cfg.eval.keyword_pass_rate == 0.8
        assert cfg.golden_dataset_path == "tests/my_dataset.json"

    def test_unknown_api_keys_ignored(self):
        from agents.sdk.eval_config import ProjectEvalConfig
        d = {"api": {"base_url": "http://ok:8000", "nonexistent_key": "ignored"}}
        cfg = ProjectEvalConfig.from_dict(d)
        assert cfg.api.base_url == "http://ok:8000"


class TestProjectEvalConfigLoad:

    def test_load_returns_defaults_when_no_file(self, tmp_path):
        from agents.sdk.eval_config import ProjectEvalConfig
        cfg = ProjectEvalConfig.load(str(tmp_path / "nonexistent.json"))
        assert cfg.project_name == "RAG System"
        assert cfg.api.base_url == "http://localhost:8000"

    def test_load_reads_json_file(self, tmp_path):
        from agents.sdk.eval_config import ProjectEvalConfig
        config_file = tmp_path / "eval_config.json"
        config_file.write_text(json.dumps({
            "project_name": "Test Project",
            "api": {"base_url": "http://test:5000"},
            "eval": {"strategy": "semantic"},
        }), encoding="utf-8")
        cfg = ProjectEvalConfig.load(str(config_file))
        assert cfg.project_name == "Test Project"
        assert cfg.api.base_url == "http://test:5000"
        assert cfg.eval.strategy == "semantic"

    def test_load_uses_env_var_when_no_path(self, tmp_path, monkeypatch):
        from agents.sdk.eval_config import ProjectEvalConfig
        config_file = tmp_path / "custom.json"
        config_file.write_text(json.dumps({"project_name": "EnvVar Project"}), encoding="utf-8")
        monkeypatch.setenv("RAG_EVAL_CONFIG", str(config_file))
        cfg = ProjectEvalConfig.load(None)
        assert cfg.project_name == "EnvVar Project"


class TestGetSetEvalConfig:

    def test_get_returns_default_when_not_set(self):
        from agents.sdk.eval_config import get_eval_config
        cfg = get_eval_config()
        assert cfg is not None
        assert cfg.project_name == "RAG System"

    def test_get_returns_same_instance_twice(self):
        from agents.sdk.eval_config import get_eval_config
        cfg1 = get_eval_config()
        cfg2 = get_eval_config()
        assert cfg1 is cfg2

    def test_set_overrides_singleton(self):
        from agents.sdk.eval_config import get_eval_config, set_eval_config, ProjectEvalConfig
        custom = ProjectEvalConfig(project_name="Override")
        set_eval_config(custom)
        assert get_eval_config() is custom
        assert get_eval_config().project_name == "Override"

    def test_set_then_get_consistent(self):
        from agents.sdk.eval_config import get_eval_config, set_eval_config, ProjectEvalConfig, ApiConfig
        custom = ProjectEvalConfig(
            project_name="Consistent",
            api=ApiConfig(base_url="http://custom:9999"),
        )
        set_eval_config(custom)
        assert get_eval_config().api.base_url == "http://custom:9999"
