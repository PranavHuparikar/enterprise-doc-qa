"""
conftest.py — Shared pytest fixtures for the full test suite.

INTERVIEW TALKING POINT:
"All our tests run without real API keys or models. We mock at
the boundary — the VectorStore, the LLM, and the EmbeddingModel.
This means the test suite completes in ~5 seconds, runs cleanly
in CI with no credentials, and never spends money on OpenAI."
"""

import os
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from dotenv import load_dotenv

load_dotenv()  # load .env so OPENAI_API_KEY and LLM_PROVIDER are visible to tests

# Disable LangSmith tracing — background threads cause access violations on Windows.
os.environ["LANGCHAIN_TRACING_V2"] = "false"
# Disable HuggingFace tokenizer parallelism — spawns forked processes that crash on Windows.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Disable tqdm monitor thread — another background thread that can segfault under pytest.
os.environ.setdefault("TQDM_DISABLE", "1")

import src.api.main  # ensure module is in sys.modules before any patch() resolves it
from src.retrieval.vector_store import RetrievedChunk


# ── Shared mock data ──────────────────────────────────────────────────────────

SAMPLE_CHUNKS = [
    RetrievedChunk(
        content="Total revenue for FY2024 was ₹42 crore, up 18% YoY.",
        source_name="annual_report_2024.pdf",
        chunk_index=0,
        score=0.87,
        metadata={"source": "annual_report_2024.pdf"},
    ),
    RetrievedChunk(
        content="Operating expenses increased by 12% due to headcount growth.",
        source_name="annual_report_2024.pdf",
        chunk_index=1,
        score=0.79,
        metadata={"source": "annual_report_2024.pdf"},
    ),
    RetrievedChunk(
        content="The company has no outstanding debt as of March 2024.",
        source_name="annual_report_2024.pdf",
        chunk_index=2,
        score=0.71,
        metadata={"source": "annual_report_2024.pdf"},
    ),
]


@pytest.fixture
def sample_chunks() -> list[RetrievedChunk]:
    return SAMPLE_CHUNKS.copy()


# ── FastAPI test client ───────────────────────────────────────────────────────

@pytest.fixture
def api_client():
    """
    TestClient with all external dependencies mocked out.
    - VectorStore: returns sample_chunks on search
    - EmbeddingModel: returns a fixed 1024-dim vector
    - run_enhanced_agent: returns a fixed answer dict

    This means /query, /ingest, and /health all work without
    real Pinecone, OpenAI, or sentence-transformers loaded.
    """
    mock_agent_result = {
        "answer": "Total revenue for FY2024 was ₹42 crore, up 18% YoY.",
        "sources": ["annual_report_2024.pdf"],
        "iterations": 2,
        "error": "",
        "cache_hit": False,
        "warnings": [],
        "chunk_scores": [
            {"source_name": "annual_report_2024.pdf", "bi_score": 0.87,
             "cross_score": 0.91, "final_score": 0.897, "content_preview": "Total revenue..."},
        ],
        "faithfulness_score": 0.92,
        "cache_stats": {"total_entries": 0, "hit_rate": 0.0},
    }

    with (
        patch("src.api.main.run_enhanced_agent", return_value=mock_agent_result),
        patch("src.api.main.vector_store") as mock_vs,
        patch("src.api.main.pipeline") as mock_pipeline,
    ):
        mock_vs.get_stats.return_value = {
            "total_chunks": 87,
            "backend": "chroma",
            "sources": ["annual_report_2024.pdf"],
        }
        mock_vs.embedding_model.encode_single.return_value = [0.01] * 1024
        mock_vs.list_sources.return_value = ["annual_report_2024.pdf"]
        mock_vs._backend = MagicMock()

        mock_pipeline.ingest_file.return_value = MagicMock(
            success=True, file_name="test.pdf", chunks_stored=12, error=""
        )
        mock_pipeline.get_ingested_sources.return_value = ["annual_report_2024.pdf"]

        from src.api.main import app
        client = TestClient(app, raise_server_exceptions=False)
        yield client


@pytest.fixture
def api_client_with_key():
    """TestClient with API key auth enabled.

    Patches settings directly on the auth module (bypasses lru_cache)
    so verify_api_key sees api_key='test-secret-key-12345'.
    """
    TEST_KEY = "test-secret-key-12345"

    mock_agent_result = {
        "answer": "Revenue was ₹42 crore.",
        "sources": ["report.pdf"],
        "iterations": 1,
        "error": "",
        "cache_hit": False,
        "warnings": [],
        "chunk_scores": [],
        "faithfulness_score": 0.85,
        "cache_stats": {},
    }

    import src.api.auth as auth_module
    from unittest.mock import PropertyMock

    # Patch the settings object in auth so api_key is the test key
    mock_auth_settings = MagicMock()
    mock_auth_settings.api_key = TEST_KEY

    with (
        patch("src.api.main.run_enhanced_agent", return_value=mock_agent_result),
        patch("src.api.main.vector_store") as mock_vs,
        patch("src.api.main.pipeline"),
        patch.object(auth_module, "settings", mock_auth_settings),
    ):
        mock_vs.get_stats.return_value = {"total_chunks": 10, "backend": "chroma"}
        mock_vs.embedding_model.encode_single.return_value = [0.01] * 1024

        from src.api.main import app
        client = TestClient(app, raise_server_exceptions=False)
        yield client
