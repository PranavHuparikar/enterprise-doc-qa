"""
config.py — Shared configuration for all evaluation/monitoring agents.
"""

import os
from pathlib import Path

# ── Endpoints ─────────────────────────────────────────────────────────────────
API_URL = os.environ.get("API_URL", "http://localhost:8000")
STREAMLIT_URL = os.environ.get("STREAMLIT_URL", "http://localhost:8501")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
GOLDEN_DATASET = ROOT / "tests" / "golden_dataset.json"
REPORT_DIR = ROOT / "monitoring" / "reports"
EVAL_HISTORY = ROOT / "monitoring" / "eval_history.json"
LOG_FILE = ROOT / "logs" / "app.log"        # set LOG_FILE env var to override
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ── Claude model for analysis ─────────────────────────────────────────────────
ANTHROPIC_MODEL = os.environ.get("EVAL_CLAUDE_MODEL", "claude-haiku-4-5-20251001")

# ── Thresholds ────────────────────────────────────────────────────────────────
MIN_KEYWORD_PASS_RATE = 0.5       # fraction of keywords that must appear
FAITHFULNESS_ALERT_THRESHOLD = 0.6
RAGAS_DROP_ALERT = 0.05           # alert if any RAGAS metric drops by this much
HTTP_TIMEOUT = 60                 # seconds per API call in tests
