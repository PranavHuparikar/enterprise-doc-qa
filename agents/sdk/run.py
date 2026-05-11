"""
run.py — Entry point for the multi-agent orchestration system.

Usage:
    # Full run (eval → diagnose → fix → verify → RAGAS)
    python -m agents.sdk.run

    # Fast run (no RAGAS — quicker, fewer API calls)
    python -m agents.sdk.run --skip-ragas

    # Show all sub-agent tool calls (very verbose)
    python -m agents.sdk.run --sub-verbose

    # Custom goal
    python -m agents.sdk.run --goal "Check why factual questions fail"

Prerequisites:
    1. API server running:   uvicorn src.api.main:app --host 0.0.0.0 --port 8000
    2. Documents ingested:   at least one PDF uploaded via the Streamlit UI
    3. ANTHROPIC_API_KEY set in environment:
         Windows: $env:ANTHROPIC_API_KEY = "sk-ant-..."
         Linux:   export ANTHROPIC_API_KEY="sk-ant-..."
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Auto-load .env so ANTHROPIC_API_KEY (and others) don't need to be
# set manually in the shell — just put them in .env once.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)  # override=False: shell vars win
except ImportError:
    pass


def main():
    parser = argparse.ArgumentParser(
        description="Multi-agent RAG evaluation and improvement system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--goal",
        default="Evaluate and improve RAG system performance autonomously",
        help="High-level goal for the orchestrator",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Skip RAGAS evaluation (faster — no 5-10 min wait)",
    )
    parser.add_argument(
        "--sub-verbose",
        action="store_true",
        help="Show sub-agent tool calls in detail",
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="API server URL",
    )
    parser.add_argument(
        "--eval-config",
        default=None,
        help="Path to eval_config.json for a different RAG project (default: auto-detect)",
    )
    parser.add_argument(
        "--eval-strategy",
        choices=["keyword", "semantic", "llm_judge", "hybrid"],
        default=None,
        help="Override eval strategy from config (keyword/semantic/llm_judge/hybrid)",
    )
    args = parser.parse_args()

    # Check prerequisites
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set.")
        print("Get a key at https://console.anthropic.com")
        print("Then run:")
        print("  Windows: $env:ANTHROPIC_API_KEY = 'sk-ant-...'")
        print("  Linux:   export ANTHROPIC_API_KEY='sk-ant-...'")
        sys.exit(1)

    # Load and configure eval config
    from agents.sdk.eval_config import ProjectEvalConfig, set_eval_config
    cfg = ProjectEvalConfig.load(args.eval_config)
    if args.api_url != "http://localhost:8000":
        cfg.api.base_url = args.api_url
        os.environ["API_URL"] = args.api_url
    if args.eval_strategy:
        cfg.eval.strategy = args.eval_strategy
    set_eval_config(cfg)

    # Quick health check before starting
    try:
        import requests
        r = requests.get(f"{args.api_url}/health", timeout=5)
        health = r.json()
        print(f"API health: {health.get('status', 'unknown')} @ {args.api_url}")
    except Exception as e:
        print(f"WARNING: API health check failed: {e}")
        print("The orchestrator will still run but may encounter errors.")
        print("Make sure the API server is running: uvicorn src.api.main:app --reload")

    from agents.sdk.orchestrator import run
    run(
        goal=args.goal,
        skip_ragas=args.skip_ragas,
        verbose=True,
        sub_verbose=args.sub_verbose,
    )


if __name__ == "__main__":
    main()
