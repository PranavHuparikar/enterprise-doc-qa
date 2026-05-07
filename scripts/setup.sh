#!/bin/bash
# setup.sh — One-command project setup
# Usage: bash scripts/setup.sh

set -e  # Exit on any error

echo "=========================================="
echo "  Enterprise Doc Q&A Agent - Setup"
echo "=========================================="

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment
echo ""
echo "[1/5] Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install dependencies
echo ""
echo "[2/5] Installing dependencies..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "Dependencies installed."

# Copy .env if not exists
echo ""
echo "[3/5] Setting up environment config..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo ".env created from .env.example"
    echo "Review .env and update settings if needed."
else
    echo ".env already exists — skipping."
fi

# Check Ollama
echo ""
echo "[4/5] Checking Ollama..."
if command -v ollama &> /dev/null; then
    echo "Ollama found. Pulling llama3.1:8b model..."
    ollama pull llama3.1:8b
    echo "Model ready."
else
    echo "Ollama not found."
    echo "Install from: https://ollama.ai"
    echo "Then run: ollama pull llama3.1:8b"
fi

# Run tests
echo ""
echo "[5/5] Running tests..."
python -m pytest tests/ -v --tb=short --no-header 2>&1 | head -50 || true

echo ""
echo "=========================================="
echo "  Setup complete!"
echo ""
echo "  To start:"
echo "  1. source venv/bin/activate"
echo "  2. uvicorn src.api.main:app --reload --port 8000"
echo "  3. streamlit run src/ui/app.py  (new terminal)"
echo "  4. Open http://localhost:8501"
echo "=========================================="
