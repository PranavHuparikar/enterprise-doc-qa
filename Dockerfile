# ============================================================
# Enterprise Document Q&A Agent — Dockerfile
# Base: python:3.11-slim (Debian Bookworm, minimal footprint)
# ============================================================
#
# Layer order is intentional for cache efficiency:
#   1. System packages  — changes rarely  → cached almost always
#   2. pip install      — changes on dep updates → cached between code changes
#   3. Source code      — changes most often → only this layer rebuilds on code edits
#
# Build:   docker build -t enterprise-doc-qa .
# Run:     docker run --env-file .env -p 8000:8000 enterprise-doc-qa
# Compose: docker compose up
# ============================================================

FROM python:3.11-slim

# ── System dependencies ───────────────────────────────────────────────────────
# poppler-utils   : required by pdf2image to render PDF pages as images (Tier 3 OCR)
# tesseract-ocr   : OCR engine base
# tesseract-ocr-* : language packs for Indian scripts
#   eng = English (base, always needed)
#   hin = Hindi (Devanagari) — also covers Marathi script
#   tam = Tamil
#   tel = Telugu
#   mal = Malayalam
#   kan = Kannada
#   ben = Bengali
#   mar = Marathi (separate model from hin for better accuracy)
#   guj = Gujarati
#   pan = Punjabi (Gurmukhi script)
#   ori = Odia
# libgomp1        : OpenMP runtime needed by some PyTorch ops on CPU
# libglib2.0-0    : required by PyMuPDF (fitz) for font rendering
#
# We use --no-install-recommends to keep the image lean.
# apt-get clean + rm -rf /var/lib/apt/lists/* removes the package index
# cache, saving ~50MB from the final image layer.

RUN apt-get update && apt-get install -y --no-install-recommends \
        poppler-utils \
        tesseract-ocr \
        tesseract-ocr-eng \
        tesseract-ocr-hin \
        tesseract-ocr-tam \
        tesseract-ocr-tel \
        tesseract-ocr-mal \
        tesseract-ocr-kan \
        tesseract-ocr-ben \
        tesseract-ocr-mar \
        tesseract-ocr-guj \
        tesseract-ocr-pan \
        tesseract-ocr-ori \
        libgomp1 \
        libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
# Copy requirements first so this layer is cached separately from source code.
# pip install only re-runs when requirements.txt changes, not on every code edit.
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        torch==2.5.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# ── Application source ────────────────────────────────────────────────────────
# Copy everything except files listed in .dockerignore.
# venv/, .env, chroma_db/, uploads/ are excluded there.
COPY . .

# ── Runtime directories ───────────────────────────────────────────────────────
# Create directories the app expects. These are empty at build time;
# actual data arrives via volume mounts or uploads at runtime.
RUN mkdir -p /app/uploads /app/chroma_db /app/data

# ── Non-root user ─────────────────────────────────────────────────────────────
# Running as root inside a container is a security risk — if the process is
# compromised, the attacker has root inside the container and can more easily
# escape to the host. A dedicated user limits the blast radius.
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

# ── Port ──────────────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Health check ──────────────────────────────────────────────────────────────
# Docker (and k8s) use this to determine container readiness.
# --interval: check every 30s
# --timeout:  fail if no response in 10s
# --retries:  mark unhealthy after 3 consecutive failures
# --start-period: give the app 60s to start before checks begin
#   (BGE-M3 model download takes time on first cold start)
HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" \
    || exit 1

# ── Entrypoint ────────────────────────────────────────────────────────────────
# --host 0.0.0.0    : bind to all interfaces (required inside a container —
#                     127.0.0.1 is only reachable from inside the container)
# --workers 1       : single worker for a stateful app with module-level
#                     singletons (embedding model, vector store connection).
#                     For stateless horizontal scaling, use multiple workers
#                     behind a load balancer, but ensure the vector store
#                     (Pinecone) handles concurrent connections correctly.
# --timeout-keep-alive 65 : keep SSE streaming connections alive longer than
#                     the default 5s — needed for /query/stream responses
#                     that can take 30-60s on large documents.
CMD ["uvicorn", "src.api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--timeout-keep-alive", "65"]
