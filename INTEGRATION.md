# Integration & Deployment Guide
## Enterprise Document Q&A Agent

This guide covers everything from running locally to deploying on AWS.
Each section builds on the previous one — read in order the first time.

---

## Table of Contents

1. [What This System Is](#1-what-this-system-is)
2. [Prerequisites](#2-prerequisites)
3. [Quick Start — Local (5 minutes)](#3-quick-start--local-5-minutes)
4. [Configuration Reference](#4-configuration-reference)
5. [Running All Services Locally](#5-running-all-services-locally)
6. [Testing](#6-testing)
7. [Docker Setup](#7-docker-setup)
8. [AWS Deployment](#8-aws-deployment)
9. [Monitoring Setup](#9-monitoring-setup)
10. [CI/CD Pipeline](#10-cicd-pipeline)
11. [API Reference](#11-api-reference)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. What This System Is

A document question-answering system. You upload PDFs/DOCX/TXT files, then ask questions in plain English and get cited answers.

```
User uploads PDF → System chunks + embeds it → User asks question
→ System retrieves relevant chunks → LLM generates cited answer
```

**Three main pieces:**
- **API** (`src/api/main.py`) — FastAPI backend on port 8000
- **UI** (`src/ui/app.py`) — Streamlit frontend on port 8501
- **Vector store** — Pinecone (cloud) or ChromaDB (local)

---

## 2. Prerequisites

### Required accounts (free tiers are enough)

| Service | What for | Sign up |
|---------|----------|---------|
| OpenAI | LLM (GPT-4o-mini) + Vision OCR | platform.openai.com |
| Pinecone | Vector database | app.pinecone.io |
| Anthropic | Multi-agent tuner | console.anthropic.com |

### Required software

| Software | Version | Check |
|----------|---------|-------|
| Python | 3.11 | `python --version` |
| Git | any | `git --version` |
| Docker Desktop | any | `docker --version` |

### Optional (for full features)

| Software | What for |
|----------|----------|
| Redis | Persistent cache + conversation memory |
| Tesseract OCR | Scanned PDF support |
| AWS CLI | AWS deployment |
| kubectl | Kubernetes management |
| helm | K8s package manager |

---

## 3. Quick Start — Local (5 minutes)

This runs the API with ChromaDB (no Pinecone account needed) and Ollama (no OpenAI needed).

### Step 1 — Clone and install

```powershell
git clone https://github.com/PranavHuparikar/enterprise-doc-qa.git
cd enterprise-doc-qa-agent

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

### Step 2 — Configure

```powershell
copy .env.example .env
```

Open `.env` and set the minimum required values:

```env
# Option A: Use OpenAI (recommended — best quality)
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-proj-your-key-here
VECTOR_STORE_TYPE=pinecone
PINECONE_API_KEY=pcsk_your-key-here
PINECONE_INDEX_NAME=enterprise-rag

# Option B: Use Ollama (free, local, no API keys)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
VECTOR_STORE_TYPE=chroma    # no account needed
```

### Step 3 — Create Pinecone index (if using Pinecone)

Log in at app.pinecone.io → Create Index:
- **Name:** `enterprise-rag`
- **Dimensions:** `1024`
- **Metric:** `cosine`
- **Cloud:** AWS, Region: us-east-1

### Step 4 — Start the API

```powershell
$env:LLM_PROVIDER = "openai"   # or "ollama"
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Wait for: `Application startup complete.`
BGE-M3 model loads on first start — takes 15–30 seconds.

### Step 5 — Open the UI (separate terminal)

```powershell
venv\Scripts\activate
streamlit run src/ui/app.py
```

Open `http://localhost:8501` in your browser.

### Step 6 — Upload a document and ask a question

1. Click **Upload Document** in the sidebar
2. Upload any PDF/DOCX/TXT
3. Wait for "Ingestion complete"
4. Type a question in the chat box
5. Get a cited answer

---

## 4. Configuration Reference

All settings live in `.env`. The system has sensible defaults — only the keys below are required.

### Required keys

```env
# Which LLM to use
LLM_PROVIDER=openai              # "openai" or "ollama"
OPENAI_API_KEY=sk-proj-...       # required if LLM_PROVIDER=openai

# Which vector store to use
VECTOR_STORE_TYPE=pinecone       # "pinecone" or "chroma"
PINECONE_API_KEY=pcsk_...        # required if VECTOR_STORE_TYPE=pinecone
PINECONE_INDEX_NAME=enterprise-rag

# Multi-agent tuner
ANTHROPIC_API_KEY=sk-ant-...     # required only for agents/tuner.py
```

### Important optional keys

```env
# Embedding model (default: BGE-M3, 1024 dims, multilingual)
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DEVICE=cpu             # "cpu", "cuda", or "auto"

# Retrieval tuning (also tunable at runtime via PATCH /tuner/params)
RETRIEVAL_TOP_K=5                # chunks returned to LLM
RETRIEVAL_SCORE_THRESHOLD=0.15   # min similarity score to include a chunk
HYBRID_ALPHA=0.5                 # 0=pure BM25, 1=pure dense

# Phase E features (off by default — add latency)
ENABLE_CRAG=false
ENABLE_CONTEXTUAL_COMPRESSION=false

# Redis (optional — enables persistent cache + shared session memory)
REDIS_URL=redis://localhost:6379/0
USE_REDIS_CACHE=false
USE_REDIS_MEMORY=false

# Observability (optional)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_...
```

### Switching between dev and production

You don't change code — you change `.env`:

| Setting | Development | Production |
|---------|------------|-----------|
| `VECTOR_STORE_TYPE` | `chroma` | `pinecone` |
| `LLM_PROVIDER` | `ollama` | `openai` |
| `EMBEDDING_DEVICE` | `cpu` | `cuda` |
| `USE_REDIS_CACHE` | `false` | `true` |
| `LANGCHAIN_TRACING_V2` | `false` | `true` |

---

## 5. Running All Services Locally

For the full feature set (Redis cache, Celery workers, monitoring):

### Terminal 1 — Redis

```powershell
# Option A: Docker (recommended)
docker run -d -p 6379:6379 redis:7-alpine

# Option B: WSL
redis-server --daemonize yes --port 6379

# Verify
redis-cli ping    # → PONG
```

### Terminal 2 — API server

```powershell
$env:LLM_PROVIDER = "openai"
$env:USE_REDIS_CACHE = "true"
$env:USE_REDIS_MEMORY = "true"
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### Terminal 3 — Celery worker (for background ingestion)

```powershell
$env:CELERY_BROKER_URL = "redis://localhost:6379/0"
celery -A src.workers.celery_app worker --loglevel=info --concurrency=2
```

### Terminal 4 — Streamlit UI

```powershell
streamlit run src/ui/app.py
```

### Terminal 5 — LangSmith tracing (optional)

No terminal needed — just set in `.env`:
```env
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_your-key
```
Traces appear at smith.langchain.com automatically.

---

## 6. Testing

### Unit + integration tests (no live services needed, ~58 seconds)

```powershell
python -m pytest tests/ --ignore=tests/test_golden_regression.py -v
# Expected: 358 passed, 0 failed
```

### Golden regression tests (requires API server running, ~5 minutes)

```powershell
# Terminal 1: API must be running
uvicorn src.api.main:app --port 8000

# Terminal 2:
$env:API_URL = "http://localhost:8000"
python -m pytest tests/test_golden_regression.py -v
# Expected: 50 passed, 0 failed
```

### Run only the fast keyword check (16 tests, ~40 seconds)

```powershell
python -m pytest tests/test_golden_regression.py::test_golden_answer_contains_keywords -v
```

### Autonomous parameter tuner (requires API running, ~25 minutes for 5 iterations)

```powershell
python -m agents.tuner --iterations 5 --api http://localhost:8000
# Each iteration: unit tests (58s) + faithfulness eval (4 min)
# Report written to monitoring/reports/tuner_YYYYMMDD_HHMMSS.md
```

---

## 7. Docker Setup

Docker runs everything in containers — no Python install needed on the host.

### Step 1 — Build and start

```powershell
# Copy and fill in .env first (Step 2 from Quick Start)
docker compose up --build

# First run downloads BGE-M3 (~570MB) — takes 3-5 minutes
# Subsequent starts: ~30 seconds
```

This starts: **API** (port 8000) + **UI** (port 8501) + **Prometheus** (port 9090) + **Grafana** (port 3000)

### Step 2 — Verify

```powershell
# API health
curl http://localhost:8000/health

# UI
# Open http://localhost:8501 in browser

# Grafana dashboard
# Open http://localhost:3000 (admin / admin)
```

### Step 3 — Common Docker commands

```powershell
# Start in background
docker compose up -d

# Stop (keeps data)
docker compose down

# Stop and delete all data (uploads + ChromaDB)
docker compose down -v

# View API logs
docker compose logs api -f

# Rebuild one service only
docker compose up --build api
```

### What persists between restarts

Docker named volumes keep your data safe across `docker compose down` / `up`:
- `uploads_data` — uploaded PDF files
- `chroma_data` — ChromaDB vector store (if using chroma)
- `prometheus_data` — Prometheus metrics history
- `grafana_data` — Grafana dashboard configs

---

## 8. AWS Deployment

Full production deployment: EKS (Kubernetes) + ECR (container registry) + Secrets Manager.

### Prerequisites

```powershell
# Install AWS CLI
winget install -e --id Amazon.AWSCLI

# Install kubectl
winget install -e --id Kubernetes.kubectl

# Install eksctl
winget install -e --id eksctl.eksctl

# Configure AWS credentials
aws configure
# Enter: Access Key ID, Secret Access Key, Region (us-east-1), Output (json)
```

---

### Step 1 — Create ECR repositories

ECR is AWS's container registry (like Docker Hub but private).

```bash
# Create repository for API image
aws ecr create-repository \
  --repository-name enterprise-doc-qa-api \
  --region us-east-1

# Create repository for UI image
aws ecr create-repository \
  --repository-name enterprise-doc-qa-ui \
  --region us-east-1

# Note the repositoryUri from the output:
# 123456789.dkr.ecr.us-east-1.amazonaws.com/enterprise-doc-qa-api
```

---

### Step 2 — Build and push images to ECR

```bash
# Get your AWS account ID
AWS_ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
ECR_REGISTRY="$AWS_ACCOUNT.dkr.ecr.us-east-1.amazonaws.com"

# Login to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin $ECR_REGISTRY

# Build and push API image
docker build -t $ECR_REGISTRY/enterprise-doc-qa-api:latest .
docker push $ECR_REGISTRY/enterprise-doc-qa-api:latest

# Build and push UI image
docker build -f Dockerfile.ui -t $ECR_REGISTRY/enterprise-doc-qa-ui:latest .
docker push $ECR_REGISTRY/enterprise-doc-qa-ui:latest
```

---

### Step 3 — Store secrets in AWS Secrets Manager

Never put API keys in Kubernetes YAML files. Store them in Secrets Manager instead.

```bash
# Store all secrets as one JSON object
aws secretsmanager create-secret \
  --name enterprise-doc-qa/prod \
  --secret-string '{
    "OPENAI_API_KEY": "sk-proj-your-key",
    "PINECONE_API_KEY": "pcsk_your-key",
    "ANTHROPIC_API_KEY": "sk-ant-your-key",
    "API_KEY": "your-api-auth-key"
  }'
```

---

### Step 4 — Create EKS cluster

EKS is AWS's managed Kubernetes service.

```bash
# Create cluster (takes ~15 minutes)
eksctl create cluster \
  --name enterprise-doc-qa \
  --region us-east-1 \
  --nodegroup-name workers \
  --node-type t3.xlarge \
  --nodes 2 \
  --nodes-min 2 \
  --nodes-max 5 \
  --managed

# Verify cluster is running
kubectl get nodes
# Should show 2 nodes in Ready state
```

---

### Step 5 — Install External Secrets Operator

ESO syncs AWS Secrets Manager values into Kubernetes Secrets automatically.

```bash
helm repo add external-secrets https://charts.external-secrets.io
helm install external-secrets \
  external-secrets/external-secrets \
  -n external-secrets \
  --create-namespace
```

---

### Step 6 — Set up IAM permissions for ESO

ESO needs permission to read from Secrets Manager. We use IRSA (no static credentials).

```bash
# Enable OIDC for the cluster
eksctl utils associate-iam-oidc-provider \
  --cluster enterprise-doc-qa \
  --approve

# Create IAM role that ESO can assume
eksctl create iamserviceaccount \
  --name external-secrets-sa \
  --namespace external-secrets \
  --cluster enterprise-doc-qa \
  --attach-policy-arn arn:aws:iam::aws:policy/SecretsManagerReadWrite \
  --approve
```

---

### Step 7 — Apply Kubernetes manifests

```bash
# Update image URIs in deployment.yaml first:
# Replace "enterprise-doc-qa-api:latest" with your ECR URI
$ECR_URI = "$AWS_ACCOUNT.dkr.ecr.us-east-1.amazonaws.com"

# Apply in order (config/secrets before deployment)
kubectl apply -f k8s/storageclass-gp3.yaml
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/external-secret.yaml   # creates K8s secret from AWS Secrets Manager
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/deployment.yaml        # starts API + UI pods
kubectl apply -f k8s/hpa.yaml              # auto-scaling 2-10 replicas
kubectl apply -f k8s/ingress.yaml          # public URL

# Watch pods start up
kubectl get pods -w
# Wait for: enterprise-doc-qa-api-xxx   1/1   Running
```

---

### Step 8 — Verify deployment

```bash
# Check all pods are running
kubectl get pods
# NAME                                    READY   STATUS    RESTARTS
# enterprise-doc-qa-api-xxx-yyy           1/1     Running   0
# enterprise-doc-qa-ui-xxx-yyy            1/1     Running   0

# Check API health
kubectl exec -it deployment/enterprise-doc-qa-api -- \
  curl http://localhost:8000/health

# Get the public URL (from Ingress)
kubectl get ingress
# Shows: HOSTS = your-domain.com, ADDRESS = xxx.elb.amazonaws.com
```

---

### Step 9 — Set up GitHub Actions CI/CD

The CD pipeline builds images and deploys to EKS automatically on every push to main.

**Add these GitHub repository secrets** (Settings → Secrets → Actions):

| Secret | Value |
|--------|-------|
| `AWS_ROLE_ARN` | ARN of the deploy IAM role (see cd.yml) |
| `AWS_REGION` | `us-east-1` |
| `ECR_REGISTRY` | `123456789.dkr.ecr.us-east-1.amazonaws.com` |
| `EKS_CLUSTER_NAME` | `enterprise-doc-qa` |

After this, every `git push origin main` automatically:
1. Runs linting + tests (CI)
2. Builds new Docker images
3. Pushes to ECR
4. Deploys to EKS with zero downtime rolling update
5. Runs a smoke test (`/health` check)

---

### AWS cost estimate

| Service | Spec | Monthly cost |
|---------|------|-------------|
| EKS cluster | 2× t3.xlarge nodes | ~$140 |
| ECR | Image storage | ~$1 |
| Secrets Manager | 4 secrets | ~$0.20 |
| EBS volumes | 25Gi gp3 | ~$2 |
| Load Balancer | ALB | ~$18 |
| **Total** | | **~$161/month** |

To reduce cost during development: scale down to 1 node, use t3.medium.

---

## 9. Monitoring Setup

Monitoring runs locally via Docker Compose (already included).

### Access dashboards

```powershell
docker compose up -d    # starts Prometheus + Grafana automatically
```

| Dashboard | URL | Login |
|-----------|-----|-------|
| Grafana | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 | none |
| API metrics | http://localhost:8000/metrics | none |

### What the Grafana dashboard shows

- **Query latency** — p50/p95/p99 response times
- **Faithfulness score** — rolling average (alerts if drops below 0.5)
- **Cache hit rate** — % of queries answered from cache (no LLM cost)
- **CRAG filter rate** — % of chunks dropped as irrelevant
- **Ingestion throughput** — documents/chunks ingested per minute
- **Error rate** — 5xx errors per minute

### Key alerts (already configured in `monitoring/prometheus/alerts.yml`)

| Alert | Condition | Severity |
|-------|-----------|---------|
| HighLatency | p95 > 30s | Critical |
| HighErrorRate | 5xx > 20% | Critical |
| LowFaithfulness | avg < 0.3 | Critical |
| CacheHitRateLow | hit rate < 15% | Info |

---

## 10. CI/CD Pipeline

### What runs automatically

**On every push / pull request:**
- `ci.yml` runs 4 jobs in parallel:
  1. **Lint** — ruff checks code style
  2. **Test** — 358 unit tests with mocked dependencies (~60s)
  3. **Docker build** — validates Dockerfile builds (on push to main only)
  4. **Security scan** — bandit checks for common vulnerabilities

**On push to main (after CI passes):**
- `cd.yml` runs the deployment pipeline:
  1. Build API + UI Docker images
  2. Push to ECR with SHA tag (pinned) + latest tag
  3. Human approval gate (GitHub Environments)
  4. Patch image SHA into `k8s/deployment.yaml`
  5. `kubectl apply` — rolling update, zero downtime
  6. Smoke test: `GET /health` must return `status: healthy`

### Running CI locally before pushing

```powershell
# Same commands CI runs
ruff check src/ tests/ --select E,W,F --ignore E501
ruff format --check src/ tests/

python -m pytest tests/ --ignore=tests/test_golden_regression.py -q

# Docker build check
docker build -t enterprise-doc-qa-api:test .
```

---

## 11. API Reference

Base URL: `http://localhost:8000` (local) or your ingress hostname (production)

### Core endpoints

```
POST   /query              Ask a question, get a cited answer
POST   /query/stream       Same, but tokens stream word-by-word (SSE)
POST   /ingest             Upload and ingest a document (synchronous)
POST   /ingest/url         Ingest a web page by URL
POST   /ingest/async       Upload + ingest in background, returns job_id
GET    /ingest/status/{id} Check background ingestion job status
GET    /sources            List all ingested documents
DELETE /sources/{name}     Remove a document
GET    /health             System health check
GET    /stats              Vector store statistics
```

### Tuner endpoints (new)

```
GET    /tuner/params        Read current values of 5 tunable parameters
PATCH  /tuner/params        Change a parameter at runtime (no restart needed)
```

Example — change hybrid search balance:
```powershell
curl -X PATCH http://localhost:8000/tuner/params `
  -H "Content-Type: application/json" `
  -d '{"params": {"hybrid_alpha": 0.7}}'
```

### Monitoring endpoints

```
GET    /metrics            Prometheus metrics (scraped every 15s by Prometheus)
GET    /cache/stats        Semantic cache statistics
POST   /cache/clear        Clear the semantic cache
GET    /debug/search       Raw retrieval scores (bypasses threshold)
```

### Authentication

Add `X-API-Key` header when `API_KEY` is set in `.env`:
```powershell
curl http://localhost:8000/query `
  -H "X-API-Key: your-api-key" `
  -H "Content-Type: application/json" `
  -d '{"query": "What is the total revenue?"}'
```

---

## 12. Troubleshooting

### "API not starting / BGE-M3 taking too long"

BGE-M3 downloads ~570MB on first run. Subsequent starts use the local cache.

```powershell
# Check if it's still loading
curl http://localhost:8000/health
# "status": "degraded" means still loading — wait 30 more seconds
# "status": "healthy" means ready
```

### "No results returned for a question"

The score threshold may be filtering out relevant chunks.

```powershell
# See raw scores bypassing threshold
curl "http://localhost:8000/debug/search?q=your+question&top_k=10"
# If chunks score 0.10-0.20, lower RETRIEVAL_SCORE_THRESHOLD=0.10 in .env
```

### "Pinecone index not found"

```powershell
# Verify index exists and has correct dimensions
python -c "
import pinecone
pc = pinecone.Pinecone(api_key='your-key')
print(pc.list_indexes())
"
# Index must be: dimension=1024, metric=cosine
```

### "pytest failing with ImportError"

New dependencies may not be installed:

```powershell
pip install -r requirements.txt --upgrade
```

### "Golden tests all skipping"

The API server must be running before golden tests start:

```powershell
# Terminal 1
uvicorn src.api.main:app --port 8000

# Terminal 2
$env:API_URL = "http://localhost:8000"
python -m pytest tests/test_golden_regression.py -v
```

### "Docker container keeps restarting"

BGE-M3 needs 2GB RAM minimum. Check Docker Desktop → Settings → Resources → Memory is set to at least 4GB.

### "CI pipeline failing"

Check which job failed:
```powershell
gh run list --limit 5
gh run view <run-id> --log-failed
```

Most common CI failures:
- **Lint failure** — run `ruff format src/ tests/` locally then push
- **Test failure** — run `pytest tests/ --ignore=tests/test_golden_regression.py` locally
- **Coverage below threshold** — see `--cov-fail-under` in `.github/workflows/ci.yml`

---

## Quick Reference Card

```powershell
# Local dev (minimum)
uvicorn src.api.main:app --port 8000    # Terminal 1
streamlit run src/ui/app.py              # Terminal 2

# Docker (everything)
docker compose up --build

# Tests
pytest tests/ --ignore=tests/test_golden_regression.py   # fast, no live services
pytest tests/test_golden_regression.py -v                 # slow, needs API running

# Tuner (self-improving)
python -m agents.tuner --iterations 5

# AWS deploy
kubectl apply -f k8s/
kubectl rollout status deployment/enterprise-doc-qa-api

# Check health
curl http://localhost:8000/health
```
