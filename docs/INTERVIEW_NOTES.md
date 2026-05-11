# Interview Notes — Enterprise Document Q&A Agent
## Everything you need to explain this project in an interview

---

## 30-Second Elevator Pitch

"I built a production-grade document Q&A system using RAG and Agentic AI.
You upload PDFs, DOCX, or text files — including scanned, handwritten, and
multilingual Indian-language documents — and an AI agent answers questions
about them with cited sources. The extraction pipeline has 5 tiers including
Docling, Surya OCR, and GPT-4o Vision with handwriting routing. Translation
uses IndicTrans2 for Indian languages. The agent uses LangGraph, the vector
store is Pinecone or ChromaDB, and the full stack deploys on Kubernetes/EKS."

---

## Architecture Q&A

### Q: Walk me through the system architecture end to end.

**Answer:**
```
User uploads PDF → FastAPI receives it → IngestionPipeline runs:
  1. DocumentLoader: 5-tier parallel extraction
       Tier 0 — Docling (Tesseract backend, 11 Indian language packs)
       Tier 1 — pypdf digital text
       Tier 2 — pdfplumber tables (Markdown output)
       Tier 3 — Surya OCR primary / Tesseract fallback (scanned pages)
       Tier 4 — GPT-4o Vision: standard OR handwriting prompt
     Pages extracted in parallel (ThreadPoolExecutor, max 4 workers)
     _stitch_tables() merges cross-page table fragments
     Language detection: Unicode script ranges → langdetect fallback
     Translation: IndicTrans2 primary → deep-translator (Google) fallback

  2. DocumentChunker: atomic-block protection → split → restore
       Protected blocks: Markdown tables, [Vision Extract …], [Handwriting Extract …]
       Separators: ["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""]
       512-token chunks, 128-token overlap
       Chunks <50 chars filtered as noise

  3. EmbeddingModel: encodes chunks — GPU auto-detect (CUDA → MPS → CPU)
       Embedding cache check first: SHA-256(text) → SQLite → skip model if hit
       Cache miss: BAAI/bge-m3 (1024-dim, multilingual, 100+ languages)
       Batch auto-tune: 64 chunks/batch on GPU, 16 on CPU
       Optional fp16 quantization after encode (halves storage, <1% cosine loss)
  4. VectorStore: Pinecone (cloud) or ChromaDB (local); SHA-256 content hash for dedup
       Parent-child mode: 128-token child chunks stored; parent text (512 tokens)
       in metadata["parent_content"]; section + page metadata also stored

User asks a question → FastAPI receives it → run_agent() called:
  1. Input guardrails: 11 injection patterns → 400 if triggered
  2. Semantic cache: exact hash OR cosine similarity ≥0.92 → return cached
  3. LangGraph AgentState initialised with query
  4. node_call_model: LLM decides tool to call
  5. ToolNode: retrieve_from_documents (RAG) or search_web (DuckDuckGo)
     RAG: embed query → hybrid retrieval (BM25 + dense, alpha=0.5, normalised blend)
          → 20 candidates → cross-encoder rerank → top 5
          Optional: metadata_filter dict scopes search before vector similarity
          Parent-child mode: returns parent text (512 tokens) to LLM, not child
  6. node_generate_answer: synthesise answer from chunks, cite sources
  7. Faithfulness check (LLM-as-judge, 0.0–1.0)
  8. Output guardrails: PII redaction (email, phone, Aadhaar, PAN)
  9. FastAPI returns: answer, sources, faithfulness score, cache_hit, timing
```

---

## Design Decision Q&A

### Q: Why LangGraph instead of LangChain AgentExecutor?

LangGraph models the agent as an explicit state machine. Every node,
every edge, every routing decision is visible and testable. AgentExecutor
is a black box — you call it and it loops internally with no control.

LangGraph gives you:
- **Debuggability**: inspect state at any node using `.stream()`
- **Human-in-the-loop**: `interrupt_before=["node_name"]` pauses for approval
- **Custom routing**: conditional edges based on any state field
- **Persistence**: save/restore state mid-execution (for long tasks)
- **Parallelism**: run multiple nodes concurrently with Send API

### Q: Why ChromaDB over Pinecone or Qdrant?

For this project: ChromaDB requires zero infrastructure, runs in-process,
persists to disk, and is free. No Docker, no cloud account needed.

The VectorStore class is an abstraction layer — swapping ChromaDB to Qdrant
requires changing only `vector_store.py`. The rest of the codebase never
touches ChromaDB directly.

In production I would choose:
- **Qdrant** (self-hosted): best performance/cost, rich filtering, HNSW index
- **Pinecone** (managed): easiest to operate, serverless, auto-scaling
- **pgvector** (if already on Postgres): no new infra, good for smaller scale

### Q: Why 512 chunk size and 128 overlap?

Chunk size = 512 tokens (~350-400 words):
- Large enough for meaningful context per chunk
- Small enough that embeddings are specific (large chunks embed too broadly)
- Fits well within most LLM prompt budgets when retrieving top-5

Overlap = 128 tokens (~25% of chunk size):
- Prevents losing context at chunk boundaries
- Empirical sweet spot: lower overlap = retrieval misses boundary content,
  higher overlap = excessive redundancy in results
- 25% is the commonly recommended ratio in production RAG systems

### Q: Why BAAI/bge-m3 for embeddings?

- 1024-dimensional multilingual model supporting 100+ languages including all 11 Indian scripts — a single model handles Hindi, Tamil, Telugu, Malayalam, Kannada, Bengali, Marathi, Gujarati, Punjabi, Odia documents
- Apache 2.0 license — safe for commercial use
- Runs fully offline — important for enterprise document systems (data privacy; no query text leaves the network)
- Tradeoff vs. `all-MiniLM-L6-v2`: BGE-M3 is 570MB and takes 15–20s to cold-load; MiniLM is 80MB and loads in ~3s. BGE-M3 is used in CI testing with `all-MiniLM-L6-v2` as the lightweight substitute (configured via env var).

For production upgrade path:
- `text-embedding-3-small` (OpenAI): best raw quality, requires API key + $0.00013/query
- BGE-M3 on GPU: drops embedding from 500ms → ~20ms per batch

### Q: Why FastAPI over Flask?

| Feature | FastAPI | Flask |
|---------|---------|-------|
| Async support | Native (ASGI) | Add-on (not native) |
| Request validation | Pydantic built-in | Manual |
| API docs | Auto (Swagger/ReDoc) | Manual |
| Performance | Higher (async) | Lower (sync) |
| Type hints | First-class | Not enforced |

LLM calls are I/O-bound and take 5-30 seconds. FastAPI's async means
the server handles other requests while waiting for the LLM — Flask's
synchronous model blocks the thread.

### Q: Why DuckDuckGo for web search?

Free, no API key, no rate limit for reasonable usage, privacy-respecting.

For production: Tavily Search (purpose-built for AI agents, structured results),
Serper (Google results, paid), or Bing Search API (Microsoft, paid).

### Q: How does the agent avoid hallucination?

Four layers:
1. **Grounding**: System prompt instructs "answer ONLY from retrieved context"
2. **Fallback instruction**: "If answer not in context, say 'I don't know'"
3. **Score threshold**: Chunks below 0.3 cosine similarity filtered out
4. **Source citation**: Agent must cite which document it used — traceable

### Q: What is the score threshold for retrieval and why?

0.3 cosine similarity (configurable in `.env`).

Cosine similarity ranges from 0 (completely unrelated) to 1 (identical).
Below 0.3 means the retrieved chunk has very little semantic overlap
with the query. Returning these chunks to the LLM introduces noise
that can mislead the answer.

If ALL chunks are below threshold → return "no information found" →
agent uses web search as fallback instead of hallucinating.

---

## Code Architecture Q&A

### Q: Explain the layered architecture.

```
UI Layer        → src/ui/app.py         (Streamlit — display only)
API Layer       → src/api/main.py       (FastAPI — HTTP, validation)
Agent Layer     → src/agents/graph.py   (LangGraph — orchestration)
Tool Layer      → src/agents/tools.py   (RAG + web search)
Pipeline Layer  → src/ingestion/        (Load → Chunk → Embed → Store)
Retrieval Layer → src/retrieval/        (Embed query → Search ChromaDB)
Config Layer    → src/core/config.py    (All settings, one place)
```

Each layer only knows about the layer below it. UI calls API.
API calls Agent. Agent calls Tools. Tools call Retrieval. Never skips a layer.
This is the Dependency Inversion Principle — high-level modules don't
depend on low-level modules; both depend on abstractions.

### Q: How would you scale this to production?

**Ingestion at scale:**
- Async job queue: Celery + Redis for background processing
- Return job_id immediately (202 Accepted), poll for status
- Parallel embedding with ThreadPoolExecutor or Ray

**Query at scale:**
- Horizontal scaling: multiple FastAPI instances behind load balancer
- Semantic caching: GPTCache/Redis — same queries return cached answers
- Streaming responses: stream tokens as they generate for better UX

**Vector store at scale:**
- Qdrant with sharding for 10M+ chunks
- HNSW index with custom ef_search for latency/recall tradeoff
- Metadata filtering pre-reduces search space before vector search

**Monitoring:**
- LangSmith / Langfuse: trace every agent run, log latency + token usage
- Prometheus + Grafana: API metrics (p95 latency, error rate, throughput)
- Automated RAGAs eval: weekly regression on golden Q&A dataset

### Q: How do you test the agent?

Three levels:
1. **Unit tests** (test_agent.py): test routing logic and state management
   with mocked LLM responses. No real LLM needed. Fast (< 1 second).
2. **Integration tests** (test_retrieval.py): test components working together
   with mocked external dependencies (ChromaDB, embeddings).
3. **End-to-end tests**: real LLM, real ChromaDB, real documents.
   Run in CI with Ollama installed. Slow but comprehensive.

### Q: Explain LangGraph AgentState — what is Annotated[..., operator.add]?

```python
messages: Annotated[Sequence[BaseMessage], operator.add]
```

When LangGraph merges state updates from multiple nodes, it needs to know
HOW to merge each field. `operator.add` means APPEND new messages to the
existing list — not replace it. This gives us full conversation history.

Without this annotation, each node's output would overwrite messages,
losing conversation history. With it, messages accumulate across iterations.

---

## Persistent Systems-Specific Answers

### Q: How does this relate to enterprise GenAI applications?

This is exactly the pattern Persistent uses for their enterprise clients:
- RAG over proprietary documents (contracts, policies, manuals)
- Agentic workflows that can search multiple sources
- FastAPI backend deployable on Azure/AWS/GCP
- Modular design that works across domains (healthcare, finance, insurance)

### Q: How would you adapt this for a healthcare client?

1. Add HIPAA compliance: encrypt ChromaDB at rest, add auth (OAuth2/JWT)
2. Add PII detection in guardrails (names, SSNs, medical record numbers)
3. Add audit logging: every query logged with user, timestamp, retrieved docs
4. Fine-tune the prompt: domain-specific instructions for medical context
5. Add human-in-the-loop: flag low-confidence answers for doctor review

### Q: What's your biggest technical challenge building this?

Chunking strategy had the most impact on retrieval quality.
Early versions used fixed-size chunking which broke sentences mid-way.
Switching to RecursiveCharacterTextSplitter with semantic separators
improved retrieval by ~30% on my test queries.

Also: agent loop management — the first version had no max_iterations guard
and entered infinite loops when the LLM called the same tool repeatedly.
Adding the iteration counter and routing guard fixed this.

---

## Quick Reference: Key Numbers

| Parameter | Value | Why |
|-----------|-------|-----|
| Chunk size (parent) | 512 tokens | ~350 words, enough context returned to LLM |
| Child chunk size | 128 tokens (when parent-child enabled) | Small embeddings for precise retrieval |
| Chunk overlap | 128 tokens | 25% — prevents boundary loss |
| Top-k retrieval | 5 chunks | Balance context vs prompt size |
| Reranker candidate k | 20 | Bi-encoder retrieves 20; cross-encoder reranks to 5 |
| Score threshold | 0.15 | Lowered from 0.3 — Vision/OCR chunks score ~0.18–0.25 |
| Max iterations | 5 | Prevent infinite agent loops |
| Embedding dims | 1024 | BAAI/bge-m3 — multilingual, 100+ languages |
| Embedding retrieval | BM25 + dense | Hybrid: exact token matching + semantic similarity |
| Hybrid merge | RRF (k=60) | Reciprocal Rank Fusion — rank-based, immune to score scale |
| LLM temperature | 0.1 | Low = factual, deterministic |
| Max Vision pages | 20 | Cost cap per document |
| OCR chars threshold | 100 | Pages with fewer chars → Tier 3 OCR |
| Cache similarity | 0.92 | Cosine threshold for semantic cache hit |
| Conversation window | 5 turns | Rolling Q&A history injected into system prompt |
| CRAG threshold | 0.5 | Chunks below this relevance grade are dropped |
| Online eval sample | 5% | Fraction of live queries evaluated with RAGAS |

---

## Phase E: Query Pipeline Q&A

### Q: What is step-back prompting and why does it help?

Generate an abstract, higher-level version of the query first. Retrieve for BOTH the original query and the abstract version. Merge results.

Example:
- Original: "What was the gross margin in Q3 FY2024?"
- Step-back: "What financial performance metrics are reported quarterly?"

The original retrieves the specific data row. The step-back retrieves the methodology section and section headers that contain context for interpreting the number. Together, the LLM can give a richer, more accurate answer.

Paper: Zheng et al. 2023 (DeepMind) — "Take a Step Back: Evoking Reasoning via Abstraction"

Cost: one extra LLM call + one extra vector search (~300ms).

### Q: How does conversational memory work in the agent?

session_id is passed with every query. The `ConversationMemory` class (in-memory dict, thread-safe) stores a rolling deque of (question, answer) pairs per session. On each query, the history is formatted and injected into the system prompt before the LLM call.

The LLM sees:
```
Previous conversation:
Q: What is the revenue for FY2023?
A: ₹4,200 crore (Source 1: annual_report.pdf | p.18)

Q: How does that compare to FY2022?
```
...and can resolve the reference correctly.

Window size = 5 by default (configurable). Larger windows = more context, higher token cost.

### Q: What is CRAG and when does it trigger web search?

CRAG = Corrective RAG. After retrieval, grade each chunk:
- relevant: chunk directly answers or strongly supports the query
- ambiguous: partial overlap
- irrelevant: unrelated — dropped entirely

If fewer than `min_relevant_chunks` (default: 1) chunks survive, return `needs_web_search=True` → the agent calls `search_web` instead of generating from empty context.

CRAG prevents hallucination from off-topic chunks. Without it, the LLM sometimes ignores irrelevant chunks and sometimes hallucinates from them — unpredictable. With CRAG, the filtering is explicit and logged.

### Q: Why switch from alpha-blend to RRF for hybrid merge?

Alpha-blend: `score = α × dense + (1-α) × BM25`
Problem: dense scores are cosine similarities [0,1]; BM25 raw scores have no upper bound. Normalisation helps but introduces artifacts.

RRF: `score(d) = Σ 1/(k + rank(d))` — only rank positions matter, not raw scores.
- Chunk ranked #1 by dense + #3 by BM25 → high RRF score
- Chunk ranked #1 by BM25 but not in dense results → moderate score
- No calibration needed between score systems

k=60 is the standard constant from Cormack 2009 and works well empirically.

### Q: How does incremental ingestion work?

Before embedding, call `backend.get_existing_ids(chunk_ids)` → returns chunk_ids already in the store. Filter to only net-new chunk_ids. Only those go through the embedding model and upsert.

Chunk IDs are deterministic: SHA-256(source_name + chunk_index). The same content at the same position always gets the same ID. Modified content → different text → different chunk_id → triggers re-embed. Unchanged content → same ID → skipped.

Combined with the embedding cache (SHA-256 content hash → SQLite), even when re-embedding is triggered, identical chunks reuse cached vectors.

### Q: How does URL ingestion work?

`POST /ingest/url` accepts a URL. The server calls `load_url()` which:
1. Fetches the page with requests (30s timeout)
2. Strips noise with BeautifulSoup: `<script>`, `<nav>`, `<footer>`, `<aside>` removed
3. Extracts main content: prefers `<main>` > `<article>` > `<body>`
4. Converts to Markdown with html2text (preserves `#` headings, tables, links)
5. Returns RawDocument → standard chunking → embedding → storage pipeline

The rest of the pipeline is completely unaware it came from a URL vs a PDF.

### Q: What is online RAGAS evaluation?

5% of live queries (configurable via `online_eval_sample_rate`) are sampled asynchronously in a background thread. For each sample, faithfulness + answer_relevance is computed and written to the audit log.

- No latency impact on the request path (background executor)
- Results visible at `/audit/recent` with `[RAGAS_SAMPLE]` tag
- Catches quality degradation from model updates or data drift without needing a manual eval run

---

## Phase F: Production Observability — Key Interview Notes

### Q: Walk me through your monitoring setup.

Three-layer: Prometheus collects metrics (pull-based scrape of `/metrics` every 15s), Grafana visualises them (12-panel dashboard, auto-provisioned), Prometheus Alertmanager sends alerts (10 PromQL rules). Additionally, every LLM call is traced in LangSmith or Langfuse — tagged by session_id so multi-turn conversations are grouped.

Key metric to cite: `docqa_query_duration_seconds` p95 latency. In our load tests, p95 was ~4s with caching disabled, ~800ms with 40% cache hit rate.

### Q: Why did you add Celery?

FastAPI BackgroundTasks runs ingestion in the API process. If the pod crashes mid-way through a 200-page PDF (Vision OCR takes 10+ min), the job disappears — no record, no retry, no alert. Celery writes the task to Redis first. Pod crash → task stays in queue → another worker picks it up. Three retries with 30-second backoff on transient errors. All task states visible in Flower.

Concretely: `/ingest/async` used to return `{"job_id": ..., "status": "pending"}` and the job lived only in an in-memory dict (`_ingest_jobs`). Now the dict is still there for fast status responses, but the actual work is in Redis, and `/ingest/status` enriches the response with live Celery task state.

### Q: How does Redis fit into your architecture?

Redis serves three roles with one instance (separated by key prefix):

| Role | Key prefix | Pattern |
|------|------------|---------|
| Conversation memory | `docqa:session:<id>` | Redis list, LPUSH/LTRIM/EXPIRE |
| Semantic cache | `docqa:cache:exact:<hash>` | SETEX with TTL |
| Embedding index | `docqa:cache:vectors` | Redis hash, all embeddings for cosine scan |
| Celery broker | (Celery internal) | List-based queue |

Both memory and cache degrade gracefully when Redis is down — the system continues operating without session continuity or caching.

### Q: What is your Prometheus scrape target?

`api:8000/metrics` — the FastAPI `/metrics` endpoint returns Prometheus text format. The endpoint updates point-in-time gauges (vector store size, cache entry count) on every scrape, then calls `prometheus_client.generate_latest()`. Scrape interval: 15s. The Prometheus config is in `monitoring/prometheus/prometheus.yml` and is mounted into the Prometheus container via Docker Compose volume.

### Q: Name one alert that would wake you up at 2am.

`DocQAHighErrorRate`: `rate(docqa_http_requests_total{status_code=~"5.."}[5m]) / rate(docqa_http_requests_total[5m]) > 0.20` — if more than 20% of requests are 5xx for 2 minutes, that is a critical production incident. Likely cause: LLM API is down or rate-limited, ChromaDB connection dropped, or an unhandled exception in the query path.

