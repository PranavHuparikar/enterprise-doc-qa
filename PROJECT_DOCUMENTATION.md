# Enterprise Document Q&A Agent — Full Project Documentation

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture Diagram](#2-architecture-diagram)
3. [Tech Stack](#3-tech-stack)
4. [Full Ingestion Workflow](#4-full-ingestion-workflow)
5. [Full Query Workflow](#5-full-query-workflow)
6. [Phase 2 Enhancement Pipeline](#6-phase-2-enhancement-pipeline)
7. [Key Code Components](#7-key-code-components)
8. [All API Endpoints](#8-all-api-endpoints)
9. [All Configuration Variables](#9-all-configuration-variables)
10. [Docker Deployment](#10-docker-deployment)
11. [AWS / Kubernetes Deployment](#11-aws--kubernetes-deployment)

---

## 1. Project Overview

This is a production-grade **Retrieval-Augmented Generation (RAG)** system with an agentic AI layer and a comprehensive Phase 2 enhancement pipeline. Users upload documents (PDF, DOCX, TXT, Markdown) through a web UI and ask natural-language questions. The system retrieves the most relevant passages and uses an LLM to generate a cited, faithfulness-checked answer.

### What makes it "enterprise-grade"

- **Multilingual**: Documents in 11 Indian languages (Hindi, Tamil, Telugu, Malayalam, Kannada, Bengali, Marathi, Gujarati, Punjabi, Odia) are automatically translated to English before storage.
- **5-Tier PDF extraction**: Tier 0 (Docling) + 4-tier fallback pipeline handles digital PDFs, table-heavy PDFs, scanned PDFs, handwritten documents, and image-only PDFs.
- **Dual vector store**: Pinecone (cloud, production) or ChromaDB (local, dev) — switch with one `.env` line.
- **Dual LLM**: OpenAI GPT-4o-mini or local Ollama — switch with one `.env` line.
- **Streaming responses**: Tokens appear word-by-word like ChatGPT via Server-Sent Events.
- **Report generation**: Generate structured financial, summary, or general reports from ingested documents with PDF download.
- **Agentic loop**: LangGraph-powered agent with configurable tool routing.
- **Cross-encoder reranking**: Bi-encoder retrieval → cross-encoder reranking improves precision significantly.
- **Semantic caching**: Two-tier exact + cosine similarity cache eliminates redundant LLM calls.
- **Input guardrails**: Prompt-injection detection (11 regex patterns) + output PII redaction.
- **Faithfulness scoring (LLM-as-judge)**: Every answer is graded 0.0–1.0 for groundedness.
- **RAGAS evaluation**: Built-in evaluation framework with faithfulness, answer relevance, context recall metrics.
- **Background ingestion**: Large PDFs ingested asynchronously — UI stays responsive.
- **Document versioning**: SHA-256 content hash per chunk enables deduplication on re-ingest.
- **Structured JSON logging**: Production logs parseable by Datadog, CloudWatch, Loki.
- **Tenacity retry**: All OpenAI API calls retry with exponential backoff on 429/5xx.

---

## 2. Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                               STREAMLIT UI                                    │
│                                                                               │
│  ┌─────────────────────────┐  ┌─────────────────────────┐  ┌──────────────┐  │
│  │      💬 Chat Tab         │  │   📊 Report Generator   │  │  🧪 RAGAS    │  │
│  │  - Chat history          │  │  - Source selector      │  │  Eval Tab    │  │
│  │  - Level 1 confidence    │  │  - Report type dropdown │  │  - Generate  │  │
│  │  - Level 2 faithfulness  │  │  - PDF download         │  │    dataset   │  │
│  │  - Cache hit badge       │  │                         │  │  - Run eval  │  │
│  │  - Level 4 chunk scores  │  └─────────────────────────┘  │  - Metrics   │  │
│  └─────────────────────────┘                                └──────────────┘  │
│  ┌──────────────────────────────────────────────────────────────────────────┐ │
│  │  Sidebar: Health · Upload (sync/async) · Sources · Cache stats · Toggles │ │
│  │  Pipeline controls: reranking type · cache · query opt strategy · guards  │ │
│  └──────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   │ HTTP (REST + SSE)
                                   ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                              FASTAPI BACKEND                                  │
│  POST /ingest      POST /ingest/async   GET /ingest/status/{job_id}           │
│  POST /query       POST /query/stream   GET /sources   DELETE /sources/{name} │
│  POST /report      GET /report/download  GET /health   GET /stats             │
│  GET  /cache/stats POST /cache/clear    POST /eval/generate POST /eval/run    │
│  GET  /debug/search                                                            │
└──────────────┬───────────────────────────────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                     ENHANCED AGENT PIPELINE (Phase 2)                         │
│                                                                               │
│  Query ──► [1] Input Guardrails ──► [2] Semantic Cache ──► [3] Retrieval     │
│                 (injection detect)      (exact + cosine)       (BGE-M3 +      │
│                                                                 query opt)    │
│                                                    │                          │
│                                             [4] Reranking                     │
│                                          (cross-encoder or LLM)               │
│                                                    │                          │
│                                        [5] LangGraph LLM call                 │
│                                          (pre-injected context)               │
│                                                    │                          │
│                                       [6] Faithfulness Score                  │
│                                          (LLM-as-judge 0.0-1.0)              │
│                                                    │                          │
│                                       [7] Output Guardrails                   │
│                                          (PII redaction)                      │
│                                                    │                          │
│                                         [8] Cache Store                       │
│                                                    │                          │
│                                              Answer + metadata                 │
└──────────────────────────────────────────────────────────────────────────────┘
               │
    ┌──────────┴──────────┐
    ▼                     ▼
┌──────────────┐    ┌─────────────────────────────────────┐
│ VECTOR STORE │    │           LANGGRAPH GRAPH            │
│              │    │  call_model → tools → generate_answer│
│ Pinecone     │◄───│  Tools: retrieve_from_documents      │
│   OR         │    │          search_web (DuckDuckGo)     │
│ ChromaDB     │    └─────────────────────────────────────┘
└──────────────┘

INGESTION PIPELINE:
┌──────────────────────────────────────────────────────────────────────────────┐
│  File → DocumentLoader → DocumentChunker → EmbeddingModel → VectorStore      │
│                                                                               │
│  PDF Extraction Tiers:                                                        │
│  Tier 0: Docling (IBM)    — DocLayNet model + EasyOCR + table reconstruction │
│     ↓ (if <200 chars or not installed)                                        │
│  Tier 1: pypdf            — digital text extraction (fast)                    │
│  Tier 2: pdfplumber       — table extraction → Markdown                       │
│  Tier 3: pytesseract      — OCR for scanned pages (300 DPI, 11 languages)    │
│  Tier 4: GPT-4o Vision    — images, handwriting, diagrams (tenacity retry)   │
│                                                                               │
│  Each chunk: source, chunk_index, doc_version (SHA-256[:8]), content_hash    │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Tech Stack

| Layer | Technology | Why |
|---|---|---|
| **LLM** | GPT-4o-mini (OpenAI) or Llama 3.1 (Ollama) | Swap via `.env` — no code change |
| **Vision / Handwriting** | GPT-4o-mini Vision API | Strong image+text understanding; retried on 429/5xx |
| **Embeddings** | BAAI/bge-m3 | 1024-dim, 100+ languages including all Indian scripts |
| **Vector DB** | Pinecone (cloud) / ChromaDB (local) | Pinecone for production scale; Chroma for offline dev |
| **Document parser** | Docling (IBM) | DocLayNet layout model + EasyOCR + table reconstruction |
| **Reranker** | ms-marco-MiniLM-L-6-v2 / GPT-4o-mini | Cross-encoder improves retrieval precision over bi-encoder alone |
| **Agent framework** | LangGraph | Transparent, debuggable stateful agent graph |
| **Semantic cache** | In-process (cosine similarity) | Two-tier exact+semantic cache, ~5ms lookup for 500 entries |
| **Query optimization** | Adaptive / HyDE / Multi-query / Decompose | Transforms queries before retrieval to improve recall |
| **Guardrails** | Regex + LLM | Input: injection detection; Output: PII redaction |
| **Evaluation** | RAGAS-style (LLM-as-judge) | Faithfulness, answer relevance, context recall |
| **API** | FastAPI + uvicorn | Async, auto-docs, SSE streaming, background tasks |
| **UI** | Streamlit | Rapid prototyping, per-request pipeline toggles |
| **PDF extraction** | pypdf + pdfplumber + pytesseract + PyMuPDF | Each covers a gap the others miss |
| **Translation** | deep-translator (Google backend) | Free, no API key, supports all 11 target languages |
| **Language detection** | langdetect | Lightweight, works offline |
| **Report PDF** | reportlab | Pure Python PDF generation |
| **Config** | pydantic-settings | Type-safe `.env` loading with validation |
| **Retries** | tenacity | Exponential backoff with jitter on all OpenAI calls |
| **Logging** | python-json-logger | Structured JSON in production, plain text in debug mode |

---

## 4. Full Ingestion Workflow

```
User uploads file via Streamlit sidebar
         │
         ▼
POST /ingest  OR  POST /ingest/async
  - Validates file extension (.pdf, .txt, .md, .docx)
  - Validates file size (≤ MAX_FILE_SIZE_MB)
  - Saves file to ./uploads/
  - Async: returns job_id immediately, runs pipeline in background
         │
         ▼
IngestionPipeline.ingest_file()
         │
    ┌────▼────┐
    │ Stage 1 │  DocumentLoader.load()
    │  LOAD   │
    └────┬────┘
         │
         ├── .txt / .md ──► read_text(encoding="utf-8")
         │
         ├── .docx ────────► python-docx
         │                   Paragraphs + Tables → Markdown rows
         │
         └── .pdf ─────────► Try Docling first (Tier 0):
                              Docling output ≥200 chars? → use it, skip Tier 1-3
                              │  (fallback if Docling not installed or fails)
                              │
                              Per-page 4-tier fallback pipeline:
                              │
                              ├── Tier 1: pypdf.extract_text()
                              │   _needs_ocr()? → len < 100 chars
                              │                  OR > 30% non-ASCII
                              │
                              ├── Tier 2: pdfplumber tables
                              │   Always runs, appended to Tier 1
                              │
                              ├── Tier 3: OCR (if needs_ocr=True)
                              │   pdf2image → PIL at 300 DPI
                              │   pytesseract.image_to_string()
                              │
                              └── Tier 4: Vision (conditional, tenacity retry)
                                  ┌── if needs_ocr AND ocr_text ≥ 300 chars
                                  │   → skip (OCR worked, save API cost)
                                  ├── elif all tiers produced nothing
                                  │   → force Vision (photo-to-PDF fallback)
                                  └── else → _page_has_images()?
                                      ├── XObject images detected → Vision
                                      ├── Image blocks in page dict → Vision
                                      └── No images → skip
                              │
                              └── Translation pipeline:
                                  langdetect.detect(text[:1000])
                                  if lang != "en":
                                    GoogleTranslator (paragraph batches ≤4500 chars)
                                  → stored in metadata: original_language, translated
         │
    ┌────▼────┐
    │ Stage 2 │  DocumentChunker.chunk()
    │  CHUNK  │
    └────┬────┘
         │
         RecursiveCharacterTextSplitter
         separators: ["\n\n", "\n", ". ", " ", ""]
         chunk_size=512, chunk_overlap=128
         Filter: discard chunks < 50 chars
         Each chunk gets:
           source, chunk_index, chunk_id (deterministic)
           doc_version = SHA-256(content)[:8]   ← 8-char fingerprint
           content_hash = SHA-256(content)       ← full hash for dedup
         │
    ┌────▼────┐
    │ Stage 3 │  VectorStore.add_chunks()
    │ EMBED + │
    │  STORE  │
    └────┬────┘
         │
         EmbeddingModel.encode(texts, batch_size=16)
         → BAAI/bge-m3, normalize_embeddings=True
         → 1024-dim float vectors
         │
         ├── Pinecone: upsert in batches of 100
         │   text stored inside metadata["text"]
         │   ID = chunk_id (deterministic → idempotent re-ingest)
         │
         └── ChromaDB: collection.upsert()
             cosine space, HNSW index
         │
         ▼
    IngestionResult(success=True, chunks_stored=N)
    → sources_registry.json updated (fast local index)
    → semantic cache invalidated (new document changes retrieval)
    → UI shows "✅ filename.pdf — N chunks stored"
```

---

## 5. Full Query Workflow

### Baseline Path (Phase 1)

```
User types question
         │
         ▼
POST /query  OR  POST /query/stream
         │
         ▼
run_agent(query)  →  LangGraph graph.invoke(initial_state)

─────────── AGENT LOOP ───────────
  call_model → route_after_model → tools (retrieve/web) → call_model → generate_answer → END
  Max iterations: 5 (safety guardrail)
─────────────────────────────────
```

### Enhanced Path (Phase 2 — default)

```
POST /query  with PipelineOptions
         │
         ▼
run_enhanced_agent(query, pipeline_options)

  [1] Input Guardrails (if enabled)
      11 regex patterns for prompt injection
      Length check (max 1000 chars)
      → blocked: return error immediately

  [2] Semantic Cache (if enabled)
      Exact hash lookup (O(1))
      Cosine similarity search (O(n), ~5ms for 500 entries)
      Hit: return cached answer with cache_age_minutes
      Miss: continue

  [3] Retrieval
      Optional query optimization:
        adaptive  → classify query type, pick strategy
        hyde      → generate hypothetical doc, embed that
        multi_query → expand to 3 variants, union results
        decompose → break complex query into sub-queries
      VectorStore.search(query, top_k=RERANKER_CANDIDATE_K=20)
      Score threshold: 0.15 (cosine similarity)

  [4] Reranking (if enabled)
      Cross-encoder (local, ms-marco-MiniLM-L-6-v2, ~25MB):
        bi_encoder_score + cross_encoder_score
        final_score = 0.3 * bi + 0.7 * cross
        Top-5 returned
      OR LLM reranker (GPT-4o-mini, per-chunk API call):
        Rate each chunk 0.0-1.0 for relevance
        Higher accuracy, higher cost

  [5] LangGraph LLM Graph
      Pre-inject top-5 reranked chunks into state
      call_model sees context directly (no tool round-trip)
      Falls back to web search (DuckDuckGo) if no chunks

  [6] Faithfulness Scoring (if enabled)
      LLM-as-judge: "Rate how grounded this answer is (0.0-1.0)"
      Context: top-3 chunks
      Score < FAITHFULNESS_THRESHOLD (0.6) → warning shown in UI

  [7] Output Guardrails (if enabled)
      PII redaction:
        email, phone (Indian + international), Aadhaar, PAN,
        credit card, SSN
      Low-confidence warning (max chunk score < 0.3)

  [8] Cache Store (if enabled)
      Store answer with TTL (default 1h)
      Returns cache_stats

Returns: answer, sources, iterations, cache_hit, faithfulness_score,
         chunk_scores, warnings, cache_stats
```

---

## 6. Phase 2 Enhancement Pipeline

### 6.1 Cross-Encoder Reranking

**The problem**: Bi-encoders (BAAI/bge-m3) embed query and documents independently. This is fast (ANN search) but loses cross-attention — the model can't see both query AND document simultaneously during scoring.

**The solution**: Cross-encoder (`ms-marco-MiniLM-L-6-v2`) sees `(query, document)` pairs jointly. Dramatically better precision. 

**Architecture**: Retrieve 20 candidates with the bi-encoder (recall-optimized), then rerank to top-5 with the cross-encoder (precision-optimized). This is the two-stage retrieval pattern used in production search systems.

**LLM reranker alternative**: GPT-4o-mini rates each chunk 0.0–1.0. Higher accuracy than the cross-encoder but costs ~0.0001/chunk and adds 1–2s latency per query.

```
final_score = 0.3 × bi_encoder_score + 0.7 × cross_encoder_score
```

---

### 6.2 Semantic Cache

Two-tier lookup:
1. **Exact hash** (O(1)): SHA-256 of the normalized query. Handles identical repeated questions.
2. **Cosine similarity** (O(n×d)): Embed the query, compute similarity against all cached query embeddings. Returns a cached answer if similarity ≥ 0.92.

**TTL**: 1 hour (configurable). Entries expire automatically — stale answers for updated documents won't persist.

**Cache invalidation**: Every ingest or delete call clears the entire cache. This is conservative but correct — new documents change the best answer to many existing questions.

**Performance**: ~5ms lookup for 500 entries. For simple Q&A workloads with repeated questions, cache hit rates of 40–60% are realistic, reducing LLM API cost proportionally.

---

### 6.3 Query Optimization

Transforms the raw user query before retrieval to improve recall:

| Strategy | How it works | Best for |
|---|---|---|
| `adaptive` | Classifies query first, picks strategy | General use (default) |
| `hyde` | Generates a hypothetical answer, embeds that | Factual lookup questions |
| `multi_query` | Expands to 3 variants, union results | Ambiguous or broad questions |
| `decompose` | Breaks into sub-questions, answers each | Multi-part complex questions |

Disabled by default (`ENABLE_QUERY_OPTIMIZATION=false`) — adds 1–2s latency per query. Enable for complex document sets or when context recall is low.

---

### 6.4 Input Guardrails (Prompt Injection Detection)

11 regex patterns catch injection attempts:

```
"ignore previous instructions", "system prompt", "jailbreak",
"act as", "you are now", "forget everything", "bypass",
"disregard", "new instructions", "override", "pretend you are"
```

Also enforces a length limit (1000 chars) to prevent context-window flooding attacks.

---

### 6.5 Output Guardrails (PII Redaction)

Redacts before returning the answer to the UI:

| PII type | Pattern example | Replacement |
|---|---|---|
| Email | `user@example.com` | `[EMAIL REDACTED]` |
| Indian phone | `+91 98765 43210` | `[PHONE REDACTED]` |
| International phone | `+1-555-555-5555` | `[PHONE REDACTED]` |
| Aadhaar | `1234 5678 9012` | `[AADHAAR REDACTED]` |
| PAN | `ABCDE1234F` | `[PAN REDACTED]` |
| Credit card | `4111 1111 1111 1111` | `[CARD REDACTED]` |
| SSN (US) | `123-45-6789` | `[SSN REDACTED]` |

---

### 6.6 Faithfulness Scoring (Level 2 Quality)

After answer generation, a second LLM call scores how grounded the answer is:

```
Prompt: "Rate how faithful this answer is to the context (0.0-1.0)."
Context: top-3 retrieved chunks
Answer: generated answer
Output: single decimal 0.0 (hallucinated) to 1.0 (fully supported)
```

- Score ≥ 0.6: displayed as green "Faithful: 72%" in UI
- Score < 0.6: displayed with orange warning "Low faithfulness — verify against source"
- Score = -1.0: check skipped (no chunks retrieved, or API failed)

Cost: ~$0.00008/query with GPT-4o-mini.

---

### 6.7 RAGAS Evaluation (Level 3 Quality)

Built-in evaluation tab generates a synthetic test dataset from ingested documents and measures:

| Metric | Weight | What it measures |
|---|---|---|
| **Faithfulness** | 0.4 | Is the answer grounded in retrieved context? |
| **Answer Relevance** | 0.3 | Does the answer address the question? |
| **Context Recall** | 0.3 | Did retrieval find the right chunks? |

`Overall = 0.4×faithfulness + 0.3×relevance + 0.3×recall`

Dataset generation: GPT-4o-mini synthesizes Q&A pairs from sampled document chunks. In production, mix synthetic pairs with human-reviewed golden examples.

---

### 6.8 Level 1–4 RAG Quality UI

| Level | What | Where |
|---|---|---|
| L1 | Confidence badge (High/Medium/Low) based on max chunk score | Below every answer |
| L2 | Faithfulness % with threshold warning | Below every answer |
| L3 | RAGAS evaluation tab with aggregate + per-sample metrics | Separate tab |
| L4 | Per-chunk score bars (bi-encoder, cross-encoder, final) | Expandable section in chat |

---

### 6.9 Background Ingestion

Large PDFs (multi-page scanned documents with Vision) can take 2–5 minutes. The async path avoids blocking the UI:

```
POST /ingest/async → { "job_id": "a1b2c3d4", "status": "pending" }
                     (returns immediately)

GET /ingest/status/a1b2c3d4 → { "status": "running", "elapsed_seconds": 45 }
GET /ingest/status/a1b2c3d4 → { "status": "done", "chunks_stored": 87 }
```

The Streamlit UI polls every 3 seconds and shows a progress spinner until done.

---

### 6.10 Document Versioning

Every chunk now carries two metadata fields:

```python
"doc_version": "a1b2c3d4"       # first 8 hex chars of SHA-256
"content_hash": "a1b2c3d4..."   # full 64-char SHA-256 hex
```

Use cases:
- **Change detection**: if `content_hash` matches what's already stored, the chunk hasn't changed — skip re-embedding (saves API cost).
- **Audit trail**: know exactly which version of a document produced which answer.
- **Idempotent re-ingest**: deterministic `chunk_id` + `content_hash` allow safe re-ingestion without duplicates.

---

### 6.11 Tenacity Retry (Reliability)

All external OpenAI API calls are wrapped with `@openai_retry`:

```
Attempt 1: immediate
Attempt 2: ~1s delay + jitter
Attempt 3: ~2s delay + jitter
Attempt 4: ~4s delay + jitter (max)
→ reraise if all 4 fail
```

Covered call sites:
- `_call_vision_api()` in `loader.py` — Vision API during ingestion
- `_call_faithfulness_llm()` in `enhanced_graph.py` — faithfulness scoring
- Query optimization LLM calls (HyDE, multi-query, decompose)

Jitter prevents the thundering-herd problem where all retrying clients hit the API simultaneously after a rate-limit window resets.

---

### 6.12 Structured JSON Logging

`src/core/logger.py` outputs JSON in production (`DEBUG=false`) and human-readable text in development (`DEBUG=true`):

```json
{"timestamp": "2025-04-30T10:15:32", "level": "INFO", "logger": "enhanced_graph", "message": "[EnhancedAgent] cache=True rerank=cross_encoder faithfulness=0.87"}
```

JSON logs are directly ingestible by Datadog, CloudWatch, Loki, Splunk. Each log line carries `timestamp`, `level`, `logger` (module name), and `message` — enough to reconstruct the request timeline across distributed services.

---

## 7. Key Code Components

### 7.1 `src/core/config.py` — Settings

Central configuration object. All modules call `get_settings()` — never `os.environ` directly. Uses `pydantic-settings` for type-safe `.env` loading.

**Why `_CSVAwareDotEnvSource`?** pydantic-settings v2 calls `json.loads()` on `list[str]` fields, so `SUPPORTED_LANGUAGES=en,hi,ta` crashes with `JSONDecodeError`. The custom source subclasses `DotEnvSettingsSource` and falls back to comma-splitting when JSON fails.

**`@lru_cache(maxsize=1)` on `get_settings()`**: The `.env` file is read exactly once per process.

---

### 7.2 `src/core/retry.py` — Tenacity Retry Helpers

```python
@openai_retry
def _call_vision_api(self, image_b64, page_num):
    ...  # automatically retried on 429, 503, timeout
```

The `_is_retryable()` predicate matches on message text rather than exception type — this keeps the retry logic provider-agnostic (works with OpenAI SDK, LangChain wrappers, or any future provider).

---

### 7.3 `src/core/logger.py` — Structured Logging

```python
# Production (DEBUG=false): JSON output
{"timestamp": "...", "level": "INFO", "logger": "src.api.main", "message": "..."}

# Development (DEBUG=true): human-readable
2025-04-30 10:15:32 | INFO     | src.api.main | POST /query — 234ms
```

---

### 7.4 `src/ingestion/loader.py` — 5-Tier PDF Extraction

**Tier 0 (Docling)**: Replaces Tiers 1+2+3 for most PDFs. DocLayNet layout model understands headers, sections, tables, figures as structured objects. EasyOCR backend is notably better than Tesseract on printed text. Falls back gracefully if not installed.

**`_needs_ocr(text)`** decides per-page whether to invoke Tesseract:
```
len(text.strip()) < OCR_CHARS_THRESHOLD (100)  → scanned page
non_ascii / total > OCR_GARBLED_THRESHOLD (0.30) → font-encoding corrupt
```

**`_page_has_images()`** checks two signals in PyMuPDF:
1. `page.get_images()` — XObject embedded images
2. `page.get_text("dict")` type=1 blocks — inline images (phone scanner apps)

**Force Vision**: If ALL tiers produce zero text, Vision fires without the image gate — handles camera-photo PDFs where the image is embedded as an opaque inline stream.

**Translation** runs BEFORE chunking — chunk boundaries always fall on complete English sentences.

---

### 7.5 `src/ingestion/chunker.py` — Chunking + Versioning

`RecursiveCharacterTextSplitter` with semantic separators `["\n\n", "\n", ". ", " ", ""]`. Each `DocumentChunk` gets:

```python
chunk_id     = f"{safe_source}_chunk_{index:04d}"  # deterministic, idempotent
doc_version  = sha256(content)[:8]                  # 8-char fingerprint
content_hash = sha256(content)                      # full 64-char hash for dedup
```

---

### 7.6 `src/retrieval/vector_store.py` — Facade Pattern

`VectorStore` is a facade over two backends. Score threshold (0.15 cosine) is applied in the facade — not in either backend — so it's always consistent regardless of which backend is active.

**ChromaDB score conversion**: Chroma returns distance [0,2]; converted to similarity: `score = 1 - dist/2`.

---

### 7.7 `src/improvements/enhanced_graph.py` — Full Enhancement Pipeline

`run_enhanced_agent(query, pipeline_options)` runs all 8 pipeline stages. Every option falls back to `.env` defaults if not specified per-request:

```python
opts = pipeline_options or {}
use_reranking  = opts.get("enable_reranking",   settings.enable_reranking)
reranker_type  = opts.get("reranker_type",       settings.reranker_type)
use_cache      = opts.get("enable_cache",         settings.enable_semantic_cache)
use_query_opt  = opts.get("enable_query_optimization", ...)
use_guardrails = opts.get("enable_guardrails",   settings.enable_guardrails)
```

`_build_llm_graph()` is a minimal LangGraph that starts at `call_model` — retrieval is done outside the graph and injected into state. This avoids the graph overwriting pre-retrieved chunks.

---

### 7.8 `src/api/main.py` — FastAPI Application

**Lifespan** pre-warms BGE-M3 on startup — first query is fast.

**`/health`** now checks both vector store AND embedding model readiness. Returns `status: "degraded"` if the embedding model fails its probe encode. Useful for Kubernetes readiness probes.

**Sources registry** (`./data/sources_registry.json`): Fast local alternative to Pinecone's slow zero-vector scan. Updated on every ingest/delete. Loaded in O(1) for `/sources` and `/health`.

**SSE streaming** (`/query/stream`): Runs `run_enhanced_agent()` in an asyncio executor, then emits `token`, `sources`, `metadata` (faithfulness, cache_hit, chunk_scores, warnings), and `done` events.

---

### 7.9 `src/ui/app.py` — Streamlit UI

Three tabs: Chat, Report Generator, RAGAS Eval.

**Sidebar pipeline controls** (all per-request, no server restart):
- Reranking on/off + type selector (cross_encoder / llm)
- Semantic cache on/off
- Query optimization on/off + strategy selector
- Guardrails on/off

**Level 1–4 quality display** inline in chat:
- L1: colour-coded confidence badge
- L2: faithfulness % with threshold warning
- L4: expandable chunk score bars (bi, cross, final)

**Background job tracking**: `st.session_state.bg_jobs` dict polls `/ingest/status/{job_id}` every 3 seconds and updates a per-file spinner.

---

## 8. All API Endpoints

### System

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness + readiness: vector store chunks, embedding model probe, sources |
| `GET` | `/stats` | Raw vector store statistics |
| `GET` | `/debug/search?q=...&top_k=10` | Raw retrieval scores WITHOUT threshold filter — use to diagnose empty results |

### Documents

| Method | Path | Description |
|---|---|---|
| `GET` | `/sources` | List ingested documents (registry-backed, fast) |
| `DELETE` | `/sources/{name}` | Remove document + invalidate cache |
| `POST` | `/ingest` | Synchronous upload + ingest |
| `POST` | `/ingest/async` | Non-blocking: returns `job_id` immediately |
| `GET` | `/ingest/status/{job_id}` | Poll background job: pending → running → done/failed |

### Query

| Method | Path | Description |
|---|---|---|
| `POST` | `/query` | Full enhanced pipeline, returns complete answer + metadata |
| `POST` | `/query/stream` | Same pipeline, tokens streamed as SSE |

**Request body for /query and /query/stream**:
```json
{
  "query": "What is the total revenue?",
  "pipeline": {
    "enable_reranking": true,
    "reranker_type": "cross_encoder",
    "enable_cache": true,
    "enable_query_optimization": false,
    "query_strategy": "adaptive",
    "enable_guardrails": true
  }
}
```

**Response** includes: `answer`, `sources`, `iterations`, `processing_time_ms`, `cache_hit`, `cache_age_minutes`, `faithfulness_score`, `chunk_scores`, `warnings`.

### Cache

| Method | Path | Description |
|---|---|---|
| `GET` | `/cache/stats` | Hit rate, exact hits, semantic hits, misses, entries |
| `POST` | `/cache/clear` | Clear all cached entries |

### Evaluation

| Method | Path | Description |
|---|---|---|
| `POST` | `/eval/generate?max_questions=10` | Auto-generate RAGAS eval dataset from stored chunks |
| `POST` | `/eval/run?max_questions=5` | Run RAGAS evaluation, return aggregate + per-sample scores |

### Reports

| Method | Path | Description |
|---|---|---|
| `POST` | `/report` | Generate structured report (financial/summary/general) |
| `GET` | `/report/download?source=...&report_type=financial` | Same report as downloadable PDF |

---

## 9. All Configuration Variables

### App

| Variable | Default | Effect |
|---|---|---|
| `DEBUG` | `false` | `true` → human-readable logs, `false` → JSON logs |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

### LLM Provider

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` = GPT-4o-mini cloud; `ollama` = local Llama |
| `LLM_MODEL` | `gpt-4o-mini` | Any OpenAI or Ollama model name |
| `LLM_TEMPERATURE` | `0.1` | 0.0 = deterministic; 0.5+ = creative; never >0.3 for RAG |
| `LLM_MAX_TOKENS` | `2048` | Response length cap |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OPENAI_API_KEY` | — | Required for OpenAI and Vision API |

---

### Embeddings

| Variable | Default | Notes |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Changing requires full re-ingestion (1024 dim) |
| `EMBEDDING_DEVICE` | `cpu` | `cuda` for GPU, `mps` for Apple Silicon |

---

### Vector Store

| Variable | Default | Notes |
|---|---|---|
| `VECTOR_STORE_TYPE` | `pinecone` | `pinecone` or `chroma` |
| `PINECONE_API_KEY` | — | Required for Pinecone |
| `PINECONE_INDEX_NAME` | `enterprise-rag` | Must be created with dim=1024, metric=cosine |
| `PINECONE_CLOUD` | `aws` | Cloud of your Pinecone index |
| `PINECONE_REGION` | `us-east-1` | Region of your Pinecone index |
| `CHROMA_PERSIST_DIR` | `data/chroma_db` | Local ChromaDB directory |
| `CHROMA_COLLECTION_NAME` | `enterprise_docs` | ChromaDB collection name |

---

### Chunking

| Variable | Default | Tradeoff |
|---|---|---|
| `CHUNK_SIZE` | `512` | Larger = more context per chunk but coarser retrieval |
| `CHUNK_OVERLAP` | `128` | 25% of chunk_size = empirical sweet spot |

> Warning: changing these requires full re-ingestion.

---

### Retrieval

| Variable | Default | Notes |
|---|---|---|
| `RETRIEVAL_TOP_K` | `5` | Final chunks returned to LLM after reranking |
| `RETRIEVAL_SCORE_THRESHOLD` | `0.15` | Cosine similarity cutoff; 0.15 preserves Vision-extracted chunks |

---

### Reranking (Phase 2)

| Variable | Default | Notes |
|---|---|---|
| `ENABLE_RERANKING` | `true` | Toggle cross-encoder/LLM reranking |
| `RERANKER_TYPE` | `cross_encoder` | `cross_encoder` (local, fast) or `llm` (GPT quality, costs tokens) |
| `RERANKER_CANDIDATE_K` | `20` | Bi-encoder retrieves this many; reranker reduces to RETRIEVAL_TOP_K |

---

### Semantic Cache (Phase 2)

| Variable | Default | Notes |
|---|---|---|
| `ENABLE_SEMANTIC_CACHE` | `true` | Two-tier exact + cosine similarity cache |
| `CACHE_SIMILARITY_THRESHOLD` | `0.92` | ≥0.92 cosine = "same question" for cache hit |
| `CACHE_TTL_SECONDS` | `3600` | Entries expire after 1 hour |
| `CACHE_MAX_ENTRIES` | `500` | LRU eviction above this limit |

---

### Query Optimization (Phase 2)

| Variable | Default | Notes |
|---|---|---|
| `ENABLE_QUERY_OPTIMIZATION` | `false` | Disabled by default — adds 1–2s latency |
| `QUERY_OPTIMIZATION_STRATEGY` | `adaptive` | `adaptive` / `hyde` / `multi_query` / `decompose` |

---

### Guardrails (Phase 2)

| Variable | Default | Notes |
|---|---|---|
| `ENABLE_GUARDRAILS` | `true` | Input injection detection + output PII redaction |

---

### Faithfulness Check (Phase 2)

| Variable | Default | Notes |
|---|---|---|
| `ENABLE_FAITHFULNESS_CHECK` | `true` | Second LLM call after answer generation (~$0.00008/query) |
| `FAITHFULNESS_THRESHOLD` | `0.6` | Scores below this show a warning in the UI |

---

### Agent

| Variable | Default | Notes |
|---|---|---|
| `AGENT_MAX_ITERATIONS` | `5` | Max tool calls before forcing answer generation |

---

### OCR (Tier 3)

| Variable | Default | Notes |
|---|---|---|
| `OCR_CHARS_THRESHOLD` | `100` | Pages with fewer chars from pypdf trigger OCR |
| `OCR_GARBLED_THRESHOLD` | `0.30` | Non-ASCII fraction above this triggers OCR |
| `TESSERACT_LANGUAGES` | `eng+hin+tam+...` | Language packs for Tesseract |

---

### Vision (Tier 4)

| Variable | Default | Notes |
|---|---|---|
| `VISION_MODEL` | `gpt-4o-mini` | Vision model — retried on 429/5xx with tenacity |

---

### Multilingual

| Variable | Default | Notes |
|---|---|---|
| `SUPPORTED_LANGUAGES` | `en,hi,ta,te,ml,kn,bn,mr,gu,pa,or` | BCP-47 codes; `en` = no translation |

---

### API

| Variable | Default | Notes |
|---|---|---|
| `API_HOST` | `0.0.0.0` | Bind to all interfaces |
| `API_PORT` | `8000` | uvicorn listen port |
| `MAX_FILE_SIZE_MB` | `50` | Upload size limit |

---

## 10. Docker Deployment

```yaml
# docker-compose.yml summary:

services:
  api:
    build: .
    env_file: .env
    ports: ["8000:8000"]
    volumes:
      - uploads_data:/app/uploads
      - chroma_data:/app/chroma_db
      - registry_data:/app/data    # sources_registry.json
    healthcheck:
      test: curl -f http://localhost:8000/health
      start_period: 60s   # BGE-M3 loads slowly on cold start

  ui:
    build:
      dockerfile: Dockerfile.ui
    environment:
      API_URL: http://api:8000    # Internal Docker DNS — NOT localhost
    depends_on:
      api: { condition: service_healthy }
    ports: ["8501:8501"]
```

**Key notes**:
- `API_URL=http://api:8000` — inside Docker, containers communicate by service name.
- `start_period: 60s` — BGE-M3 (~570MB) takes 30–60 seconds to load. The `/health` endpoint now checks embedding model readiness, so Docker correctly waits.
- The API Dockerfile installs all 11 Tesseract language packs at build time. The UI Dockerfile only needs `streamlit` + `requests`.
- Named volumes persist uploads, ChromaDB data, and the sources registry across restarts.
- `DEBUG=false` in production → JSON logs. Mount a log driver (e.g., `awslogs`) to ship to CloudWatch.

### Production checklist

- [ ] `OPENAI_API_KEY` in secure secret store (not in image)
- [ ] `PINECONE_API_KEY` in secure secret store
- [ ] `API_CORS_ORIGINS` restricted to your frontend URL (not `["*"]`)
- [ ] `DEBUG=false` → JSON logging enabled
- [ ] `ENABLE_GUARDRAILS=true` (default)
- [ ] `ENABLE_RERANKING=true` (default)
- [ ] `ENABLE_SEMANTIC_CACHE=true` (default)
- [ ] Pinecone index created with `dimension=1024, metric=cosine`
- [ ] Tesseract language packs installed if multilingual OCR needed

---

## 11. AWS / Kubernetes Deployment

This section documents the full production deployment path: AWS services used, what each Kubernetes manifest does, how secrets flow from AWS Secrets Manager into the pods, and how the GitHub Actions CD pipeline works end-to-end.

---

### 11.1 AWS Service Map

| AWS Service | Purpose in this system |
|---|---|
| **EKS** | Managed Kubernetes cluster. Hosts API pods (2–10 replicas), UI pod, HPA, Ingress controller |
| **ECR** | Private Docker image registry. Stores API and UI images tagged by `git sha` |
| **Secrets Manager** | Stores `OPENAI_API_KEY`, `PINECONE_API_KEY`, `API_KEY` as a single JSON secret |
| **IAM — IRSA** | Pod-level AWS identity. ServiceAccount annotation → EKS injects temporary credentials into ESO pods |
| **IAM — OIDC (GitHub)** | CI/CD identity. GitHub Actions receives a short-lived token; AWS STS validates it; no static access keys stored in GitHub |
| **EBS gp3** | Persistent volumes: 20Gi for uploads, 5Gi for audit.db and sources registry |
| **ALB / NLB** | Load balancer provisioned by the NGINX Ingress controller for external traffic |
| **CloudWatch** | Log sink when Docker `awslogs` driver is configured on the EKS node group |

Pinecone is not an AWS service but its serverless index is hosted in `us-east-1` — same region as the EKS cluster — minimising vector search latency.

---

### 11.2 Kubernetes Manifests Reference

| File | What it creates | Key design decisions |
|---|---|---|
| `k8s/configmap.yaml` | `enterprise-doc-qa-config` ConfigMap | All non-secret env vars in one place; pods reference it via `envFrom.configMapRef` |
| `k8s/external-secret.yaml` | ServiceAccount, SecretStore, ExternalSecret | ESO pulls secrets from AWS Secrets Manager; pods get them as env vars without ever seeing plaintext |
| `k8s/deployment.yaml` | API Deployment (2 replicas), UI Deployment (1 replica), 2 PVCs | `maxUnavailable: 0` zero-downtime rolling updates; `startupProbe` gives BGE-M3 90s to load |
| `k8s/service.yaml` | ClusterIP Services for API (port 8000) and UI (port 8501) | Internal DNS only; external access goes through the Ingress |
| `k8s/ingress.yaml` | NGINX Ingress with TLS via cert-manager | Routes `/api/*` to FastAPI, `/*` to Streamlit; 120s proxy timeout for LLM calls |
| `k8s/hpa.yaml` | HorizontalPodAutoscaler (min 2, max 10) | Scales at 60% CPU (BGE-M3 bottleneck); scale-in stabilisation 300s to prevent thrashing |
| `k8s/secret.yaml` | Template only — never commit real values | For local K8s testing; in production this Secret is created and managed by ESO |

---

### 11.3 Secrets Management: AWS Secrets Manager + External Secrets Operator

**The flow from AWS secret to pod environment variable:**

```
AWS Secrets Manager
  └─ Secret: "enterprise-doc-qa/prod"
       └─ JSON: { OPENAI_API_KEY, PINECONE_API_KEY, API_KEY }
              │
              │  ESO polls every 1h
              ▼
       ExternalSecret CRD (k8s/external-secret.yaml)
              │
              │  ESO creates/updates
              ▼
       K8s Secret: "enterprise-doc-qa-secrets"
              │
              │  pods reference via secretRef
              ▼
       Pod env vars: OPENAI_API_KEY, PINECONE_API_KEY, API_KEY
```

**How ESO authenticates to AWS (IRSA):**

EKS supports IAM Roles for Service Accounts (IRSA). Instead of distributing AWS credentials:

1. The `enterprise-doc-qa-eso-sa` ServiceAccount is annotated with an IAM role ARN.
2. When an ESO pod starts with this ServiceAccount, EKS's Pod Identity Webhook injects a projected token volume containing a short-lived OIDC token.
3. The ESO pod presents this token to AWS STS and assumes the annotated IAM role.
4. STS returns temporary credentials (expire in 1h, auto-refreshed). No static access key exists anywhere.

The IAM role has a scoped trust policy that only allows the specific service account in the specific namespace to assume it. Any other pod, even in the same cluster, cannot use this role.

**IAM role trust policy (abbreviated):**
```json
{
  "Condition": {
    "StringEquals": {
      "oidc:sub": "system:serviceaccount:default:enterprise-doc-qa-eso-sa"
    }
  }
}
```

**One-time setup commands:**
```bash
# 1. Install ESO
helm repo add external-secrets https://charts.external-secrets.io
helm install external-secrets external-secrets/external-secrets \
  --namespace external-secrets-system --create-namespace --set installCRDs=true

# 2. Create the secret in Secrets Manager
aws secretsmanager create-secret \
  --name enterprise-doc-qa/prod \
  --region us-east-1 \
  --secret-string '{"OPENAI_API_KEY":"sk-...","PINECONE_API_KEY":"pcsk_...","API_KEY":"..."}'

# 3. Apply ESO resources
kubectl apply -f k8s/external-secret.yaml

# 4. Verify sync
kubectl get externalsecret enterprise-doc-qa-external-secret
# STATUS: SecretSynced
```

---

### 11.4 CD Pipeline: GitHub Actions → ECR → EKS

The full pipeline is in `.github/workflows/cd.yml`. It runs on every push to `main` and on manual trigger (`workflow_dispatch`). A `environment: production` gate requires human approval before the deploy job starts.

**Pipeline stages:**

```
push to main
     │
     ▼
[Manual approval gate — GitHub Environments]
     │
     ▼
[1] Checkout code
     │
     ▼
[2] OIDC auth to AWS — no static access keys
     │   GitHub token → AWS STS → temporary credentials for deploy role
     ▼
[3] Login to ECR
     │
     ▼
[4] Build + push API image
     │   Tags: ECR_URI/api:git-sha  (immutable)
     │         ECR_URI/api:latest   (mutable reference)
     ▼
[5] Build + push UI image (same tagging)
     │
     ▼
[6] Update kubeconfig for EKS
     │   aws eks update-kubeconfig — uses OIDC credentials from step 2
     ▼
[7] Patch deployment.yaml
     │   sed replaces placeholder tags with real ECR URI + git SHA
     │   Change is in-memory on CI runner — committed manifests stay as templates
     ▼
[8] kubectl apply (ordered)
     │   configmap.yaml → external-secret.yaml → deployment.yaml
     │   → service.yaml → hpa.yaml → ingress.yaml
     │   Order matters: Secrets must exist before pods start
     ▼
[9] kubectl rollout status --timeout=300s
     │   Blocks until all API pods pass readiness probes
     │   Exits non-zero if rollout stalls → job fails → team is alerted
     ▼
[10] Smoke test /health
     │   15s buffer for ALB to route traffic → curl /health → assert status=healthy
     │   Catches degraded app even when K8s probes pass
     ▼
[11] Print deploy summary (always runs)
     │   SHA, image URIs, cluster, kubectl get pods output
```

**GitHub repo secrets required:**

| Secret | Example value |
|---|---|
| `AWS_REGION` | `us-east-1` |
| `AWS_ACCOUNT_ID` | `123456789012` |
| `ECR_API_REPO` | `enterprise-doc-qa-api` |
| `ECR_UI_REPO` | `enterprise-doc-qa-ui` |
| `EKS_CLUSTER_NAME` | `enterprise-doc-qa-cluster` |

**IAM permissions for the GitHub Actions deploy role:**

| Permission | Why |
|---|---|
| `ecr:GetAuthorizationToken` | ECR login |
| `ecr:BatchCheckLayerAvailability`, `ecr:PutImage`, `ecr:InitiateLayerUpload`, `ecr:UploadLayerPart`, `ecr:CompleteLayerUpload` | Push images to ECR |
| `eks:DescribeCluster` | `update-kubeconfig` |
| EKS RBAC via `aws-auth` ConfigMap | `kubectl apply`, `rollout status`, `get pods` |

---

### 11.5 Rolling Deployments and Zero Downtime

The Deployment uses:
```yaml
strategy:
  type: RollingUpdate
  rollingUpdate:
    maxSurge: 1          # One extra pod spun up during rollout
    maxUnavailable: 0    # No existing pod terminated until the new one is ready
```

With `maxUnavailable: 0`, the rollout sequence for 2 replicas is:
1. New pod (replica 3) starts. startupProbe fires every 5s, allows 90s.
2. BGE-M3 loads (~20s). `/health` starts returning healthy.
3. Readiness probe passes. Pod 3 joins the load balancer.
4. Old pod (replica 1) is terminated. `terminationGracePeriodSeconds: 30` lets it finish in-flight LLM requests.
5. New pod (replica 4) starts. Same sequence.
6. Old pod (replica 2) is terminated.

At no point are fewer than 2 pods serving traffic.

---

### 11.6 Autoscaling

The HPA scales the API Deployment between 2 and 10 replicas based on two metrics:

| Metric | Threshold | Why |
|---|---|---|
| CPU | 60% average utilisation | BGE-M3 embedding is the bottleneck; CPU saturates before memory |
| Memory | 75% average utilisation | Secondary guard against OOM (model + app peak ~3Gi) |

Scale-up: immediate (`stabilizationWindowSeconds: 0`), max 2 pods/minute.
Scale-down: 5-minute stabilisation window, max 1 pod/minute. Prevents thrashing when load oscillates.

At 60% CPU trigger and 2 existing replicas (~500ms/embedding, ~2 queries/second/pod), scaling kicks in at ~7–8 concurrent users — before wait times become noticeable.

---

### 11.7 Storage: gp3 PersistentVolumeClaims

Two PVCs are created by `deployment.yaml`:

| PVC | Size | Mount | Contents |
|---|---|---|---|
| `enterprise-doc-qa-uploads` | 20Gi | `/app/uploads` | Uploaded PDF/DOCX/TXT files |
| `enterprise-doc-qa-data` | 5Gi | `/app/data` | `audit.db` (SQLite) + `sources_registry.json` |

Both use `storageClassName: gp3`. On EKS, this provisions an AWS EBS gp3 volume.

**gp2 vs gp3 at these sizes:**

| | gp2 (5Gi) | gp3 (5Gi) |
|---|---|---|
| Baseline IOPS | 100 (minimum) | 3,000 (always) |
| Throughput | 128 MiB/s | 125 MiB/s |
| Cost/month | $0.50 | $0.40 |

For the audit database (frequent small writes), the 30× IOPS improvement is material. For the uploads volume (large sequential writes), the cost saving is the main benefit.

The `gp3` StorageClass requires the EBS CSI driver addon, which is enabled by default on EKS 1.23+.

---

### 11.8 Rollback Procedure

If a deployment produces errors:

```bash
# Option 1: Roll back to the previous K8s revision (fastest)
kubectl rollout undo deployment/enterprise-doc-qa-api
kubectl rollout status deployment/enterprise-doc-qa-api

# Option 2: Pin to a specific previous git SHA (deterministic)
# Find the SHA from the GitHub Actions run that last succeeded.
kubectl set image deployment/enterprise-doc-qa-api \
  api=123456789.dkr.ecr.us-east-1.amazonaws.com/enterprise-doc-qa-api:PREVIOUS_SHA
kubectl rollout status deployment/enterprise-doc-qa-api --timeout=300s
```

Option 2 is preferred because the K8s revision history (`kubectl rollout history`) only goes back `revisionHistoryLimit` steps (default 10), while ECR retains all images until lifecycle policy expiry.

**ECR lifecycle policy recommendation** (keeps last 10 images, deletes older ones):
```json
{
  "rules": [{
    "rulePriority": 1,
    "selection": { "tagStatus": "tagged", "tagPrefixList": ["sha-"], "countType": "imageCountMoreThan", "countNumber": 10 },
    "action": { "type": "expire" }
  }]
}
```

---

### 11.9 One-Time Cluster Bootstrap Checklist

Before the first `cd.yml` run, these must exist in AWS:

- [ ] EKS cluster created (`eksctl create cluster` or Terraform)
- [ ] EBS CSI driver addon enabled on the cluster
- [ ] OIDC provider registered for the cluster (enables IRSA)
- [ ] NGINX Ingress controller installed (`kubectl apply -f ingress-nginx/deploy/cloud/deploy.yaml`)
- [ ] cert-manager installed and `letsencrypt-prod` ClusterIssuer created (for TLS)
- [ ] ESO installed via Helm (`external-secrets/external-secrets`)
- [ ] `enterprise-doc-qa/prod` secret created in Secrets Manager
- [ ] IAM role for ESO (`enterprise-doc-qa-secrets-role`) created with IRSA trust policy
- [ ] IAM role for GitHub Actions (`github-actions-deploy-role`) created with OIDC trust policy
- [ ] ECR repositories created (`enterprise-doc-qa-api`, `enterprise-doc-qa-ui`)
- [ ] GitHub OIDC identity provider registered in AWS IAM
- [ ] GitHub repo secrets set (`AWS_REGION`, `AWS_ACCOUNT_ID`, `ECR_API_REPO`, `ECR_UI_REPO`, `EKS_CLUSTER_NAME`)
- [ ] `aws-auth` ConfigMap updated to grant deploy role kubectl access
- [ ] `ingress.yaml` updated: replace `your-domain.com` with actual domain and point DNS to Ingress LB hostname
