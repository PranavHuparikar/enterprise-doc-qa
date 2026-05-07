# Interview Notes — Enterprise Document Q&A Agent
## Everything you need to explain this project in an interview

---

## 30-Second Elevator Pitch

"I built a production-grade document Q&A system using RAG and Agentic AI.
You upload PDFs or text files, and an AI agent answers questions about them
with cited sources. The agent uses LangGraph for orchestration, ChromaDB
as the vector store, and runs fully locally with Ollama — zero API cost.
The system is built with proper separation of concerns: a FastAPI backend,
a Streamlit frontend, and a modular pipeline for ingestion, retrieval,
and generation."

---

## Architecture Q&A

### Q: Walk me through the system architecture end to end.

**Answer:**
```
User uploads PDF → FastAPI receives it → IngestionPipeline runs:
  1. DocumentLoader: reads PDF with pypdf, extracts text
  2. DocumentChunker: splits into 512-token chunks with 128 overlap
  3. EmbeddingModel: encodes chunks with all-MiniLM-L6-v2 (384 dims)
  4. VectorStore: upserts embeddings + metadata into ChromaDB

User asks a question → FastAPI receives it → run_agent() called:
  1. LangGraph initializes AgentState with the query
  2. node_call_model: LLM decides to call retrieve_from_documents tool
  3. ToolNode: calls VectorStore.search() → returns top-5 chunks
  4. node_call_model again: LLM synthesizes answer from chunks
  5. node_generate_answer: formats answer + extracts source citations
  6. FastAPI returns: answer, sources, iteration count, timing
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

### Q: Why sentence-transformers/all-MiniLM-L6-v2 for embeddings?

- 80MB model — loads in 2-3 seconds, runs on CPU in 30-50ms per batch
- 384 dimensions — small enough for ChromaDB to be fast, large enough for quality
- Apache 2.0 license — safe for commercial use
- Works fully offline — important for enterprise document systems (data privacy)

For production upgrade path:
- `BAAI/bge-m3`: multilingual, state-of-the-art open source
- `text-embedding-3-small` (OpenAI): best quality, requires API key + cost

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
| Chunk size | 512 tokens | ~350 words, enough context |
| Chunk overlap | 128 tokens | 25% — prevents boundary loss |
| Top-k retrieval | 5 chunks | Balance context vs prompt size |
| Score threshold | 0.3 | Filter irrelevant chunks |
| Max iterations | 5 | Prevent infinite agent loops |
| Embedding dims | 384 | all-MiniLM-L6-v2 |
| LLM temperature | 0.1 | Low = factual, deterministic |
