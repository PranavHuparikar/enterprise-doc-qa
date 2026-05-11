"""
app.py — Streamlit frontend for the Enterprise Document Q&A Agent.

Three tabs:
  💬 Chat           — streaming Q&A with Level 1–4 RAG quality indicators
  📊 Report         — structured document reports with PDF export
  🧪 RAGAS Eval     — auto-generate eval dataset + run faithfulness/recall/relevance

Sidebar controls:
  Pipeline Controls — per-request toggles for reranking, cache, query opt, guardrails
  Document Upload   — ingest files (sync or background)
  Knowledge Base    — list ingested sources with delete
  Cache Stats       — live hit rate / miss count
  Stack Info        — active settings
"""

import json
import os
import time
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Enterprise Doc Q&A Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-title   { font-size: 2rem; font-weight: 800; color: #1a1a2e; }
    .subtitle     { color: #555; font-size: 1rem; margin-bottom: 1.5rem; }
    .source-tag   { display: inline-block; background: #e8e8f0; color: #333;
                    padding: 2px 8px; border-radius: 12px; font-size: 0.8rem;
                    margin: 2px; font-family: monospace; }
    .badge-cache  { display: inline-block; background: #fff3cd; color: #856404;
                    padding: 2px 8px; border-radius: 6px; font-size: 0.75rem;
                    font-weight: 600; margin-left: 6px; }
    .badge-high   { display: inline-block; background: #d4edda; color: #155724;
                    padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }
    .badge-medium { display: inline-block; background: #fff3cd; color: #856404;
                    padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }
    .badge-low    { display: inline-block; background: #f8d7da; color: #721c24;
                    padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 600; }
    .faith-good   { color: #28a745; font-weight: 600; }
    .faith-warn   { color: #fd7e14; font-weight: 600; }
    .faith-bad    { color: #dc3545; font-weight: 600; }
    .report-meta  { background: #f8f9fa; border-left: 3px solid #6c757d;
                    padding: 8px 12px; margin: 8px 0; border-radius: 0 4px 4px 0;
                    font-size: 0.85rem; color: #555; }
    .stProgress > div > div { border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────────────────────────

def check_api_health() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=30)
        return r.json() if r.status_code == 200 else None
    except requests.exceptions.ConnectionError:
        return None


def ingest_file(file_bytes: bytes, filename: str) -> dict:
    r = requests.post(
        f"{API_URL}/ingest",
        files={"file": (filename, file_bytes, "application/octet-stream")},
        timeout=600,
    )
    r.raise_for_status()
    return r.json()


def ingest_file_async(file_bytes: bytes, filename: str) -> dict:
    r = requests.post(
        f"{API_URL}/ingest/async",
        files={"file": (filename, file_bytes, "application/octet-stream")},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def poll_ingest_status(job_id: str) -> dict:
    r = requests.get(f"{API_URL}/ingest/status/{job_id}", timeout=10)
    r.raise_for_status()
    return r.json()


def ingest_url(url: str) -> dict:
    r = requests.post(
        f"{API_URL}/ingest/url",
        json={"url": url},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()


def query_agent(query: str, pipeline_opts: dict, session_id: str | None = None) -> dict:
    r = requests.post(
        f"{API_URL}/query",
        json={"query": query, "pipeline": pipeline_opts, "session_id": session_id or None},
        timeout=180,
    )
    r.raise_for_status()
    return r.json()


def query_agent_stream(query: str, pipeline_opts: dict, placeholder, session_id: str | None = None):
    """
    Stream tokens into placeholder. Returns (answer, sources, iterations, metadata).
    metadata dict contains: cache_hit, faithfulness_score, warnings, chunk_scores,
    session_id, query_type.
    """
    accumulated = ""
    sources: list[str] = []
    iterations: int = 0
    metadata: dict = {}

    with requests.post(
        f"{API_URL}/query/stream",
        json={"query": query, "pipeline": pipeline_opts, "session_id": session_id or None},
        stream=True,
        timeout=180,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines():
            if not raw_line:
                continue
            line = raw_line.decode("utf-8")
            if not line.startswith("data: "):
                continue
            try:
                event = json.loads(line[len("data: "):])
            except json.JSONDecodeError:
                continue

            etype = event.get("type")
            if etype == "token":
                accumulated += event.get("content", "")
                placeholder.markdown(accumulated + " ▌")
            elif etype == "sources":
                sources = event.get("sources", [])
                iterations = event.get("iterations", 0)
            elif etype == "metadata":
                metadata = {
                    "cache_hit": event.get("cache_hit", False),
                    "cache_age_minutes": event.get("cache_age_minutes"),
                    "faithfulness_score": event.get("faithfulness_score", -1.0),
                    "warnings": event.get("warnings", []),
                    "chunk_scores": event.get("chunk_scores", []),
                    "session_id": event.get("session_id", ""),
                    "query_type": event.get("query_type", ""),
                }
            elif etype == "done":
                placeholder.markdown(accumulated)
                break
            elif etype == "error":
                placeholder.error(f"Agent error: {event.get('content', 'Unknown error')}")
                return accumulated, sources, iterations, metadata

    return accumulated, sources, iterations, metadata


def get_sources() -> list[str]:
    try:
        r = requests.get(f"{API_URL}/sources", timeout=30)
        return r.json().get("sources", [])
    except Exception:
        return []


def delete_source(source_name: str) -> bool:
    try:
        r = requests.delete(f"{API_URL}/sources/{source_name}", timeout=10)
        return r.status_code == 200
    except Exception:
        return False


def get_cache_stats() -> dict:
    try:
        r = requests.get(f"{API_URL}/cache/stats", timeout=10)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


def clear_cache() -> bool:
    try:
        r = requests.post(f"{API_URL}/cache/clear", timeout=10)
        return r.status_code == 200
    except Exception:
        return False


def generate_report(source: str, report_type: str) -> dict:
    r = requests.post(
        f"{API_URL}/report",
        json={"source": source, "report_type": report_type},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()


def download_report_pdf(source: str, report_type: str) -> bytes:
    r = requests.get(
        f"{API_URL}/report/download",
        params={"source": source, "report_type": report_type},
        timeout=300,
    )
    r.raise_for_status()
    return r.content


def generate_eval_dataset(max_questions: int, max_chunks: int) -> dict:
    r = requests.post(
        f"{API_URL}/eval/generate",
        params={"max_questions": max_questions, "max_chunks": max_chunks},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()


def run_evaluation(max_questions: int) -> dict:
    r = requests.post(
        f"{API_URL}/eval/run",
        params={"max_questions": max_questions},
        timeout=600,
    )
    r.raise_for_status()
    return r.json()


# ── Quality indicator helpers ─────────────────────────────────────────────────

def _confidence_badge(chunk_scores: list[dict]) -> str:
    """Level 1: confidence badge based on top chunk score."""
    if not chunk_scores:
        return '<span class="badge-low">⚠ Low Confidence</span>'
    top = max(
        (c.get("final_score") or c.get("bi_score") or 0.0) for c in chunk_scores
    )
    if top >= 0.5:
        return '<span class="badge-high">✓ High Confidence</span>'
    elif top >= 0.3:
        return '<span class="badge-medium">~ Medium Confidence</span>'
    return '<span class="badge-low">⚠ Low Confidence</span>'


def _faithfulness_html(score: float, threshold: float) -> str:
    """Level 2: faithfulness score label."""
    if score < 0:
        return ""
    pct = int(score * 100)
    if score >= threshold:
        cls = "faith-good"
        icon = "✓"
    elif score >= threshold * 0.75:
        cls = "faith-warn"
        icon = "~"
    else:
        cls = "faith-bad"
        icon = "⚠"
    return f'<span class="{cls}">{icon} Faithfulness: {pct}%</span>'


# ── Session state ─────────────────────────────────────────────────────────────

defaults = {
    "chat_history": [],
    "streaming_mode": True,
    "report_result": None,
    "report_params": {},
    "eval_dataset": None,
    "eval_results": None,
    "bg_jobs": {},          # job_id → {filename, status, chunks_stored}
    "session_id": None,     # persists across turns for conversational memory
    # Pipeline controls
    "pipe_reranking": True,
    "pipe_reranker_type": "cross_encoder",
    "pipe_cache": True,
    "pipe_query_opt": False,
    "pipe_query_strategy": "adaptive",
    "pipe_guardrails": True,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _get_pipeline_opts() -> dict:
    return {
        "enable_reranking": st.session_state.pipe_reranking,
        "reranker_type": st.session_state.pipe_reranker_type,
        "enable_cache": st.session_state.pipe_cache,
        "enable_query_optimization": st.session_state.pipe_query_opt,
        "query_strategy": st.session_state.pipe_query_strategy,
        "enable_guardrails": st.session_state.pipe_guardrails,
        "enable_contextual_compression": st.session_state.get("pipe_compression", False),
    }


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🤖 Doc Q&A Agent")
    st.markdown("*RAG + Agentic AI — LangGraph*")
    st.divider()

    # ── API health ────────────────────────────────────────────────────────────
    health = check_api_health()
    if health:
        st.success("✅ API Connected")
        st.caption(f"Version: {health.get('version', 'N/A')}")
        st.caption(f"Chunks in DB: {health.get('vector_store_chunks', 0)}")
        st.caption(f"Backend: {health.get('vector_store_backend', '?')}")
    else:
        st.error("❌ API Offline")
        st.info("Start:\n```\nuvicorn src.api.main:app --reload\n```")

    st.divider()

    # ── Pipeline controls ─────────────────────────────────────────────────────
    st.markdown("### 🔧 Pipeline Controls")
    st.caption("These override .env defaults per-request. No restart needed.")

    # Streaming
    st.session_state.streaming_mode = st.toggle(
        "Streaming responses",
        value=st.session_state.streaming_mode,
        help="ON → tokens stream word-by-word via /query/stream. OFF → full answer at once.",
    )

    st.markdown("**Retrieval**")

    # Reranking
    st.session_state.pipe_reranking = st.toggle(
        "Cross-encoder reranking",
        value=st.session_state.pipe_reranking,
        help=(
            "Retrieve top-20 with bi-encoder, rerank with cross-encoder to top-5.\n"
            "Improves precision by ~15% at cost of ~100ms extra latency."
        ),
    )
    if st.session_state.pipe_reranking:
        st.session_state.pipe_reranker_type = st.selectbox(
            "Reranker type",
            options=["cross_encoder", "llm"],
            index=0 if st.session_state.pipe_reranker_type == "cross_encoder" else 1,
            format_func=lambda x: {
                "cross_encoder": "Cross-Encoder (local, free, fast)",
                "llm": "LLM Reranker (GPT-4 quality, costs tokens)",
            }[x],
            help=(
                "Cross-Encoder: ms-marco-MiniLM-L6, ~25MB local model, 50-200ms.\n"
                "LLM Reranker: GPT-4o-mini scoring per chunk, higher accuracy, higher cost."
            ),
        )

    st.markdown("**Query Optimization**")
    st.session_state.pipe_query_opt = st.toggle(
        "Query optimization",
        value=st.session_state.pipe_query_opt,
        help=(
            "Transform the query before retrieval to improve recall.\n"
            "Adds 1-2s latency but can find chunks missed by the raw query."
        ),
    )
    if st.session_state.pipe_query_opt:
        st.session_state.pipe_query_strategy = st.selectbox(
            "Strategy",
            options=["adaptive", "hyde", "multi_query", "decompose"],
            format_func=lambda x: {
                "adaptive": "Adaptive (auto-selects best strategy)",
                "hyde": "HyDE (hypothetical document embedding)",
                "multi_query": "Multi-Query (N rephrasings, merge)",
                "decompose": "Decompose (split into sub-questions)",
            }[x],
            help=(
                "Adaptive: classify query → apply best strategy.\n"
                "HyDE: generate hypothetical answer, embed it — great for complex questions.\n"
                "Multi-Query: paraphrase 3×, merge results — best for recall.\n"
                "Decompose: break into atomic sub-questions — best for multi-hop queries."
            ),
        )

    st.session_state.pipe_compression = st.toggle(
        "Contextual compression",
        value=st.session_state.get("pipe_compression", False),
        help=(
            "After retrieval, use LLM to extract only the relevant excerpt from each chunk.\n"
            "Reduces context noise at the cost of ~200ms extra latency."
        ),
    )

    st.markdown("**Safety & Cache**")
    st.session_state.pipe_guardrails = st.toggle(
        "Guardrails",
        value=st.session_state.pipe_guardrails,
        help="Input: prompt injection detection. Output: PII redaction (email, phone, Aadhaar, PAN).",
    )
    st.session_state.pipe_cache = st.toggle(
        "Semantic cache",
        value=st.session_state.pipe_cache,
        help=(
            "Two-tier cache: exact hash (O(1)) + semantic similarity (cosine ≥ 0.92).\n"
            "Cache hits return in <10ms instead of 5-30s."
        ),
    )

    st.divider()

    # ── Document upload ───────────────────────────────────────────────────────
    st.markdown("### 📄 Upload Documents")
    st.caption("Supported: PDF, TXT, MD, DOCX — all 11 Indian languages")
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )

    ingest_mode = st.radio(
        "Ingestion mode",
        options=["sync", "background"],
        format_func=lambda x: "Synchronous (wait)" if x == "sync" else "Background (non-blocking)",
        horizontal=True,
        help=(
            "Sync: blocks until done — use for small files.\n"
            "Background: returns immediately, poll status — use for large PDFs."
        ),
    )

    if uploaded_files and st.button("📥 Ingest", type="primary"):
        for uf in uploaded_files:
            file_bytes = uf.read()
            if ingest_mode == "sync":
                with st.spinner(f"Ingesting {uf.name}…"):
                    try:
                        result = ingest_file(file_bytes, uf.name)
                        if result["success"]:
                            st.success(f"✅ {uf.name} — {result['chunks_stored']} chunks")
                        else:
                            st.error(f"❌ {uf.name}: {result.get('error', 'Unknown')}")
                    except Exception as e:
                        st.error(f"❌ {uf.name}: {e}")
            else:
                try:
                    job = ingest_file_async(file_bytes, uf.name)
                    st.session_state.bg_jobs[job["job_id"]] = {
                        "filename": uf.name,
                        "status": "pending",
                    }
                    st.info(f"⏳ {uf.name} queued (job {job['job_id']})")
                except Exception as e:
                    st.error(f"❌ {uf.name}: {e}")

    # ── URL ingestion ─────────────────────────────────────────────────────────
    st.markdown("**Or ingest from URL:**")
    url_input = st.text_input(
        "Web page URL",
        placeholder="https://example.com/article",
        label_visibility="collapsed",
    )
    if url_input and st.button("🌐 Ingest URL", type="secondary"):
        with st.spinner(f"Fetching {url_input[:60]}…"):
            try:
                result = ingest_url(url_input)
                if result["success"]:
                    st.success(f"✅ {result['file_name']} — {result['chunks_stored']} chunks")
                else:
                    st.error(f"❌ {result.get('error', 'Unknown error')}")
            except requests.exceptions.HTTPError as e:
                detail = ""
                try:
                    detail = e.response.json().get("detail", "")
                except Exception:
                    pass
                st.error(f"❌ {detail or e}")
            except Exception as e:
                st.error(f"❌ {e}")

    # Background job status — auto-polls while jobs are in flight
    if st.session_state.bg_jobs:
        st.markdown("**Background jobs:**")
        completed_jobs = []
        still_running = False
        for job_id, job_info in list(st.session_state.bg_jobs.items()):
            try:
                status_data = poll_ingest_status(job_id)
                status = status_data.get("status", "unknown")
                fname = job_info["filename"]
                if status == "done":
                    chunks = status_data.get("chunks_stored", 0)
                    st.success(f"✅ {fname}: {chunks} chunks stored")
                    completed_jobs.append(job_id)
                elif status == "failed":
                    st.error(f"❌ {fname}: {status_data.get('error', 'failed')}")
                    completed_jobs.append(job_id)
                elif status == "running":
                    elapsed = status_data.get("elapsed_seconds", 0)
                    st.info(f"⚙️ {fname}: processing… ({elapsed:.0f}s)")
                    still_running = True
                else:
                    st.caption(f"⏳ {fname}: pending")
                    still_running = True
            except Exception:
                pass
        for jid in completed_jobs:
            del st.session_state.bg_jobs[jid]
        # Keep polling until all jobs finish
        if still_running:
            time.sleep(2)
            st.rerun()

    st.divider()

    # ── Knowledge base ────────────────────────────────────────────────────────
    st.markdown("### 📚 Knowledge Base")
    sources = get_sources()
    if sources:
        for src in sources:
            col_src, col_del = st.columns([4, 1])
            with col_src:
                st.markdown(f"`{src}`")
            with col_del:
                if st.button("🗑", key=f"del_{src}", help=f"Delete {src}"):
                    if delete_source(src):
                        st.success(f"Deleted {src}")
                        st.rerun()
    else:
        st.caption("No documents ingested yet.")

    st.divider()

    # ── Cache stats ───────────────────────────────────────────────────────────
    if st.session_state.pipe_cache:
        st.markdown("### ⚡ Cache Stats")
        cache_stats = get_cache_stats()
        if cache_stats:
            hit_rate = cache_stats.get("hit_rate", 0)
            st.metric("Hit Rate", f"{hit_rate:.0%}")
            cols = st.columns(3)
            with cols[0]:
                st.caption(f"Exact: {cache_stats.get('exact_hits', 0)}")
            with cols[1]:
                st.caption(f"Semantic: {cache_stats.get('semantic_hits', 0)}")
            with cols[2]:
                st.caption(f"Miss: {cache_stats.get('misses', 0)}")
        if st.button("🗑️ Clear Cache", type="secondary"):
            if clear_cache():
                st.success("Cache cleared")
        st.divider()

    # ── Stack info ────────────────────────────────────────────────────────────
    st.markdown("### ⚙️ Stack")
    backend_label = health.get("vector_store_backend", "?") if health else "?"
    st.caption(f"LLM: GPT-4o-mini")
    st.caption(f"Vector DB: {backend_label}")
    st.caption("Embeddings: BAAI/bge-m3 (multilingual)")
    st.caption("Agent: LangGraph")
    reranker_label = f"CrossEncoder ({st.session_state.pipe_reranker_type})" if st.session_state.pipe_reranking else "Off"
    st.caption(f"Reranker: {reranker_label}")


# ── Main area ─────────────────────────────────────────────────────────────────

st.markdown('<div class="main-title">🔍 Enterprise Document Q&A</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Ask questions in any language. '
    'Powered by RAG + Agentic AI + Cross-Encoder Reranking.</div>',
    unsafe_allow_html=True,
)

# ── Three tabs ────────────────────────────────────────────────────────────────

tab_chat, tab_report, tab_eval = st.tabs(["💬 Chat", "📊 Report Generator", "🧪 RAGAS Eval"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — CHAT
# ═══════════════════════════════════════════════════════════════════════════════

FAITHFULNESS_THRESHOLD = 0.6  # mirror config default

with tab_chat:

    # Replay chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                # Metadata row
                meta = msg.get("meta", {})
                cols = st.columns(5)
                with cols[0]:
                    st.caption(f"⏱️ {msg.get('time_ms', 0):.0f}ms")
                with cols[1]:
                    st.caption(f"🔄 {msg.get('iterations', 0)} iter")
                with cols[2]:
                    mode = "streaming" if msg.get("streamed") else "standard"
                    st.caption(f"📡 {mode}")
                with cols[3]:
                    if meta.get("cache_hit"):
                        age = meta.get("cache_age_minutes", 0)
                        st.caption(f"⚡ Cache ({age:.0f}m ago)")
                    else:
                        st.caption("🔍 Fresh")
                with cols[4]:
                    faith = meta.get("faithfulness_score", -1.0)
                    if faith >= 0:
                        st.caption(f"🎯 Faith: {faith:.0%}")

                # Level 1 + 2 badges
                chunk_scores = meta.get("chunk_scores", [])
                faith = meta.get("faithfulness_score", -1.0)
                badge_html = _confidence_badge(chunk_scores)
                faith_html = _faithfulness_html(faith, FAITHFULNESS_THRESHOLD)
                if badge_html or faith_html:
                    st.markdown(
                        badge_html + ("&nbsp;&nbsp;" if faith_html else "") + faith_html,
                        unsafe_allow_html=True,
                    )

                # Warnings
                for w in meta.get("warnings", []):
                    st.warning(f"⚠ {w}")

                # Sources
                if msg.get("sources"):
                    st.markdown("**Sources:**")
                    for src in msg["sources"]:
                        st.markdown(f'<span class="source-tag">📄 {src}</span>', unsafe_allow_html=True)

                # Level 4 — per-chunk scores
                if chunk_scores and st.toggle(
                    "Show chunk scores", key=f"cs_{msg.get('ts', id(msg))}", value=False
                ):
                    st.markdown("**Retrieval scores (Level 4):**")
                    for cs in chunk_scores:
                        final = cs.get("final_score") or cs.get("bi_score") or 0.0
                        cross = cs.get("cross_score")
                        bi = cs.get("bi_score", 0.0)
                        label = (
                            f"📄 {cs['source']} | bi={bi:.2f}"
                            + (f" → cross={cross:.2f}" if cross is not None else "")
                            + f" → final={final:.2f}"
                        )
                        st.progress(min(1.0, max(0.0, final)), text=label)

    # Query input
    if query := st.chat_input("Ask a question about your documents…"):
        if not health:
            st.error("API is not running. Please start the backend first.")
        elif not sources:
            st.warning("No documents ingested yet. Upload documents in the sidebar.")
        else:
            with st.chat_message("user"):
                st.markdown(query)
            st.session_state.chat_history.append({"role": "user", "content": query})

            pipeline_opts = _get_pipeline_opts()
            ts = int(time.time())

            with st.chat_message("assistant"):
                start = time.time()
                meta_out: dict = {}

                if st.session_state.streaming_mode:
                    token_placeholder = st.empty()
                    try:
                        answer, resp_sources, iterations, meta_out = query_agent_stream(
                            query, pipeline_opts, token_placeholder,
                            session_id=st.session_state.session_id,
                        )
                        elapsed_ms = (time.time() - start) * 1000
                        streamed = True
                        # Persist session_id for follow-up questions
                        if meta_out.get("session_id"):
                            st.session_state.session_id = meta_out["session_id"]
                    except requests.exceptions.Timeout:
                        st.error("Request timed out.")
                        st.stop()
                    except Exception as e:
                        st.error(f"Streaming error: {e}")
                        st.stop()
                else:
                    with st.spinner("🤔 Thinking…"):
                        try:
                            result = query_agent(
                                query, pipeline_opts,
                                session_id=st.session_state.session_id,
                            )
                            elapsed_ms = (time.time() - start) * 1000
                            answer = result["answer"]
                            resp_sources = result.get("sources", [])
                            iterations = result.get("iterations", 0)
                            streamed = False
                            meta_out = {
                                "cache_hit": result.get("cache_hit", False),
                                "cache_age_minutes": result.get("cache_age_minutes"),
                                "faithfulness_score": result.get("faithfulness_score", -1.0),
                                "warnings": result.get("warnings", []),
                                "chunk_scores": result.get("chunk_scores", []),
                                "session_id": result.get("session_id", ""),
                                "query_type": result.get("query_type", ""),
                            }
                            # Persist session_id for follow-up questions
                            if result.get("session_id"):
                                st.session_state.session_id = result["session_id"]
                            st.markdown(answer)
                        except requests.exceptions.Timeout:
                            st.error("Request timed out.")
                            st.stop()
                        except Exception as e:
                            st.error(f"Error: {e}")
                            st.stop()

                # ── Level 1: confidence + Level 2: faithfulness ───────────────
                chunk_scores = meta_out.get("chunk_scores", [])
                faith = meta_out.get("faithfulness_score", -1.0)
                badge_html = _confidence_badge(chunk_scores)
                faith_html = _faithfulness_html(faith, FAITHFULNESS_THRESHOLD)
                st.markdown(
                    badge_html + ("&nbsp;&nbsp;" if faith_html else "") + faith_html,
                    unsafe_allow_html=True,
                )

                # Faithfulness warning
                if 0 <= faith < FAITHFULNESS_THRESHOLD:
                    st.warning(
                        f"⚠ Faithfulness score ({faith:.0%}) is below threshold "
                        f"({FAITHFULNESS_THRESHOLD:.0%}). The answer may not be fully "
                        "supported by retrieved document context."
                    )

                # Guardrail warnings
                for w in meta_out.get("warnings", []):
                    st.warning(f"⚠ Guardrail: {w}")

                # Cache hit badge + query type badge
                badge_row = ""
                if meta_out.get("cache_hit"):
                    age = meta_out.get("cache_age_minutes", 0)
                    badge_row += f'<span class="badge-cache">⚡ Cache Hit ({age:.0f}m ago)</span>&nbsp;'
                qtype = meta_out.get("query_type", "")
                if qtype:
                    badge_row += (
                        f'<span style="display:inline-block;background:#e8e8f0;color:#333;'
                        f'padding:2px 8px;border-radius:6px;font-size:0.75rem;font-weight:600;">'
                        f'🏷 {qtype}</span>'
                    )
                if badge_row:
                    st.markdown(badge_row, unsafe_allow_html=True)

                # Metadata row
                cols = st.columns(5)
                with cols[0]:
                    st.caption(f"⏱️ {elapsed_ms:.0f}ms")
                with cols[1]:
                    st.caption(f"🔄 {iterations} iter")
                with cols[2]:
                    st.caption(f"📄 {len(resp_sources)} sources")
                with cols[3]:
                    mode_str = "stream" if streamed else "sync"
                    st.caption(f"📡 {mode_str}")
                with cols[4]:
                    if faith >= 0:
                        st.caption(f"🎯 {faith:.0%}")

                # Sources
                if resp_sources:
                    st.markdown("**Sources:**")
                    for src in resp_sources:
                        st.markdown(f'<span class="source-tag">📄 {src}</span>', unsafe_allow_html=True)

                # ── Level 4: per-chunk scores ──────────────────────────────────
                if chunk_scores:
                    with st.expander(f"📊 Chunk scores ({len(chunk_scores)} chunks)"):
                        for cs in chunk_scores:
                            final = cs.get("final_score") or cs.get("bi_score") or 0.0
                            cross = cs.get("cross_score")
                            bi = cs.get("bi_score", 0.0)
                            label = (
                                f"📄 **{cs['source']}** | bi={bi:.2f}"
                                + (f" → cross={cross:.2f}" if cross is not None else "")
                                + f" → **final={final:.2f}**"
                            )
                            st.progress(min(1.0, max(0.0, final)), text=label)
                            preview = cs.get("content_preview", "")
                            if preview:
                                st.caption(f"_{preview[:120]}…_")

            # Persist to history
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer,
                "sources": resp_sources,
                "time_ms": elapsed_ms,
                "iterations": iterations,
                "streamed": streamed,
                "ts": ts,
                "meta": meta_out,
            })

    # Clear chat
    if st.session_state.chat_history:
        col_clear, col_sid = st.columns([2, 3])
        with col_clear:
            if st.button("🗑️ Clear Chat", type="secondary"):
                st.session_state.chat_history = []
                st.session_state.session_id = None  # start fresh conversation
                st.rerun()
        with col_sid:
            if st.session_state.session_id:
                sid_short = st.session_state.session_id[:8]
                st.caption(f"🔗 Session: `{sid_short}…`")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — REPORT GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

with tab_report:
    st.markdown("### 📊 Generate Document Report")
    st.markdown(
        "Generate a structured report from an ingested document. "
        "Uses the **full document** (all chunks) unlike chat which uses top-k retrieval."
    )

    if not health:
        st.error("API is not running.")
    elif not sources:
        st.info("No documents ingested yet. Upload documents in the sidebar first.")
    else:
        col_left, col_right = st.columns([3, 2])
        with col_left:
            selected_source = st.selectbox(
                "📄 Select Document",
                options=sources,
            )
        with col_right:
            report_type = st.selectbox(
                "📋 Report Type",
                options=["financial", "summary", "general"],
                format_func=lambda x: {
                    "financial": "💰 Financial Analysis",
                    "summary": "📝 Executive Summary",
                    "general": "📄 General Report",
                }[x],
            )

        st.markdown("---")

        if st.button("🚀 Generate Report", type="primary", use_container_width=True):
            with st.spinner(f"Generating {report_type} report… (30–90s)"):
                try:
                    start = time.time()
                    result = generate_report(selected_source, report_type)
                    elapsed_ms = (time.time() - start) * 1000
                    st.session_state.report_result = result
                    st.session_state.report_params = {
                        "source": selected_source,
                        "report_type": report_type,
                    }
                    st.success(f"✅ Report generated in {elapsed_ms:.0f}ms")
                except requests.exceptions.Timeout:
                    st.error("Request timed out. Try with a smaller document.")
                except requests.exceptions.HTTPError as e:
                    detail = ""
                    try:
                        detail = e.response.json().get("detail", "")
                    except Exception:
                        pass
                    st.error(f"Report failed: {detail or e}")
                except Exception as e:
                    st.error(f"Error: {e}")

        if st.session_state.report_result:
            result = st.session_state.report_result
            params = st.session_state.report_params

            meta_cols = st.columns(4)
            with meta_cols[0]:
                st.metric("Chunks Used", result.get("chunks_used", 0))
            with meta_cols[1]:
                sections = result.get("sections_found", [])
                st.metric("Sections Found", len(sections) if isinstance(sections, list) else sections)
            with meta_cols[2]:
                st.metric("Language", result.get("language_detected", "en"))
            with meta_cols[3]:
                st.metric("Time", f"{result.get('processing_time_ms', 0):.0f}ms")

            st.markdown("---")
            with st.expander("📄 Report Content", expanded=True):
                st.markdown(result.get("report", "No report content."))

            st.markdown("---")
            st.markdown("#### 📥 Download Report")
            if st.button("📄 Download PDF", type="secondary"):
                with st.spinner("Building PDF…"):
                    try:
                        pdf_bytes = download_report_pdf(params["source"], params["report_type"])
                        safe_name = params["source"].replace(" ", "_").replace("/", "_")
                        st.download_button(
                            label="💾 Save PDF",
                            data=pdf_bytes,
                            file_name=f"{params['report_type']}_report_{safe_name}.pdf",
                            mime="application/pdf",
                        )
                    except Exception as e:
                        st.error(f"PDF download failed: {e}")

            if st.button("🗑️ Clear Report", type="secondary"):
                st.session_state.report_result = None
                st.session_state.report_params = {}
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — RAGAS EVALUATION (Level 3)
# ═══════════════════════════════════════════════════════════════════════════════

with tab_eval:
    st.markdown("### 🧪 RAGAS Evaluation")
    st.markdown(
        "Auto-generate a ground-truth Q&A dataset from ingested documents, "
        "then measure three key RAG quality metrics."
    )

    # Metric explanations
    with st.expander("📖 What do these metrics mean?", expanded=False):
        st.markdown("""
| Metric | What it measures | Good score |
|--------|-----------------|------------|
| **Faithfulness** | Is the answer grounded in retrieved context? (no hallucination) | ≥ 0.80 |
| **Answer Relevance** | Does the answer actually address the question? | ≥ 0.75 |
| **Context Recall** | Did retrieval find the right document chunks? | ≥ 0.70 |
| **Overall** | Weighted average (0.4×faith + 0.3×rel + 0.3×recall) | ≥ 0.75 |

*Scores are computed by GPT-4o-mini acting as an LLM judge (RAGAS framework).*

**Interview note:** Cite these metrics when explaining your RAG improvements.
"After adding cross-encoder reranking, context recall improved from 0.62 to 0.79."
        """)

    if not health:
        st.error("API is not running.")
    elif not sources:
        st.info("No documents ingested yet. Upload documents first.")
    else:
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("#### Step 1: Generate Dataset")
            n_questions = st.slider(
                "Questions to generate", min_value=3, max_value=20, value=5,
                help="More questions = more representative eval but takes longer."
            )
            n_chunks = st.slider(
                "Document chunks to sample", min_value=2, max_value=10, value=5,
                help="Chunks sampled from vector store as basis for Q&A generation."
            )

            if st.button("🔄 Generate Eval Dataset", type="primary"):
                with st.spinner(f"Generating {n_questions} Q&A pairs…"):
                    try:
                        gen_result = generate_eval_dataset(n_questions, n_chunks)
                        st.session_state.eval_dataset = gen_result.get("dataset", [])
                        st.success(f"✅ Generated {len(st.session_state.eval_dataset)} Q&A pairs")
                    except requests.exceptions.Timeout:
                        st.error("Dataset generation timed out.")
                    except Exception as e:
                        st.error(f"Error: {e}")

        with col_b:
            st.markdown("#### Step 2: Run Evaluation")
            n_eval = st.slider(
                "Questions to evaluate", min_value=2, max_value=10, value=3,
                help="Each question runs a full RAG pipeline — budget ~30s per question."
            )

            dataset_ready = bool(st.session_state.eval_dataset)
            if st.button(
                "▶ Run Evaluation",
                type="primary",
                disabled=not dataset_ready,
                help="Generate dataset first." if not dataset_ready else "",
            ):
                with st.spinner(f"Evaluating {n_eval} questions… (~{n_eval * 25}s)"):
                    try:
                        eval_result = run_evaluation(n_eval)
                        st.session_state.eval_results = eval_result
                        st.success(f"✅ Evaluated {eval_result.get('samples_evaluated', 0)} samples")
                    except requests.exceptions.Timeout:
                        st.error("Evaluation timed out. Try fewer questions.")
                    except Exception as e:
                        st.error(f"Evaluation failed: {e}")

        st.markdown("---")

        # Dataset preview
        if st.session_state.eval_dataset:
            with st.expander(f"📋 Generated Dataset ({len(st.session_state.eval_dataset)} pairs)", expanded=False):
                for i, item in enumerate(st.session_state.eval_dataset, 1):
                    st.markdown(f"**Q{i}:** {item['question']}")
                    st.caption(f"**A:** {item['ground_truth_answer'][:200]}")
                    st.markdown("---")

        # Evaluation results
        if st.session_state.eval_results:
            ev = st.session_state.eval_results
            agg = ev.get("aggregate", {})

            st.markdown("#### 📊 Results")

            # Aggregate metrics
            agg_cols = st.columns(4)
            metrics = [
                ("Faithfulness", agg.get("faithfulness", 0), 0.80),
                ("Answer Relevance", agg.get("answer_relevance", 0), 0.75),
                ("Context Recall", agg.get("context_recall", 0), 0.70),
                ("Overall Score", agg.get("overall_score", 0), 0.75),
            ]
            for col, (name, score, threshold) in zip(agg_cols, metrics):
                with col:
                    delta_str = "✓ Good" if score >= threshold else "⚠ Below target"
                    st.metric(name, f"{score:.2f}", delta=delta_str)

            st.markdown("---")

            # Score bars
            for name, score, threshold in metrics:
                color = "normal" if score >= threshold else "inverse"
                st.progress(
                    min(1.0, score),
                    text=f"{name}: {score:.2f} (target ≥ {threshold})",
                )

            st.markdown("---")

            # Per-sample table
            per_sample = ev.get("per_sample", [])
            if per_sample:
                with st.expander(f"🔍 Per-sample results ({len(per_sample)} questions)"):
                    for i, sample in enumerate(per_sample, 1):
                        st.markdown(f"**Q{i}:** {sample['question']}")
                        sample_cols = st.columns(4)
                        for col, (metric, key) in zip(sample_cols, [
                            ("Faith", "faithfulness"),
                            ("Relevance", "answer_relevance"),
                            ("Recall", "context_recall"),
                            ("Overall", "overall"),
                        ]):
                            with col:
                                val = sample.get(key, 0)
                                st.metric(metric, f"{val:.2f}")
                        st.markdown("---")

            # Export results
            if st.button("📥 Export Results (JSON)"):
                st.download_button(
                    label="💾 Download eval_results.json",
                    data=json.dumps(st.session_state.eval_results, indent=2),
                    file_name="ragas_eval_results.json",
                    mime="application/json",
                )
