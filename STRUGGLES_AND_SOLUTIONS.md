# Enterprise Document Q&A Agent — Struggles & Solutions

A record of every significant problem encountered while building this project, what caused it, and how it was solved. Useful for onboarding, debugging similar issues in the future, and understanding *why* the code is structured the way it is.

---

## 1. `ModuleNotFoundError: No module named 'src.core.config'`

### What happened
The server crashed immediately on startup with:
```
ModuleNotFoundError: No module named 'src.core.config'
```

### Why
`src/core/config.py` and `src/core/logger.py` simply did not exist. The other modules (`loader.py`, `embeddings.py`, `vector_store.py`, etc.) all imported from them, but the files had never been created.

### Fix
Read every file that imported from `src.core` to understand what fields and functions were required, then created both files from scratch:
- `config.py` — `Settings` dataclass with all fields, `get_settings()` factory with `@lru_cache`
- `logger.py` — `get_logger(name)` factory that configures stdout handler and log level

### Lesson
When building a modular project, stub out core shared modules first before writing anything that depends on them.

---

## 2. DOCX Files Uploaded But Nothing Was Extracted

### What happened
Users uploaded `.docx` files through the UI. The upload appeared to succeed but zero chunks were stored.

### Why
Three separate places all needed updating and each was independently broken:

1. **`DocumentLoader.SUPPORTED_EXTENSIONS`** in `loader.py` — `.docx` was not in the set, so the loader rejected the file with `ValueError: Unsupported file type`.
2. **Dispatch logic in `loader.load()`** — even after adding to the set, there was no `elif ext == ".docx"` branch, so it fell through to `raise ValueError`.
3. **`st.file_uploader(type=[...])`** in `app.py` — Streamlit's file picker filtered `.docx` from the open dialog, so users couldn't even select DOCX files in the first place.

### Fix
All three locations updated in one pass. Added `_load_docx()` using `python-docx`, extracting paragraphs and tables (as Markdown rows) in document order.

### Lesson
File type support is rarely a single-line change. Always check: validation, dispatch, storage format, and the UI file picker — they're all independent guards.

---

## 3. Ollama LLM Not Responding

### What happened
With `LLM_PROVIDER=ollama` set in `.env`, all queries returned:
```
An error occurred while processing your query. There was no response to my query.
```

### Why
Ollama is a separate process that must be running before the API starts. The `.env` was configured to use Ollama but `ollama serve` was never started. `curl http://localhost:11434` returned connection refused (exit code 7).

### Fix
Two options:
1. Run `ollama serve` in a separate terminal, then `ollama pull llama3.1:8b`
2. Switch to `LLM_PROVIDER=openai` and set `OPENAI_API_KEY` — no local process required

### Lesson
Local LLM providers are processes, not packages. Document the dependency clearly. In Docker, Ollama would need its own container in `docker-compose.yml`.

---

## 4. `ReadTimeout` on `/health` After Adding Pinecone

### What happened
After switching `VECTOR_STORE_TYPE=pinecone` in `.env`, the Streamlit sidebar showed:
```
requests.exceptions.ReadTimeout: HTTPConnectionPool(host='localhost', port=8000):
Read timed out. (read timeout=5)
```
on the `/health` endpoint.

### Why
The `/health` endpoint calls `vector_store.get_stats()`, which calls `_get_index()` in the Pinecone backend. Pinecone's cold connection (first connect after process start) takes 5–15 seconds as it authenticates and fetches index metadata. The Streamlit health check had a hardcoded 5-second timeout — too short for Pinecone's cold start.

The same issue affected `/sources` which also touched Pinecone.

### Fix
Raised `timeout` parameter in Streamlit's `requests.get()` calls:
- `check_api_health()`: 5s → 30s
- `get_sources()`: 5s → 30s

### Lesson
Cold-connection latency for cloud services (Pinecone, S3, external DBs) can easily exceed 5 seconds. HTTP client timeouts should be set based on the *slowest* dependency in the call chain, not optimistically.

---

## 5. `JSONDecodeError` on `SUPPORTED_LANGUAGES` (pydantic-settings v2)

### What happened
After adding multilingual support, the API crashed on startup with:
```
JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```
when `SUPPORTED_LANGUAGES=en,hi,ta,te,...` was in `.env`.

### Why
pydantic-settings v2 treats `list[str]` fields as "complex types" and calls `json.loads()` on their raw string value *before* any `@field_validator` runs. So the plain comma-separated string `en,hi,ta` is passed to `json.loads("en,hi,ta")`, which is not valid JSON, causing a crash.

The obvious fix of adding `@field_validator("supported_languages", mode="before")` doesn't work — the validator never gets called because pydantic-settings v2 intercepts the value at the source level, before field validation.

### Fix
Subclassed `DotEnvSettingsSource` and overrode `decode_complex_value()`:
```python
class _CSVAwareDotEnvSource(DotEnvSettingsSource):
    def decode_complex_value(self, field_name, field_info, value):
        if isinstance(value, str) and not value.strip().startswith(("[", "{")):
            try:
                return super().decode_complex_value(field_name, field_info, value)
            except Exception:
                return [item.strip() for item in value.strip().split(",") if item.strip()]
        return super().decode_complex_value(field_name, field_info, value)
```

This intercepts the value at the right layer — before pydantic processes it — and falls back to comma-splitting when JSON parsing fails. Both `en,hi,ta` and `["en","hi","ta"]` now work.

### Lesson
When pydantic-settings v2 docs say "use `field_validator`", that advice only applies to fields that reach the validator stage. For complex-type fields, the source layer runs first. If the source crashes, no validator ever fires. The fix must happen at the source level.

---

## 6. `TypeError: settings_customise_sources() got unexpected keyword argument 'file_secret_settings'`

### What happened
Immediately after fixing the CSV list issue (Struggle #5), a new crash appeared:
```
TypeError: Settings.settings_customise_sources() got unexpected keyword
argument 'file_secret_settings'
```

### Why
The signature of the `settings_customise_sources()` classmethod had changed between pydantic-settings `2.x` minor versions. In some versions the extra keyword argument is named `secrets_dir`; in others it's `file_secret_settings`. Our method signature captured only the named parameters and rejected the unexpected keyword.

### Fix
Added `**kwargs` to absorb any extra keyword arguments regardless of version:
```python
@classmethod
def settings_customise_sources(cls, settings_cls, init_settings,
                                env_settings, dotenv_settings, **kwargs):
    secret_source = next(iter(kwargs.values()), None)
    sources = (init_settings, env_settings, _CSVAwareDotEnvSource(settings_cls))
    if secret_source is not None:
        sources = sources + (secret_source,)
    return sources
```

### Lesson
When overriding framework methods that pass keyword arguments, always absorb extras with `**kwargs` unless you explicitly want to break on version upgrades. Library internals change between minor versions.

---

## 7. Vision (Tier 4) Never Triggered on Camera-Photo PDFs

### What happened
A PDF named `IMG20231230153146.pdf` — a camera photo of a document converted to PDF by a phone app — failed to ingest:
```
No meaningful chunks extracted from document
```

### Why (layered failure)

**Layer 1 — pypdf**: Extracted nothing. The PDF has no text layer — it's a rasterised image.

**Layer 2 — OCR**: `pdf2image` requires `poppler` to render PDF pages to images on Windows. Without poppler in PATH, `convert_from_path()` raises an error and OCR silently returns `""`.

**Layer 3 — Vision gate**: The original `_page_has_images()` only called `page.get_images()` which returns XObject-registered images. Phone camera PDF converters often embed the photo as an **inline image stream** in the page content (using the `BI`/`EI` PDF operators) rather than as a named XObject. `get_images()` returned `[]` → Vision never fired.

**Layer 4 — Our own optimisation**: An earlier fix had added `vision_text = "" if needs_ocr else ...` to skip Vision on all OCR-triggered pages. This made the camera-photo case even worse: needs_ocr=True (no text), OCR fails (no poppler), Vision skipped by rule. All three tiers: empty.

### Fix (three-part)

1. **Extend image detection**: Added Signal 2 to `_page_has_images()` — checking `page.get_text("dict")` for image blocks of `type=1`. These appear even for inline images.

2. **Force Vision as last resort**: When all tiers (base_text + tables) produce zero text, Vision is called with `force=True`, bypassing the image gate entirely. The page MUST contain visual content if zero text was extracted.

3. **Smart OCR-skip rule**: Instead of always skipping Vision when OCR runs, only skip when OCR produced ≥300 chars (meaning it worked). If OCR produced sparse or zero text, Vision still runs.

### Lesson
"This PDF doesn't have images" and "this PDF's images aren't registered as XObjects" are two very different statements. PyMuPDF's `get_images()` only finds named XObjects. The only truly reliable "does this page have visual content?" test is: did every text extractor return nothing?

---

## 8. Ingested Documents Not Answering Queries (Score Threshold Too High)

### What happened
After successfully ingesting image-based PDFs (fitness certificate, degree cert), queries returned:
```
I don't have information about this in the available documents.
```
despite the documents being in the knowledge base.

### Why
`RETRIEVAL_SCORE_THRESHOLD=0.3` was calibrated for clean typed-text documents. Vision-extracted text has a different semantic profile:
- It starts with a prefix like `[Vision Extract — Page 1]`
- The content is a *description* of the document, not the original prose
- BGE-M3's cosine similarity between a user query ("Is John fit?") and a Vision extract ("FITNESS CERTIFICATE — John Doe is medically fit for service") sits around 0.18–0.25 — below the 0.30 cutoff

All Vision-sourced chunks were being silently discarded by the threshold filter. The retrieval tool returned "No relevant information found" and the agent fell back to web search, which obviously had nothing about a private fitness certificate.

### Discovery
Added a `/debug/search` endpoint that returns raw scores without threshold filtering. A single call to `GET /debug/search?q=fitness+certificate` immediately showed scores of 0.21 with the certificate content in the preview.

### Fix
- Lowered `RETRIEVAL_SCORE_THRESHOLD` from `0.3` to `0.15`
- Added raw-score logging in the retrieval tool: when 0 chunks pass, the actual scores are logged so future debugging is immediate

### Lesson
A score threshold that works well for one content type (clean text) can completely block another (Vision extracts, OCR text, short chunks). Always have a way to inspect raw scores — the `/debug/search` endpoint paid for itself in the first use.

---

## 9. Handwriting Recognition Errors on English Names

### What happened
After successful ingestion of a handwritten fitness certificate, the extracted text contained:
- `huparikar` → stored as `huaprikar` (character transposition)
- `savitribai` → stored as something unrecognisable

Two consequences:
1. The garbled names produced poor embeddings that didn't match user queries with correct spellings
2. The handwritten body of the certificate was not appearing in top-10 retrieval results

### Why
GPT-4o-mini uses language-model prediction to "complete" partially-visible handwritten characters. For common words this works well; for unfamiliar proper nouns, the model probabilistically fills in a plausible-sounding variant based on context — which may not match the actual letters on the page.

This is a fundamental limitation of using a generative LLM for HTR (Handwritten Text Recognition) — it predicts what's likely, not what's literally written.

### What we tried
1. Upgraded Vision model to `gpt-4o` — genuinely better at handwriting
2. Raised render resolution from 2x (144 DPI) to 3x (216 DPI)
3. Added `temperature=0` — forces the model to commit to what it literally sees rather than probabilistically completing words
4. Prompt engineering: explicit instructions to read names character-by-character, mark uncertain characters with `[?]`

### Why it was reverted
These changes were rolled back because they introduced a regression — queries that were previously working stopped working after the changes. The root cause of the regression was not fully isolated before the revert was requested.

### Current state
The system uses `gpt-4o-mini` with the original prompt and 2x zoom. This produces occasional name errors on handwritten proper nouns but doesn't break the broader query pipeline.

### Implemented fix (Phase C)

Rather than a third-party cloud HTR service, the solution was a dedicated Vision path for handwriting within our existing pipeline. Two changes were made:

**1. Handwriting detection.** In `_extract_page()`, after Tier 1–3 extraction, the code checks:
```python
all_empty = not base_text.strip() and not table_md.strip()
possibly_handwritten = (needs_ocr and len(base_text.strip()) < 50 and self._page_has_images(path, page_num))
```
If either condition is true, Vision is called with `handwriting=True`.

**2. Specialised handwriting prompt.** `_call_vision_handwriting_api()` uses a different system prompt from the standard Vision path: it instructs GPT-4o-mini to read character by character, preserve exact names and numbers without probabilistic completion, mark uncertain characters as `[unclear]` rather than guessing, and transcribe form fields with their labels. This reduces the model's tendency to fill in plausible-sounding variants for unfamiliar proper nouns.

The result: pages with minimal OCR text or pure handwriting now get a purpose-built extraction path rather than the general image-description prompt, improving accuracy on structured handwritten documents (medical certificates, delivery forms, sign-off sheets).

### Lesson
GPT-4o Vision is excellent for *understanding* images and *describing* visual content. For strict character-accurate transcription of handwritten text, the same model performs better when the prompt explicitly constrains its behaviour — instructing it to report what it literally sees rather than predicting what is likely.

---

## 10. Settings Changes Causing Query Regressions

### What happened (twice)
On two separate occasions, changes to configuration (`RETRIEVAL_TOP_K`, Vision model, Vision prompt, render resolution, `temperature=0`) that seemed harmless caused the query pipeline to stop returning answers.

### Why
Several interacting factors made this unpredictable:

1. **`@lru_cache` on `get_settings()`**: Configuration is read once and frozen. If `.env` is changed while the server is running, the new values don't take effect until restart. This makes it hard to know which settings are "live."

2. **Ingestion-time vs query-time changes**: Some changes (Vision model, prompt, zoom, temperature) only affect documents ingested *after* the change. Existing stored chunks are unaffected. Changing these settings and then running queries against old chunks produces no observable improvement — the old garbled text is still in the vector store.

3. **Cascading effects**: Raising `RETRIEVAL_TOP_K` from 5 to 10 didn't directly break anything, but it interacted unexpectedly with how results were ranked and displayed.

### Pattern
The system was confirmed working → changes made for handwriting quality → system stopped working → user asked to revert.

### Fix
Reverted to the last confirmed-working state:
- `RETRIEVAL_TOP_K=5`
- `VISION_MODEL=gpt-4o-mini`
- Original Vision prompt
- 2x zoom
- Default temperature

### Lesson
When a system is working, treat it as a baseline. Make one change at a time, test after each change, and keep track of exactly which settings were in effect when things worked. Changes to ingestion-time settings (Vision model, prompt) require re-ingesting documents to test — they are invisible when querying pre-existing chunks.

---

## 11. Surya Model Init Race Condition Under Parallel Processing

### What happened
After adding `ThreadPoolExecutor` for parallel page extraction (Phase C), occasional `AttributeError: 'NoneType' object has no attribute 'eval'` exceptions appeared when Surya's OCR model was used in a parallel context.

### Why
Multiple threads simultaneously entered `_tier3_surya()`. Each thread checked `DocumentLoader._surya_rec_model is None` — all saw `None` because the first thread had not yet finished loading. All threads began loading the model concurrently. Loading Surya involves downloading weights, setting up the model, and moving it to the correct device. A thread that started loading later could see a partially-initialised model assigned to the class variable by an earlier thread.

### Fix
Two guards were added:

1. **`_surya_load_lock`** — a module-level `threading.Lock()`. The entire model loading block runs under `with _surya_load_lock:`. A thread that arrives while another is loading waits until the first thread finishes, then checks the class variable again and skips loading (already done).

2. **`_LOAD_FAILED` sentinel** — a unique `object()` at module level. If loading fails (any exception), the class variable is set to `_LOAD_FAILED` (not `None`). Subsequent calls check `if cls._surya_rec_model is _LOAD_FAILED` and immediately fall back to Tesseract without retrying. This prevents every parallel thread from repeatedly attempting an operation that has already been proven to fail.

### Lesson
Lazy loading of heavy models in a multi-threaded context requires two separate guards: a lock to prevent concurrent initialisation, and a failure sentinel to prevent thundering-herd retries after a failed load. Checking `is None` alone is not thread-safe.

---

## 12. IndicTrans2 `forced_bos_token_id` `KeyError`

### What happened
When running translation via IndicTrans2 on some environments:
```
KeyError: 'eng_Latn'
```
from `tokenizer.lang_code_to_id["eng_Latn"]`.

### Why
`ai4bharat/indictrans2-indic-en-1B` uses a custom tokenizer. The `lang_code_to_id` dict exists in some tokenizer versions but not all — its presence depends on whether the tokenizer was loaded from a local cache or freshly downloaded, and which version of the `transformers` library resolved the remote config. The lookup is needed to set `forced_bos_token_id`, which instructs the model to always produce English output regardless of input language.

### Fix
Primary lookup with fallback:
```python
try:
    bos_id = tokenizer.lang_code_to_id["eng_Latn"]
except (KeyError, AttributeError):
    bos_id = tokenizer.convert_tokens_to_ids("eng_Latn")
```
`convert_tokens_to_ids` is a stable method on all HuggingFace tokenizers and correctly returns the token ID even when `lang_code_to_id` is absent.

### Lesson
When using a non-standard tokenizer from a research model, never assume dict attributes exist. Always wrap lookups with `try/except` and provide a fallback using the standard HuggingFace tokenizer API.

---

## 13. Markdown Tables Split Mid-Row by Text Splitter

### What happened
After ingesting a financial report, a query asking "What was Q3 operating profit?" returned a chunk that began mid-table:
```
| 510 | 19% |
| Q4 | 620 | ...
```
with no header row and no context for which column was which value.

### Why
`RecursiveCharacterTextSplitter` treats tables as regular text. A 7-row table at the end of a 512-character chunk overflows the limit at row 4. The splitter cuts at the nearest separator — in this case, a newline mid-table. The result: two chunks, each containing half a table with no header context in the second chunk.

### Fix
`_protect_atomic_blocks()` in `chunker.py` scans the text before splitting using:
```python
table_pattern = re.compile(r"((?:^\|[^\n]*\|\n?)+)", re.MULTILINE)
text = table_pattern.sub(lambda m: _placeholder(m.group(0)), text)
```
Consecutive `| … |` lines are replaced with a single-line placeholder token (`\x00BLOCK_0\x00`). The splitter sees the placeholder as one token and cannot split it. After splitting, `_restore_atomic_blocks()` replaces the placeholder with the full original table. The same protection is applied to `[Vision Extract …]` and `[Handwriting Extract …]` blocks.

### Lesson
Generic text splitters are unaware of structure. Any block that must be kept atomic — tables, code fences, JSON objects — needs explicit protection before the splitter sees it.

---

## 14. BM25 Score Merging — Normalisation Before Alpha Blend

### What happened
After implementing hybrid search, queries that contained product codes or exact figures returned unexpectedly poor results. Enabling `enable_hybrid_search=True` sometimes made retrieval *worse* than dense-only for these cases.

### Why
BM25 scores are unbounded. For a small corpus they might range from 0 to 3; for a large corpus with long documents, the same query might produce BM25 scores of 0 to 40. Cosine similarity is always `[0, 1]`. When blending with `final = 0.5 × dense + 0.5 × bm25`, a BM25 score of 12 dwarfs a cosine score of 0.7. The result: BM25 dominates the blend with arbitrary weight depending on corpus size, and the `alpha` parameter stops behaving predictably. In some test runs, a chunk with cosine 0.75 (highly relevant by dense) was ranked below a chunk with cosine 0.35 and BM25 3.1 because the raw BM25 score outweighed the dense signal.

### Fix
Normalise BM25 scores before blending. Divide every BM25 score in the result set by the maximum BM25 score in that set:
```python
max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0
normalised = {doc_id: score / max_bm25 for doc_id, score in bm25_scores.items()}
```
After normalisation, the top-scoring BM25 result always receives 1.0 and all others receive a value in `[0, 1]`, making the scale consistent with cosine similarity. The `alpha` parameter now behaves as intended: `alpha=0.5` gives genuinely equal weight to both signals.

### Lesson
When blending scores from two different retrieval systems, always normalise to a common range before applying weights. Unbounded scores (BM25, BM25+, TF-IDF) must be normalised per result set, not globally, because the maximum value changes with each query and corpus.

---

## 15. ChromaDB Metadata Type Constraint

### What happened
After adding section and page number extraction to chunk metadata (`metadata["section"]`, `metadata["page_number"]`), ingestion began failing intermittently with:
```
ValueError: Expected metadata value to be one of (str, int, float, bool),
got None for key 'section'
```
Some documents had pages without a detectable section heading. `metadata["section"]` was set to `None` for those pages. A separate error appeared on a different document:
```
ValueError: Expected metadata value to be a scalar, got list for key 'languages'
```

### Why
ChromaDB's `where` clause and metadata storage impose strict type constraints. Metadata values must be `str`, `int`, `float`, or `bool`. `None` is not allowed — ChromaDB rejects it at upsert time. Python lists are also not allowed as metadata values; they must be serialised to a string first. These constraints exist because ChromaDB uses SQLite for metadata storage and maps directly to SQLite column types.

The `languages` field had been stored as `["en", "hi"]` (a list) from the multilingual detection step. This worked fine in Pinecone, which accepts more flexible metadata, but failed in ChromaDB.

The second category of failures came from metadata filtering: a `where` clause like `{"section": None}` raises an error rather than matching documents where section is absent. This made filtering for "documents without a section" impossible through the standard interface.

### Fix
Two changes were made in `vector_store.py`:

1. **Sanitise metadata before upsert.** A `_sanitise_metadata()` helper converts all values:
   - `None` → `""` (empty string) for string fields, `-1` for integer fields
   - `list` → `json.dumps(list)` (serialise to JSON string)
   - `bool` preserved as-is
   - `int`, `float`, `str` preserved as-is
   Any other type is converted with `str()`.

2. **`_to_chroma_filter()` rejects `None` values.** If the caller passes `{"section": None}` as a filter, the converter skips that key rather than passing it to ChromaDB (which would raise an error). A warning is logged.

The `_to_pinecone_filter()` converter was also updated for consistency, though Pinecone is more permissive and did not fail on the original values.

### Lesson
ChromaDB and Pinecone have different metadata type constraints. Code that targets both backends must sanitise metadata to the most restrictive common subset before upsert. Never assume that metadata values from a document extraction pipeline are already in a form that a vector store will accept — extraction produces arbitrary Python types, and vector stores expect strict scalars.

---

## Summary Table

| # | Problem | Root Cause | Fix |
|---|---|---|---|
| 1 | `ModuleNotFoundError` | Missing `config.py` and `logger.py` | Created both files from scratch |
| 2 | DOCX not ingested | 3 independent locations all needed updating | Fixed loader + dispatch + Streamlit file picker |
| 3 | Ollama not responding | `ollama serve` process not running | Start Ollama or switch to OpenAI |
| 4 | `/health` timeout | Pinecone cold-connect > 5s default timeout | Raised health/sources timeouts to 30s |
| 5 | `JSONDecodeError` on `SUPPORTED_LANGUAGES` | pydantic-settings v2 processes list fields before validators | Subclassed `DotEnvSettingsSource`, overrode `decode_complex_value()` |
| 6 | `TypeError` in `settings_customise_sources` | pydantic-settings keyword arg name changed between minor versions | Added `**kwargs` to absorb any extra keyword args |
| 7 | Camera-photo PDFs produce 0 chunks | Inline images invisible to `get_images()`, OCR needs poppler, our own skip-Vision rule | Extended image detection, added force-Vision last-resort, fixed OCR-skip rule |
| 8 | Queries return "no information" | Score threshold 0.3 filters Vision-extracted chunks (score ~0.18–0.25) | Lowered threshold to 0.15, added `/debug/search` endpoint |
| 9 | Handwritten names mangled | GPT-4o-mini predicts probable names rather than reading exact letters | Dedicated `_call_vision_handwriting_api()` prompt + per-page handwriting routing |
| 10 | Changes broke working queries | `lru_cache` settings freeze, ingestion-time vs query-time change confusion | Reverted to last confirmed-working baseline |
| 11 | Surya model init race condition under parallel page processing | Multiple threads attempted concurrent `load_model()` calls; partial initialisation visible to other threads | `_surya_load_lock` + `_LOAD_FAILED` sentinel; load once, skip cleanly on failure |
| 12 | IndicTrans2 `forced_bos_token_id` lookup failed | `tokenizer.lang_code_to_id["eng_Latn"]` raised `KeyError` on some tokenizer versions | Try primary lookup, fall back to `tokenizer.convert_tokens_to_ids("eng_Latn")` |
| 13 | Tables split mid-row by text splitter | `RecursiveCharacterTextSplitter` has no block-protection concept | Null-byte placeholder tokens in `_protect_atomic_blocks()`; restored after splitting |
| 14 | BM25 score merging — normalisation before alpha blend | Raw BM25 scores are unbounded (0 to ∞) while cosine similarity is `[0, 1]`; blending without normalising overweights BM25 | Normalise BM25 by dividing by max score in result set before blending |
| 15 | ChromaDB metadata type constraint | ChromaDB `where` clauses reject `None` values and lists; extraction pipeline produces arbitrary Python types | Sanitise all metadata to `str`/`int`/`float`/`bool` in `_sanitise_metadata()` before upsert; skip `None` filter keys in `_to_chroma_filter()` |
| 16 | `source` vs `source_name` field mismatch | `RetrievedChunk` dataclass used `.source` but Phase E modules (compressor, CRAG, tools) referenced `.source_name` — runtime `AttributeError` | Renamed field to `source_name` in `RetrievedChunk` dataclass and updated all references in `vector_store.py` |
| 17 | `filter_dict=None` vs `source_filter=None` | Phase D changed the backend `.query()` signature from `source_filter` to `filter_dict` but `main.py` debug endpoint and `tools.py` diagnostic still used old kwarg name | Updated both call sites to `filter_dict=None` |
| 18 | CRAG grading token overrun | Long chunks sent to the grading LLM exceeded context windows for some models | Cap chunk to 800 chars in `crag.py` before sending to grading prompt |
| 19 | Incremental ingestion — `get_existing_ids` not implemented | Both backends needed a new method; ChromaDB's `collection.get(ids=[...], include=[])` returns ids even for non-existent entries | Used `collection.get(ids=chunk_ids, include=[])` which returns only IDs that actually exist in the collection |
| 20 | URL loader — non-HTML content-type error | Some URLs redirect to PDFs or JSON; `html2text` crashes on non-HTML input | Added content-type check before parsing; raise `ValueError` with clear message if not `text/html` |
| 21 | Celery `task_always_eager` for dev mode | Without a broker configured, Celery hangs trying to connect; development environments do not always have Redis | Added `task_always_eager=True` when no broker URL is set — tasks run synchronously in-process, identical to FastAPI BackgroundTasks |
| 22 | Celery `AsyncResult` import without running broker | Importing `AsyncResult` when Celery is in eager mode raises `NotImplementedError` on `.state` | Wrapped Celery state polling in try/except in the status endpoint; falls back to local job dict |
| 23 | Redis `HGETALL` on large vector hash | Loading all embeddings on every semantic cache check is O(n) — fine at <500 entries but degrades at scale | Documented as known limitation; the fix at scale is Redis Vector Search (module) or a separate vector index |
| 24 | BM25 IDF = 0 with 2-document test corpus | `BM25Okapi` IDF = log(N - n + 0.5) − log(n + 0.5); with N=2 and n=1 (term in half the docs), IDF = log(1.5) − log(1.5) = 0; all scores become 0 | Changed all 2-document test corpora to 3+ documents; search terms appear in exactly 1 of 3 docs, giving non-zero IDF |
| 25 | `importlib.reload()` overwrites patched settings | `reload(module)` re-executes module-level code including `settings = get_settings()`, overwriting the mock | Replaced `reload()` in test with a second `with patch("...settings") as ms2:` block creating a fresh `BM25Index()` |
| 26 | `patch("docling.document_converter.X")` raises `ModuleNotFoundError` | `patch()` on dotted paths tries to import the parent module; if not installed, import fails before patching | Mock entire `docling` subtree in `sys.modules`: `"docling"`, `"docling.document_converter"`, `"docling.datamodel"`, `"docling.datamodel.pipeline_options"` |
| 27 | Serial-to-parallel migration broke expected call order in mocks | Initial concern: `ThreadPoolExecutor.map()` might consume `side_effect` list in a different order | Not a real bug: `map()` submits items in input order and returns results in input order; `MagicMock` side_effect lists work correctly; all tests passed without changes |

---

## 24. BM25 IDF = 0 with Two-Document Corpus

### What happened
Tests in `test_bm25_index.py` failed with `assert 0 >= 1` — the result list was empty. The BM25 search was returning no documents even when the query term clearly appeared in one of the two documents.

### Why
`BM25Okapi` computes IDF as:
```
IDF = log(N - n + 0.5) - log(n + 0.5)
```
where N is the total number of documents and n is the number of documents containing the term.

With N=2 and n=1 (term appears in exactly 1 of 2 documents — 50% of the corpus):
```
IDF = log(2 - 1 + 0.5) - log(1 + 0.5) = log(1.5) - log(1.5) = 0
```

All BM25 scores become 0. The `BM25Index` normalisation code divides by the maximum score — when all scores are 0, `max_score = 0`, and the code guards against division by zero by returning empty results.

### Fix
Changed all 2-document test corpora to 3+ documents, and ensured the query terms appear in exactly 1 of 3 documents, giving a non-zero IDF:

```python
# WRONG (IDF=0 with N=2, n=1):
index.add("c1", "The revenue was 4.2 billion dollars last year")
index.add("c2", "The weather is sunny and warm today")

# CORRECT (non-zero IDF with N=3, n=1):
index.add("c1", "The revenue was 4.2 billion dollars last year quarterly report")
index.add("c2", "The weather is sunny and warm today outside")
index.add("c3", "The cooking recipe uses pasta sauce and tomatoes")
```

### Lesson
Never use a 2-document corpus in BM25 tests unless you are specifically testing IDF=0 behaviour. The BM25Okapi formula produces zero scores when a term appears in exactly 50% of the corpus — which happens trivially with 2 documents and any term appearing in one. Use 3+ documents and verify that your search terms are in a minority.

---

## 25. `importlib.reload()` Overwrites Patched Settings

### What happened
A test for `BM25Index` save/load used `importlib.reload()` to simulate loading the index fresh in a second process, while patching the settings to use a temp path:

```python
with patch("src.retrieval.bm25_index.settings") as mock_settings:
    mock_settings.bm25_index_path = pkl_path
    import importlib
    import src.retrieval.bm25_index as bm25_mod
    importlib.reload(bm25_mod)
    idx2 = bm25_mod.BM25Index()
```

The test failed: `BM25Index()` was loading from the wrong path, as if the mock wasn't applied.

### Why
`importlib.reload()` re-executes all module-level code in the target module. This includes the line:
```python
settings = get_settings()  # module level, runs again on reload
```
The `reload()` call overwrites the `bm25_index.settings` name with the real `get_settings()` return value — even though a `patch()` context manager had already patched it. The reload happens *after* the patch, so the patch is overwritten.

The `with patch()` context manager patches the name at `patch()` time. The reload replaces the name. The patch no longer applies.

### Fix
Replaced `importlib.reload()` with a second `with patch()` block that creates a fresh `BM25Index()` instance directly:

```python
# Save with first index
with patch("src.retrieval.bm25_index.settings") as ms1:
    ms1.bm25_index_path = pkl_path
    idx1 = BM25Index()
    idx1.add("source1", "content one")
    # (idx1 auto-saves on add)

# Load in a fresh instance without reload
with patch("src.retrieval.bm25_index.settings") as ms2:
    ms2.bm25_index_path = pkl_path
    idx2 = BM25Index()   # loads from pkl_path on __init__
    assert len(idx2) == 1
```

A fresh `BM25Index()` calls `_load()` in `__init__`, which reads from `settings.bm25_index_path`. The second `with patch()` ensures the settings are correct without involving `reload()` at all.

### Lesson
`importlib.reload()` and `unittest.mock.patch()` interact badly. Reload re-executes module-level variable assignment, overwriting names that `patch()` had already replaced. If you need to test "what happens when this module is freshly loaded?", create a new instance of the class rather than reloading the module. Instance creation (`__init__`) re-runs the same startup logic without touching module-level bindings.

---

## 26. `patch("docling.X")` Raises `ModuleNotFoundError` When Docling Not Installed

### What happened
Three tests in `test_loader_tiers.py` that patched Docling's classes raised:
```
ModuleNotFoundError: No module named 'docling'
```
even though the test used `patch("docling.document_converter.DocumentConverter")`.

### Why
`unittest.mock.patch()` on a dotted name like `"docling.document_converter.DocumentConverter"` has to resolve the name. It does this by importing `docling.document_converter` first and then replacing the `DocumentConverter` attribute. If `docling` is not installed, the import itself fails — before the patch has any chance to be applied.

### Fix
Mock the entire `docling` module subtree in `sys.modules` using `patch.dict("sys.modules", {...})` before any code that imports from `docling` runs:

```python
def _mock_docling_modules(self, converter_mock=None):
    mock_docling = MagicMock()
    mock_dc_mod = MagicMock()
    if converter_mock is not None:
        mock_dc_mod.DocumentConverter = converter_mock
    mock_pipeline = MagicMock()
    mock_pipeline.PdfPipelineOptions = MagicMock()
    mock_pipeline.TesseractCliOcrOptions = MagicMock()
    return {
        "docling": mock_docling,
        "docling.document_converter": mock_dc_mod,
        "docling.datamodel": MagicMock(),
        "docling.datamodel.pipeline_options": mock_pipeline,
    }

# Usage in test:
with patch.dict("sys.modules", self._mock_docling_modules(converter_mock=MockConverter)):
    result = loader._tier0_docling(pdf_path)
```

When `sys.modules` already has an entry for a module name, Python's import machinery returns the cached entry without calling `importlib`. So `import docling` (triggered inside `_tier0_docling`) returns the `MagicMock()` from `sys.modules` — never touching the real `docling` package.

### Lesson
`patch()` requires the module to be importable — it imports it to resolve the name. For optional dependencies that may not be installed, always use `patch.dict("sys.modules", {...})` to inject fake modules before any code that imports them. This is the only reliable way to test code paths that guard with `try: import optional_dep except ImportError: ...` when the optional dep is not installed in the test environment.
