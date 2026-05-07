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

### Known limitation and future fix
For production-grade handwriting recognition, the correct approach is a specialised HTR service:
- **Google Cloud Vision API** (Document AI) — state-of-the-art handwriting OCR
- **Azure Document Intelligence** — strong on structured forms and certificates
- **AWS Textract** — good for mixed print + handwritten documents

These are dedicated OCR systems trained specifically on handwriting recognition, not generative LLMs being asked to read handwriting as a secondary skill. Integration would replace `_tier3_ocr()` and `_tier4_vision()` with a single cloud OCR call.

### Lesson
GPT-4o Vision is excellent for *understanding* images and *describing* visual content. It is mediocre at strict character-accurate transcription of handwritten proper nouns. Use generative Vision for comprehension; use specialised OCR for strict transcription.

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
| 9 | Handwritten names mangled | GPT-4o-mini predicts probable names rather than reading exact letters | Partial improvements reverted; known limitation |
| 10 | Changes broke working queries | `lru_cache` settings freeze, ingestion-time vs query-time change confusion | Reverted to last confirmed-working baseline |
