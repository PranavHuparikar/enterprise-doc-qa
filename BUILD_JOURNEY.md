# Build Journey — Enterprise Document Q&A Agent

This document tells the full story of building this system: what was decided, why, what broke, and what changed. It is written in the order things actually happened, not the order that makes the most sense in hindsight.

---

## The Problem

The starting requirement was simple: build a system that lets enterprise users ask questions about their internal documents — PDFs, Word files, scanned certificates, annual reports — and get accurate, cited answers.

Simple on the surface. The complexity was in the documents. Enterprise documents are not clean academic papers:

- Annual reports with multi-column tables that break naive parsers
- Scanned HR certificates where the text is an image, not selectable text
- Hindi and Tamil documents from Indian offices
- Handwritten medical fitness certificates from doctors
- Photos of documents taken on mobile phones and saved as PDFs

The second requirement was that the system had to be production-quality — containerised, deployable, auditable, and explainable to a client.

---

## Phase 1: Getting Something Working

### Choosing the Stack

The first decision was the LLM framework. The two obvious choices were LangChain's `AgentExecutor` and LangGraph.

I picked LangGraph for one specific reason: the loop is visible. With `AgentExecutor`, the agent loop is internal — you can call it, wait, and get back an answer. There is no way to inspect what the agent decided between iterations without adding custom callbacks. LangGraph models the agent as a directed graph of named nodes. You can add a `print(state)` to any node, add an `interrupt_before=['generate_answer']` to pause for human review, and enforce a max-iteration limit with a plain `if` statement in the routing function.

The max-iteration limit turned out to be critical. Without it, a confused agent (receiving no tool results, for example) loops until OpenAI's API limit is hit. With `if state['iterations'] >= agent_max_iterations: return 'generate_answer'`, the agent is guaranteed to terminate. This was not academic — during early testing, a malformed query caused the agent to call `retrieve_from_documents` six times in a row with the same arguments before I added the limit.

For the vector store, the decision was between Pinecone and ChromaDB. ChromaDB is local, free, and has no setup. Pinecone is managed, handles ANN search at scale, and has a free tier. I used both: ChromaDB as the local fallback and Pinecone as the production target. The abstraction lives in `src/retrieval/vector_store.py` — the `VECTOR_STORE_TYPE` env var switches between them without code changes.

For embeddings, I chose `BAAI/bge-m3`. The core reason was multilingual support: BGE-M3 handles 100+ languages including all 11 Indian scripts in a single model. The alternative (OpenAI `text-embedding-3-large`) would have cost $0.00013 per query and required an API call on every ingestion and every search. BGE-M3 runs locally — zero ongoing cost.

The tradeoff: BGE-M3 is 570MB and takes 15–20 seconds to load into memory. That startup time later caused a significant problem in Kubernetes.

---

### Building the Extraction Pipeline

The first version of the PDF loader used only `pypdf`. It worked for digital PDFs — those produced by Word, Acrobat, or a proper scan-to-PDF workflow. It failed in two specific ways:

**Tables:** `pypdf` concatenates text in stream order. A three-column financial table becomes a flat sequence of numbers with no indication of which cell they came from. The answer to "What was revenue in Q3?" would be "the numbers are 124 381 96 512 203" — technically correct, useless in practice.

**Scanned pages:** Pages where the content is a raster image produce zero text from `pypdf`. The page exists in the PDF but is visually empty to a text extractor.

So the extraction became a tiered pipeline. Each tier adds coverage for a failure mode:

**Tier 0 — Docling (added later, see Phase 2):** IBM's 2024 document parsing library. Unified parser that handles structure, tables, OCR, and layout in one call.

**Tier 1 — pypdf:** Fast digital text extraction. Works on 80% of pages.

**Tier 2 — pdfplumber:** Table extraction only. `pdfplumber` uses character-level geometry to reconstruct table cells — it knows where each character is on the page and can group them into rows and columns. The output is a Markdown table. This runs after Tier 1 for every page, appending table content to whatever text Tier 1 found.

**Tier 3 — pytesseract OCR:** For pages where Tier 1 produces either too few characters or too high a fraction of non-ASCII (which happens when `pypdf` decodes a custom font encoding incorrectly). OCR renders the page at 300 DPI and runs Tesseract on the image. 300 DPI because Tesseract's accuracy drops significantly below 200 DPI.

**Tier 4 — GPT-4o Vision:** For pages that contain embedded images, charts, or where all previous tiers produced nothing. Vision is the last resort. It sees the page as a rendered image and describes everything it finds. It also handles handwriting — Tesseract struggles with handwriting below a certain quality threshold, but Vision handles it well.

The decision to use Vision for handwriting was pragmatic: handwritten doctor's certificates, delivery confirmations, and approval signatures appear frequently in enterprise HR and logistics documents. Without Vision, these pages produce zero searchable content.

---

### Translation Before Chunking

The first approach to multilingual support was: detect the document language, store it in metadata, translate at query time. This turned out to be wrong.

The problem is chunk boundaries. If you chunk a Hindi document first, a chunk might end mid-sentence. When you later translate that chunk fragment to English, the result is incoherent — the English has no natural sentence ending. The LLM then uses this fragment as context and produces a confused or incomplete answer.

The fix: translate the entire document to English before chunking. Then chunk the English text. Chunk boundaries always fall on English sentence boundaries. The original language is stored in metadata for reference, but the vector store only contains English text.

`deep-translator` was chosen over OpenAI translation because it is free, uses Google Translate's backend, and requires no API key. The limitation is a 5,000-character per-request cap. The solution was to split on paragraph boundaries (not arbitrary character positions) and translate each batch separately.

---

### The Chunking Decision

Chunk size of 512 tokens with 128-token overlap. The overlap prevents a concept split at a chunk boundary from being lost — both the chunk ending before the split and the chunk starting after it contain the bridging text.

`RecursiveCharacterTextSplitter` with separators in order: `["\n\n", "\n", ". ", " ", ""]`. It tries to split at paragraph boundaries first, then sentence boundaries, then word boundaries, then character boundaries. This means chunks end at natural language boundaries as often as possible.

---

## The First Real Problem: Score Threshold

After getting ingestion and querying working, the first real bug appeared during manual testing.

A doctor's handwritten fitness certificate was uploaded. Ingestion reported `chunks_stored: 6`. But a query asking "Is the employee medically fit?" returned "I don't have information about this in the available documents."

The debugging process: I added a `/debug/search` endpoint that bypasses the score threshold and returns raw similarity scores. Running it against the fitness certificate query showed the Vision-extracted chunks scoring 0.18–0.25. The threshold was set to 0.30.

The root cause: GPT-4o Vision outputs natural language descriptions ("The page shows a medical certificate dated..."). When embedded and compared to a natural-language query, these descriptions score lower than typed document text does. Vision descriptions embed with a different statistical distribution than the query.

The fix: lower the threshold to 0.15 and add `extractor` metadata to every chunk so the distribution can be monitored per tier. The immediate lesson: never set a score threshold without first measuring your actual content's score distribution. The threshold I had set (0.30) was from documentation examples based on clean English text — not Vision-described handwritten certificates.

---

## The Agent Graph in Detail

The graph has four nodes:

1. `call_model`: The LLM decides whether to call a tool or generate a final answer. It binds the two tools (`retrieve_from_documents`, `search_web`) and invokes the LLM with the full message history.

2. `tools`: LangGraph's built-in `ToolNode` executes any tool calls the LLM requested. The results are added to the message history as tool result messages.

3. Back to `call_model`: After tool execution, control returns to the LLM. The LLM sees the tool results in the conversation history and decides whether to call another tool or synthesise an answer.

4. `generate_answer`: Extracts the final answer from the last LLM message and parses source citations from tool results in the message history.

The `route_after_model` conditional edge decides what happens after each LLM call: if the response contains tool calls, go to `tools`. If not, go to `generate_answer`. If the iteration counter has reached the max, force `generate_answer` regardless.

The max-iteration safety check belongs in the routing function, not in a node. Nodes should do work; edges should make decisions. This is the key design principle of LangGraph.

---

## Phase 2: Systematic Improvement

At this point the system worked but the numbers were not good. Running a manual evaluation against a set of known documents showed:

- Faithfulness: 0.61 (too many answers contained claims not backed by retrieved chunks)
- Answer Relevance: 0.74 (decent but not great)
- Context Recall: 0.58 (retrieval was missing relevant chunks in roughly 42% of cases)

Phase 2 was a targeted improvement sprint. Each improvement was aimed at one specific metric.

---

### Improvement 1: Cross-Encoder Reranking

The low context recall (0.58) meant the bi-encoder was retrieving the right chunks but not necessarily ranking them first. The top-5 returned to the LLM often missed the most relevant chunk, which ranked 8th or 12th in the initial retrieval.

The fix: two-stage retrieval. The bi-encoder retrieves 20 candidates (fast, O(log n) ANN search). A cross-encoder then reranks those 20 to produce the final top 5.

The difference between the two: a bi-encoder embeds the query and document independently, then compares the embeddings. It never sees the relationship between query and document during encoding. A cross-encoder takes the (query, document) pair as a single input — the model has full attention over both simultaneously. This gives much better ranking precision, but O(n) complexity, which is why it cannot be used for the full index.

The blended score formula: `final_score = 0.3 × bi_encoder_score + 0.7 × cross_encoder_score`. The 0.7 weight reflects that the cross-encoder is more accurate, while the 0.3 preserves some signal from the bi-encoder's ANN retrieval.

After adding reranking:
- Context Recall: 0.58 → 0.71 (+22%)
- Faithfulness: 0.61 → 0.79 (+30%) — a downstream effect of better retrieval

The faithfulness improvement without directly touching faithfulness logic confirmed the hypothesis: the LLM was hallucinating partly because the chunks it received did not contain the answer. Giving it better chunks reduced the gap it had to fill with generated content.

---

### Improvement 2: Semantic Caching

After observing query patterns across a test deployment, a pattern emerged: the same questions were being asked repeatedly. "What is the revenue?" "What are the key findings?" "Is the employee fit for duty?" — slight variations of the same core question.

Exact-match caching (Redis by key) would handle verbatim repeats but miss paraphrases. A query "What was total revenue?" and "What is the revenue?" are semantically identical but string-different.

The solution was a two-tier semantic cache:

**Tier 1 — Exact hash lookup:** SHA-256 hash of the query string. O(1) lookup, under 1 microsecond. Handles verbatim repeats.

**Tier 2 — Semantic similarity search:** Embed the query, compare cosine similarity against all cached query embeddings. At threshold 0.92, paraphrases match. ~5ms for 500 cached entries.

The 0.92 threshold was chosen empirically. At 0.95, too many semantically similar questions missed. At 0.85, unrelated questions occasionally matched (different questions about the same topic that need different answers).

After one week of use in testing, the cache hit rate stabilised at 34%. This means 34% of all queries returned in under 10ms and cost nothing in OpenAI API calls.

---

### Improvement 3: Input and Output Guardrails

Two categories:

**Input (prompt injection detection):** 11 regex patterns check for known injection attempts before the query reaches the LLM. "Ignore previous instructions", "you are now", "forget everything", "act as if", "your new identity is" — these are blocked with a 400 response. The list was built from common prompt injection attack patterns documented in OWASP LLM Top 10.

**Output (PII redaction):** Before returning an LLM response to the user, the output guardrails scan for: email addresses, Indian phone numbers (10 digits starting with 6-9), Aadhaar numbers (12 digits with optional spaces), PAN cards (alphanumeric format), credit card numbers, and US SSNs. Matches are replaced with `[REDACTED]`.

Why output redaction matters: retrieved document chunks might contain PII embedded in financial reports or HR documents. The LLM may include that PII in the answer without the user explicitly asking for it. Redacting at the output layer handles this regardless of what the retrieved chunks contained.

---

### Improvement 4: Faithfulness Scoring

Faithfulness scoring uses LLM-as-judge: after generating the main answer, a second prompt asks GPT-4o-mini to rate how grounded the answer is in the retrieved context (0.0 to 1.0). The system prompt is explicit: "Give a score of 1.0 only if every factual claim is directly supported by the provided context."

Scores below 0.6 trigger a user-visible warning in the UI: "Low faithfulness — please verify against source document." Scores below 0.4 flag the answer as a possible hallucination.

The additional cost is approximately $0.00008 per query (small second LLM call). The value: every answer in production has a logged faithfulness score. If average faithfulness drops below 0.65 in a 24-hour window, it signals either a change in document quality, a stale cache serving outdated answers, or a regression in the retrieval pipeline.

---

### Improvement 5: Query Optimization

For complex multi-part questions, the simple embedding of the raw query sometimes fails to retrieve the right chunks. Three strategies were added:

**HyDE (Hypothetical Document Embeddings):** Generate a hypothetical answer to the query, then embed and search for that answer rather than the query. The logic is that the answer vocabulary is closer to the document vocabulary than the question vocabulary is. "What was Q3 revenue?" → hypothetical answer: "Q3 revenue was $124 million, up 18% year-on-year" → search for this document-like text.

**Multi-query retrieval:** Generate 3 phrasings of the query, retrieve for each independently, then deduplicate and merge results by relevance score. Catches cases where one phrasing aligns better with the document's vocabulary than the user's original wording.

**Decomposition:** Break a compound question into sub-questions, retrieve for each separately, and synthesise the collected context. "Compare revenue and headcount growth in Q3 vs Q4" becomes two retrieval passes.

---

### Improvement 6: Docling Integration

A specific failure mode that only surfaced with annual reports: complex multi-column tables. `pypdf` produces a stream of numbers with no column structure. `pdfplumber` handles simple tables but struggles with merged cells, rotated headers, and multi-page table spans common in financial reports.

Docling (IBM, 2024) uses a layout model trained on 80,000 document pages. It understands document structure — section headers, footnotes, table boundaries, figure regions — and outputs proper Markdown with reconstructed table structure. A table that `pypdf` produced as an unstructured number stream became a properly delimited Markdown table with column headers.

Docling became Tier 0 in the extraction pipeline. If it produces at least 200 characters, the per-page tiered pipeline is skipped entirely. If Docling is not installed or fails, the original pipeline runs unchanged. This graceful degradation means the system works even without Docling installed, which matters for lightweight deployments.

---

## The Production Layer

After the core pipeline was working and evaluated, the focus shifted to making it deployable as a production system.

---

### Authentication and Rate Limiting

The first deployment question: how do you prevent unauthorised access without adding OAuth infrastructure?

The answer for an enterprise client deployment: API key authentication. `X-API-Key` header on every request. `hmac.compare_digest` for comparison — constant-time, prevents timing attacks where an attacker measures response time to guess the key character by character.

Rate limiting with `slowapi`: 60 requests/minute for general endpoints, 10/minute for expensive ones (ingestion, evaluation, report generation). The rate limit key is the API key when auth is enabled, the client IP when auth is disabled. This means in development (empty `API_KEY`), the system is open but IP-limited — prevents accidental runaway loops.

Three endpoints stay open without auth: `/health` (Kubernetes probes need this), `/docs` (Swagger UI), `/openapi.json` (schema endpoint). Everything else requires auth.

---

### The Circuit Breaker

The tenacity retry decorator handles transient failures within a single request. But what happens when OpenAI is down for 10 minutes? Every incoming request retries 4 times with exponential backoff, holding connections for 30+ seconds each. The pod becomes saturated with waiting requests.

A circuit breaker solves this at the request level: after 5 consecutive failures, the circuit opens. For the next 60 seconds, all new requests fail immediately with `503 Service Unavailable` rather than waiting 30+ seconds to fail. After 60 seconds, one request is let through to test recovery (HALF_OPEN state). If it succeeds, the circuit closes and normal operation resumes.

The two mechanisms are complementary: tenacity handles transient flakiness within a request, the circuit breaker handles sustained outages across requests.

---

### Audit Logging

Every query in production is logged to SQLite (WAL mode for concurrent writes) with:
- SHA-256 hash of the query — not the plaintext query (privacy)
- First 8 characters of the API key — enough to identify the client, not enough to reconstruct the full key
- Latency in milliseconds
- Faithfulness score
- Cache hit flag
- Number of retrieved chunks
- Error message (if any)

The conscious decision not to store raw query text: enterprise queries often contain patient names, account numbers, employee IDs. Storing these in a log creates unnecessary PII retention risk. The hash allows pattern analysis (same query = same hash, so repeat query rate is measurable) without the privacy exposure.

---

### The Kubernetes Problems

The first Kubernetes deployment revealed two issues that did not appear in Docker Compose local development.

**Problem 1: The BGE-M3 restart loop.**

The pod started, the liveness probe fired 10 seconds later, the probe returned an unhealthy response because BGE-M3 takes 15–20 seconds to load, Kubernetes killed the pod and restarted it. The pod never stabilised.

The fix required understanding the difference between `livenessProbe` and `startupProbe`. The `startupProbe` runs during startup and prevents the `livenessProbe` from firing until startup succeeds. With `failureThreshold: 18` and `periodSeconds: 5`, the startup probe gives the pod 90 seconds to become healthy before the liveness probe takes over.

Additionally, the `/health` endpoint was changed to actively probe the embedding model: it tries to embed a short test string and reports `status: "degraded"` if this fails. This means the readiness probe only passes when the model is actually loaded and ready to serve — not just when the process is alive.

**Problem 2: In-memory job store losing state on pod restart.**

Background ingestion jobs were tracked in a `dict` in memory. When a pod restarted (during a rolling update, OOMKill, or regular K8s node maintenance), the dict reset. Jobs in progress showed as 404.

The pragmatic fix: TTL cleanup for old jobs, `started_at` timestamps, and a user-facing message ("Job may have been lost — please re-upload") after 10 minutes with no status update. The proper fix for production is Redis — all pods share the same job registry. The interface was designed to make this migration easy: the job operations go through a function boundary, so replacing the `dict` with Redis calls is a contained change.

---

### CI/CD Pipeline

Four GitHub Actions jobs:

**Lint:** `ruff check` and `ruff format --check`. Enforces consistent style without manual review.

**Test:** `pytest` with coverage reporting. The key design decision here: the test environment uses `all-MiniLM-L6-v2` instead of BGE-M3 (configured via environment variable) and mocks all external dependencies (OpenAI, Pinecone). This keeps the test run under 5 minutes and costs nothing. Tests validate that the code logic is correct, not that OpenAI returns good answers.

**Docker build:** Validates that the Dockerfile builds successfully. Runs only on the main branch to save CI time.

**Security scan:** `bandit` scans the Python source for common security issues — hardcoded secrets, use of `exec`, insecure hash functions.

---

### The Tesseract Language Pack Problem

During testing of the multilingual pipeline with a Hindi document on a fresh deployment, OCR was producing empty strings or garbage characters.

Root cause: the Dockerfile installed Tesseract but only the default English language pack. `pytesseract` silently ignores unknown language codes and falls back to English-only OCR, which misreads Devanagari script as garbage. There was no error — the silent fallback masked the problem completely.

Fix: explicit `apt-get install tesseract-ocr-hin tesseract-ocr-tam tesseract-ocr-tel ...` for each supported language in the Dockerfile. Added validation on startup: if a language code is in `SUPPORTED_LANGUAGES` but the `.traineddata` file is not present in the Tesseract data directory, log a warning.

The lesson: Tesseract's silent fallback is dangerous. Always test ingestion with actual multilingual documents, not synthetic English text, before considering a multilingual deployment complete.

---

### Pydantic-Settings and CSV Lists

The `.env` file contained:

```
SUPPORTED_LANGUAGES=en,hi,ta,te,kn,mr,bn,gu,pa,ur,ml
```

On startup with pydantic-settings v2, this crashed with a `JSONDecodeError`. The reason: pydantic-settings v2 changed the handling of `list[str]` fields. It now calls `json.loads()` on the value before any validators run. `"en,hi,ta"` is not valid JSON.

The fix required subclassing `EnvSettingsSource` and overriding `decode_complex_value()` to attempt JSON parsing first, then fall back to comma-splitting if JSON parsing raises `ValueError`. The subclass is registered in `model_config` as a custom settings source.

This was the most frustrating bug in the project because it had nothing to do with the feature being built — it was a framework migration issue from pydantic-settings v1 to v2 that changed list field handling without a clear error message.

---

## Document Versioning

The requirement was: when a document is updated and re-ingested, know which chunks are from the old version and which are from the new version. Without this, stale chunks from the previous document version remain in the vector store alongside new chunks.

The approach: SHA-256 hash of each chunk's content, computed in `DocumentChunk.__post_init__`. The first 8 hex characters become `doc_version` (human-readable identifier in logs). The full 64-character hash is stored as `content_hash` in chunk metadata.

Two chunks with identical text have identical hashes — useful for deduplication. A chunk with updated text has a different hash — useful for detecting version changes. The hash is computed from the content, not from a timestamp or filename, so it is stable across re-ingestions of the same unchanged document.

---

## AWS Production Deployment

When the Kubernetes manifests and CI pipeline were in place, three things were still absent before the system could actually run on AWS: secrets wired to AWS Secrets Manager, a CD pipeline that pushes images and applies manifests, and explicit EKS-compatible storage classes on the PersistentVolumeClaims. All three were completed as files only — no AWS account or cluster is needed to write them.

---

### The Three Missing Pieces

**1. External Secrets Operator (ESO) config.** The `k8s/secret.yaml` file was a template with placeholder values and a comment saying "use ESO." That comment needed to become actual Kubernetes resources. Three resources were added to `k8s/external-secret.yaml`:

- A **ServiceAccount** annotated with an IAM role ARN. EKS's Pod Identity Webhook intercepts pod creation, detects the annotation, and injects temporary STS credentials — the pod never touches an AWS access key.
- A **SecretStore** that tells ESO to use AWS Secrets Manager in `us-east-1`, authenticating via the ServiceAccount above.
- An **ExternalSecret** that maps three JSON keys from a single AWS Secrets Manager secret (`enterprise-doc-qa/prod`) into the K8s Secret that the pods already reference. `refreshInterval: 1h` means ESO re-reads from Secrets Manager every hour — if a key is rotated, pods pick it up without a redeploy.

The `creationPolicy: Owner` field makes the K8s Secret owned by the ExternalSecret resource. Deleting the ExternalSecret also deletes the K8s Secret — no orphaned credentials left behind.

The AWS secret itself is created once, by hand, before the first deploy:
```bash
aws secretsmanager create-secret \
  --name enterprise-doc-qa/prod \
  --region us-east-1 \
  --secret-string '{
    "OPENAI_API_KEY":   "sk-...",
    "PINECONE_API_KEY": "pcsk_...",
    "API_KEY":          "..."
  }'
```

After that, secret rotation is entirely in AWS. The K8s layer never stores a plaintext value.

**2. CD pipeline.** The existing `ci.yml` ran lint, tests, and a Docker build check — but it stopped there. It never pushed an image anywhere or touched a cluster. A new `cd.yml` workflow was added with twelve steps:

- **OIDC authentication to AWS.** The job requests a short-lived token from GitHub's OIDC provider. AWS STS validates it against a registered identity provider and issues temporary credentials for the deploy IAM role. `permissions: id-token: write` in the job grants access to GitHub's token endpoint. No `AWS_ACCESS_KEY_ID` or `AWS_SECRET_ACCESS_KEY` secrets exist in the repo.

- **ECR login and dual-tag push.** Both the API and UI images are built and pushed with two tags: the exact `github.sha` (immutable, used for this deploy) and `latest` (mutable, for reference). Using the SHA tag means rollbacks are deterministic — `kubectl set image` to a previous SHA is enough.

- **Manifest patching.** `deployment.yaml` stores placeholder image names (`enterprise-doc-qa-api:latest`). Before `kubectl apply`, `sed` replaces them with the full ECR URI and SHA tag. The patch is in-memory on the CI runner — committed manifests stay as templates.

- **Apply order.** ConfigMap and ExternalSecret are applied before the Deployment. If a pod starts before its Secret exists, it fails immediately with `CreateContainerConfigError`. Applying ESO resources first gives ESO time to create or update the K8s Secret before new pods try to mount it.

- **Rollout wait.** `kubectl rollout status --timeout=300s` blocks until all new API pods pass their readiness probes. The 300s budget covers BGE-M3's first-pull download (~45s), model load (~20s), and the 90s startupProbe window. If rollout stalls for any reason — bad image, OOM, failed probe — the command exits non-zero and the CI job fails, alerting the team before bad pods serve traffic.

- **Smoke test.** After the rollout wait, a 15-second pause lets the AWS load balancer route traffic to new pods. Then `curl` hits `/health` on the Ingress hostname and asserts `"status": "healthy"` in the JSON response. This catches the class of bug where pods pass K8s probes but the application is degraded — for example, the embedding model failed to load, or Pinecone is unreachable.

- **Manual approval gate.** `environment: production` in the job declaration requires a human approval in GitHub Environments settings before the deploy runs. This prevents accidental pushes from immediately affecting production.

**3. gp3 storage class.** The two PersistentVolumeClaims in `deployment.yaml` had no `storageClassName`. On an EKS cluster without a custom default, this provisions `gp2` volumes. `gp3` was added explicitly because it is 20% cheaper ($0.08 vs $0.10/GB/month) and provides 3,000 IOPS baseline regardless of volume size — `gp2` only gives 100 IOPS at our 5Gi size. The `gp3` StorageClass requires the EBS CSI driver, which is the default on EKS 1.23 and later.

---

### How OIDC Authentication Works End-to-End

This is worth explaining in full because it replaces the most common mistake in CI/CD setups — storing long-lived AWS access keys as GitHub secrets.

1. When the CD workflow starts, GitHub's OIDC endpoint at `token.actions.githubusercontent.com` issues a short-lived JWT. The JWT contains claims: the repo name, branch, workflow name, and `github.sha`.

2. The `aws-actions/configure-aws-credentials` action presents this JWT to AWS STS with a request to assume the deploy role.

3. AWS STS validates the JWT against the registered OIDC provider (created once in IAM). The role's trust policy checks that the `sub` claim matches the expected repo and branch (`repo:ORG/REPO:ref:refs/heads/main`). If it matches, STS returns temporary credentials (access key + secret + session token) that expire in 1 hour.

4. The rest of the workflow runs with those temporary credentials. They are scoped to the deploy role's permissions — ECR push and EKS describe. Nothing else.

5. No credential appears anywhere in the GitHub repository or its secrets. If the repo is compromised, there are no long-lived keys to steal.

---

### What the Full AWS Service Map Looks Like

When deployed, the system uses the following AWS services:

| Service | Role |
|---|---|
| **EKS** | Kubernetes cluster hosting API pods, UI pod, HPA, Ingress |
| **ECR** | Private container registry for API and UI images |
| **Secrets Manager** | Stores `OPENAI_API_KEY`, `PINECONE_API_KEY`, `API_KEY` |
| **IAM (IRSA)** | Grants ESO permission to read from Secrets Manager via pod identity |
| **IAM (OIDC)** | Grants GitHub Actions permission to push to ECR and deploy to EKS |
| **EBS (gp3)** | Persistent volumes for uploads (20Gi) and audit/registry data (5Gi) |
| **ALB / NLB** | Load balancer provisioned by the NGINX Ingress controller |
| **CloudWatch** | Log destination when `awslogs` Docker log driver is configured |

Pinecone is not an AWS service but its index is hosted on AWS `us-east-1`, which means the API pod and Pinecone are in the same region — minimising vector search latency.

---

### Rollback Procedure

If a deploy produces a bad health check or the smoke test fails:

```bash
# Find the previous good SHA from the GitHub Actions run history, then:
kubectl set image deployment/enterprise-doc-qa-api \
  api=123456789.dkr.ecr.us-east-1.amazonaws.com/enterprise-doc-qa-api:PREVIOUS_SHA

kubectl rollout status deployment/enterprise-doc-qa-api --timeout=300s
```

Because every image is tagged with the exact `github.sha` and pushed to ECR, any previous build is available as long as ECR lifecycle policies haven't expired it. A typical ECR lifecycle policy keeps the last 10 images — enough to roll back through several deploys.

---

## Phase A: Quick-Win Loader Improvements

Four targeted fixes applied to `loader.py` without architectural changes:

**1. Docling added to requirements and configured with a Tesseract backend.**
The original Docling integration called the converter with default settings, which uses EasyOCR for its internal OCR pass. EasyOCR supports fewer Indian languages and is slower than Tesseract on CPU. Replacing it with `TesseractCliOcrOptions` and the same 11 language packs used by the standalone Tier 3 pass means Docling's built-in OCR uses the same quality language models as the rest of the pipeline.

**2. `MAX_VISION_PAGES` cap.**
There was no limit on how many Vision API calls could be made for a single document. A 200-page scanned annual report could generate 200 GPT-4o calls. The `max_vision_pages: int = 20` setting was added to `config.py` (configurable via `MAX_VISION_PAGES` env var). Once the counter reaches the cap, Vision is skipped for the remainder of the document.

**3. Language detection sampling fixed.**
The original `_detect_language()` was passing the full document text to `langdetect`. For long documents this was slow and also misled `langdetect` on multilingual documents where the dominant section happened to be in one script. The fix: sample the first 2,000 characters, which are representative of the document language without performance cost.

**4. DOCX embedded images via Vision.**
`python-docx` extracts paragraph and table text but ignores embedded images. Diagrams, charts, and scanned inserts in DOCX files were silently dropped. Two new methods were added: `_extract_docx_images()` iterates `doc_obj.part.rels` and finds `ImagePart` objects, and `_describe_image_bytes()` sends raw image bytes to the Vision API and returns a description.

---

## Phase B: Indian Language Stack Upgrade

Three targeted improvements to language detection and translation:

**Surya OCR as Tier 3 primary.**
Tesseract is accurate on printed text but struggles with Indian scripts in documents with complex fonts or low-quality scans. Surya OCR uses a transformer-based architecture trained specifically on multilingual text recognition. It is loaded lazily with `_surya_load_lock` — a module-level `threading.Lock()` — to prevent concurrent initialisation when parallel page processing is active. The `_LOAD_FAILED` sentinel (a unique `object()`) prevents retrying a failed load: once set, all subsequent calls skip directly to the Tesseract fallback without attempting to import Surya again. If Surya is not installed or its internal API changes, the broad `except ImportError` and `except Exception` handlers in `_tier3_surya()` fall back to Tesseract cleanly.

**Unicode script detection replacing IndicLID.**
The original plan was to use `IndicLID` for Indian language identification. The challenge: IndicLID's public API has changed across versions, making it fragile as a dependency. The alternative — Unicode script range detection — is more reliable and has zero dependencies. Each Indian script occupies a unique, non-overlapping Unicode block (Devanagari: 0x0900–0x097F, Tamil: 0x0B80–0x0BFF, Telugu: 0x0C00–0x0C7F, etc.). `_detect_indic_script()` counts characters in each block and returns the language code for the dominant block if it exceeds a 5% threshold. For mixed documents — an annual report with English body text but a Hindi title — the 5% threshold correctly identifies the dominant script without misclassifying the minority language. `langdetect` is used as a fallback for Latin-script text where the Unicode approach doesn't apply.

**IndicTrans2 as primary translator.**
`deep-translator` (Google Translate) was the only translation backend. It works well for short texts and common language pairs but is not optimised for Indian-language pairs. `IndicTrans2` (`ai4bharat/indictrans2-indic-en-1B`) is a 1.2GB HuggingFace model trained specifically on Indic-to-English translation. It uses FLORES-200 language codes (`hin_Deva`, `tam_Taml`, etc.) and requires `forced_bos_token_id` to force English output. The model is loaded lazily with `_indictrans2_load_lock` and the same `_LOAD_FAILED` sentinel pattern as Surya. Long documents are split at paragraph boundaries and translated in batches of 5 paragraphs. If IndicTrans2 is not installed or fails, `_translate_google()` (the old path) is called instead — the API is unchanged from the caller's perspective.

---

## Phase C: Production-Grade Extraction

Four architectural improvements to the extraction pipeline:

**Parallel page processing.**
Each page in a PDF was previously extracted sequentially in a loop. For a 20-page document, this means all tiers run one after another. The fix: `ThreadPoolExecutor(max_workers=min(4, page_count))` submits all pages concurrently. The Vision counter (`_vision_pages_used`) is protected by `_vision_lock`. The Surya and IndicTrans2 model loading is protected by their respective locks. Results are collected into a dict indexed by page number, then sorted into order after `as_completed()`. The speedup for image-heavy PDFs (which wait on the Vision API call per page) is especially significant — concurrent waits instead of sequential.

**Multi-page table stitching.**
A table that starts on page 4 and ends on page 5 is extracted as two fragments — the first ending at the page boundary, the second starting fresh. When the splitter later sees these fragments, it may split them further or embed them as independent chunks, breaking row-column relationships. `_stitch_tables()` runs after all pages are assembled: it scans the assembled `page_texts` list and identifies consecutive entries where both end/start with a line matching `^\|.*\|$` (a Markdown table row) with no separator between them. Those entries are merged into one table block before chunking.

**Handwriting routing.**
The original Vision path used the same prompt regardless of whether the page contained printed text with images or pure handwriting. The new routing logic in `_extract_page()` checks `all_empty = not base_text.strip() and not table_md.strip()` and `possibly_handwritten = (needs_ocr and len(base_text.strip()) < 50 and self._page_has_images(path, page_num))`. If either condition is true, Vision is called with `handwriting=True`, which routes to `_call_vision_handwriting_api()` — a specialised prompt that instructs the model to read character by character, preserve exact names and numbers, and mark illegible portions as `[unclear]` rather than guessing. The standard Vision prompt continues to be used for pages with images but sufficient OCR text.

**Atomic-block chunking in `chunker.py`.**
`RecursiveCharacterTextSplitter` has no concept of "do not split this block". A Markdown table in a 1,200-character chunk might be split at row 3 of 7, destroying the row-column relationship of the last 4 rows. The fix: before calling `split_text()`, `_protect_atomic_blocks()` scans for consecutive `| … |` lines (Markdown tables) and `[Vision Extract …]` / `[Handwriting Extract …]` blocks from `loader.py`. Each block is replaced with a null-byte placeholder token (`\x00BLOCK_0\x00`, etc.). Null bytes never appear in real document text, so they are safe as delimiters. After splitting, `_restore_atomic_blocks()` replaces the tokens with the original content. The separator list was also changed from `["\n\n", "\n", ". ", " ", ""]` to `["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""]` — Docling's Markdown output uses `##`/`###` headers as section boundaries, and splitting at headers first keeps entire sections together whenever they fit within `chunk_size`.

---

## Phase D: Retrieval Quality Improvements

By the end of Phase C the extraction pipeline was solid — pages were parsed reliably, tables stayed intact, handwriting had its own prompt, and parallel processing had cut ingestion time significantly. The next bottleneck was retrieval quality itself. Even with good chunks in the vector store, the system could fail to return the right ones, or return the right ones without enough context for the LLM to produce a precise answer.

---

### The Precision-vs-Context Tradeoff: Parent-Child Chunking

The chunking strategy had always been a single decision: choose a chunk size. 512 tokens gave the LLM enough context per chunk. But there was a tension that became clear after examining cases where retrieval succeeded but the answer was still imprecise.

A 512-token chunk is large enough to contain an answer — but that same large embedding represents a broad area of the semantic space. When a user asks "What is the net margin?", the 512-token chunk that contains the answer also contains surrounding prose about gross revenue, operating costs, and footnotes. The embedding averages over all of this, which pulls it away from the specific number being asked about.

The solution was to separate the retrieval unit from the context unit. Child chunks of 128 tokens are embedded and stored in the vector store — small enough that their embeddings are precise. Each child chunk carries its parent's text (the surrounding 512 tokens) in `metadata["parent_content"]`. When `VectorStore.search()` returns results, it returns the parent text to the LLM, not the child. Retrieval is precise because it operates on 128-token windows. Context is rich because the LLM receives the 512-token parent.

This feature is off by default (`enable_parent_child_chunking=False`) because enabling it requires re-ingesting all documents — the child chunks need to be created and the parent content stored in metadata. Turning it on mid-deployment without re-ingestion would leave old full-size chunks alongside new child chunks, mixing two retrieval strategies in the same index.

Section title and page number were also extracted as metadata at this stage (`metadata["section"]`, `metadata["page_number"]`). These are used for metadata filtering — described next — and also appear in citations, which makes it easier for users to locate the source passage.

---

### Why Dense-Only Retrieval Has a Blind Spot: BM25 Hybrid Search

Dense retrieval works by semantic similarity. Two sentences that mean the same thing, even if they share no words, will have similar embeddings. This is powerful for paraphrased queries — but it has a specific blind spot.

Product codes, invoice numbers, employee IDs, proper names, and exact figures are not paraphrased in documents. "Invoice INV-2024-0042" appears exactly as written or not at all. A dense model, trained on semantic similarity between sentences, does not give strong weight to exact token matching. If a user asks "What is the status of invoice INV-2024-0042?", the dense model retrieves chunks about invoice statuses in general — good semantic proximity — but may miss the specific chunk that contains the literal string "INV-2024-0042".

BM25 is the established solution. It is a bag-of-words scoring function that counts term frequencies and applies inverse document frequency. It does not understand meaning — but it is excellent at exact and near-exact term matching. The combination addresses both failure modes.

The design decision was late fusion — run dense retrieval and BM25 retrieval independently and blend their scores, rather than building a combined index. The reasons: simplicity, independent upgradability, and the ability to tune the balance with a single scalar.

The blending formula is: `final = alpha × dense_score + (1 - alpha) × bm25_score` with `hybrid_alpha=0.5` as the default. At 0.5 the two signals have equal weight. Raising alpha towards 1.0 biases towards semantic matching; lowering it biases towards term matching.

One design detail that took iteration: BM25 scores are unbounded and depend on corpus size and document length. A BM25 score of 8.3 and a dense cosine score of 0.72 are on completely different scales. Blending them directly gives BM25 scores arbitrary and unpredictable weight. The fix was normalisation: before blending, BM25 scores are divided by the maximum BM25 score in the result set, mapping them to `[0, 1]`.

The BM25 index is persisted as a pickle file (the corpus list) so it survives restarts without re-building from the vector store. It is built once during ingestion and updated incrementally. If the `rank-bm25` package is not installed, `VectorStore.search()` falls back to dense-only retrieval — the feature is additive, not required for operation.

---

### The Re-Ingestion Cost Problem: Embedding Cache

Re-ingesting a large document collection is expensive in two ways: time and embedding compute. For a 500-page annual report split into 2,000 chunks, re-embedding everything when only 10 pages changed is wasteful.

The embedding cache addresses this. It is a SQLite database that maps `SHA-256(text) → pickled_embedding`. Before calling the embedding model on a chunk, the text is hashed and the cache is checked. If the hash is found, the stored embedding is returned without a model call. If not, the model runs and the result is stored.

The SHA-256 hash guarantees that two chunks with identical text always map to the same cache key. A chunk that changed — even by one character — has a different hash and bypasses the cache. This means the cache is both safe and effective: safe because changed content always re-embeds, effective because unchanged content never re-embeds.

The cache is configured with `enable_embedding_cache=True` and `embedding_cache_path`. For large document sets, the first ingestion is slow; every subsequent re-ingestion (after document updates) is dramatically faster.

---

### GPU Auto-Detect and Batch Auto-Tune

Running 2,000 embeddings on CPU at 500ms per batch is a real bottleneck. But the deployment environment varies: some machines have CUDA GPUs, some have Apple Silicon (MPS), and production containers typically run on CPU.

The auto-detection chain tries in order: CUDA, then MPS, then CPU. Setting `embedding_device="auto"` runs this detection at startup. The device is selected once and applied to all subsequent embedding calls.

Batch size also matters. A GPU with 8GB VRAM can handle 64 chunks per batch; a CPU benefits from smaller batches of 16 to avoid memory pressure on multi-tenant machines. Setting `embedding_batch_size=0` triggers auto-tuning: 64 on GPU, 16 on CPU.

---

### fp16 Vector Quantization

Vector storage is measurable at scale. 2 million chunks at 1024 dimensions each, stored as float32, is 8GB. The same data in float16 is 4GB.

fp16 quantization converts the numpy float32 output of the embedding model to float16 after encoding. The cosine similarity loss from this conversion is less than 1% — cosine similarity measures angle, which is nearly insensitive to the magnitude precision that float32 provides over float16.

The feature is off by default (`use_fp16_embeddings=False`) because it requires awareness downstream: Pinecone and ChromaDB both accept float32 by default, and some libraries will upcast back to float32 on retrieval. Enabling it is a storage optimisation for deployments that have measured the tradeoff and accepted the 1% precision loss.

---

## What Was Learned

Looking back, three things stand out as things to do differently from the start:

**Start with Redis.** The in-memory semantic cache, the in-memory job store, and the SQLite audit log all work fine for a single pod. Migrating any of them to Redis mid-project requires touching multiple files. Starting with Redis from day one — even with the in-memory objects implementing the same interface — would have made the architecture cleaner.

**Write tests before the improvement code.** The Phase 2 test suite was written after the improvements were implemented. During test writing, two bugs in the semantic cache TTL logic were found — bugs that had been present but invisible because there were no tests for that boundary condition. Writing tests first forces you to define the expected behaviour precisely, which surfaces edge cases before the code runs.

**Instrument from day one.** The audit log and faithfulness monitoring were added after the baseline was working. The baseline RAGAS scores (faithfulness 0.61, context recall 0.58) were measured retroactively. Having the audit log from the start would have given continuous measurement data rather than a single point-in-time baseline.

---

## Final State

The system as it stands:

- **5-tier PDF extraction** (Docling → pypdf → pdfplumber → Tesseract → GPT-4o Vision)
- **Multilingual support** (100+ languages via BGE-M3; 11 Indian languages via Tesseract and deep-translator)
- **Two-stage retrieval** (bi-encoder → cross-encoder reranker)
- **Semantic caching** with two tiers (exact hash + cosine similarity)
- **Input guardrails** (11 prompt injection patterns)
- **Output guardrails** (PII redaction for 6 pattern types)
- **Faithfulness scoring** (LLM-as-judge, logged per query)
- **Query optimization** (HyDE, multi-query, decomposition)
- **API key authentication** with timing-safe comparison
- **Rate limiting** (per-key or per-IP)
- **Circuit breaker** (5-failure threshold, 60s recovery)
- **Structured JSON audit log** (SQLite WAL, privacy-safe)
- **Kubernetes manifests** (2-replica minimum, HPA 2→10, zero-downtime rolling updates)
- **GitHub Actions CI/CD** (lint, test, Docker build, security scan)
- **RAGAS evaluation framework** (automated with synthetic golden set)

**Measured outcomes:**
- Faithfulness: 0.61 → 0.79
- Context Recall: 0.58 → 0.71
- Cache hit rate: ~34% (queries returning in <10ms)
- Cost per query: ~$0.0005 (effective ~$0.00033 after cache)
- Test coverage: 22% overall (intentional — GPU/Surya/Pinecone/Streamlit paths require live hardware; core logic modules are 90–100%)
- CI run time: under 5 minutes (zero API cost)

---

## Phase E: Query Pipeline Improvements

After completing the storage and retrieval layer (Phase D), the focus shifted to the query side: what happens between a user submitting a question and the agent returning an answer.

### What was missing

The agent returned good answers for direct, well-formed queries, but had identifiable failure modes:
- Follow-up questions ignored prior context ("what about the next section?" returned generic results)
- Answers to comparison queries were inconsistent prose when a table was needed
- Specific questions about exact figures sometimes missed the context they needed
- Retrieved chunks sometimes included completely off-topic content that diluted the answer
- Hybrid merge (alpha-blend) worked but was sensitive to score scale differences between dense and BM25

### What was built (12 improvements)

**Query side:**
- Step-back prompting: generate an abstract version of the query, retrieve for both original + abstract, merge results
- Conversational memory: session-scoped rolling window of Q&A pairs injected into system prompt for follow-up resolution
- Structured output: classify query type → instruct LLM to format answer as table/bullets/steps/prose/sentence

**Retrieval side:**
- CRAG (Corrective RAG): grade each retrieved chunk as relevant/ambiguous/irrelevant; drop irrelevant; trigger web fallback if too few survive
- Contextual compression: LLM extracts only the relevant excerpt from each chunk (off by default; expensive but improves precision)
- RRF (Reciprocal Rank Fusion): replaces alpha-blend hybrid merge — rank position only, immune to scale differences between dense and BM25 scores
- Incremental ingestion: skip re-embedding chunks whose chunk_id already exists in the vector store

**Data ingestion:**
- URL ingestion: fetch web pages, strip HTML noise, convert to Markdown, run through standard pipeline via `POST /ingest/url`
- Incremental ingestion (storage side)

**Quality and observability:**
- Citation quality: page number + section header in every source tag
- Online RAGAS: 5% of live queries sampled and evaluated asynchronously; results in audit log
- Golden dataset regression: 16 curated Q&A pairs across 5 query types; calls live API via POST /query (not in CI — requires running uvicorn server)

### Updated state

After Phase E:
- 5-tier PDF extraction + Phase A/B/C multilingual pipeline (unchanged)
- Phase D: parent-child chunking, hybrid search, embedding cache, GPU tuning, metadata filtering
- Phase E: step-back, conversational memory, CRAG, RRF, incremental ingestion, URL ingestion, structured output, online RAGAS, golden regression
- LangGraph agent with explicit state: session_id, conversation_history, query_type
- 12 new config settings all with sensible defaults — system boots without changing .env

---

## Phase F: Production Observability (added 2026-05-10)

**Goal:** Production-grade monitoring, distributed state, and reliable async processing.

**What was added:**

**Metrics and alerting:**
- Prometheus metrics (`src/core/metrics.py`): counters, histograms, gauges registered as module singletons; `/metrics` endpoint in Prometheus text format
- Grafana dashboard: 12 panels in 4 rows (Overview, Latency, Quality, Ingestion); auto-provisioned via JSON provisioning
- Prometheus alert rules: 10 PromQL rules — critical/warning/info severity tiers

**Tracing:**
- `src/core/tracing.py`: `get_callbacks(session_id)` returns LangSmith + Langfuse handlers simultaneously; LLM node passes callbacks to every invocation; traces tagged by session_id

**Redis:**
- `RedisConversationMemory` (`src/improvements/memory/redis_memory.py`): Redis list per session, LPUSH/LTRIM/EXPIRE pattern; same API as in-memory version
- `RedisSemanticCache` (`src/improvements/caching/redis_cache.py`): exact hash via SETEX, embedding vectors in Redis hash, cosine similarity on load, max_entries eviction
- Both backends degrade gracefully when Redis is unreachable

**Celery:**
- `src/workers/celery_app.py`: Celery app with `task_always_eager=True` fallback when no broker configured
- `src/workers/tasks.py`: `ingest_document_task` and `ingest_url_task` — 3 retries, transient vs permanent error classification
- `/ingest/async` dispatches to Celery when `REDIS_URL` or `CELERY_BROKER_URL` set; `/ingest/status` enriches with live Celery task state

**Streamlit UI:**
- `session_id` persisted in `st.session_state` across chat turns; passed to every query; updated from response
- URL ingestion form added to sidebar
- `query_type` badge rendered after each answer (comparison/list/procedural/explanation/factual)
- Session ID shown in "Clear Chat" row so users can verify continuity

### Updated state

After Phase F:
- Full observability: Prometheus + Grafana + alert rules
- Full traceability: LangSmith and/or Langfuse per-request traces
- Distributed state: Redis for conversation memory, semantic cache, Celery broker
- Reliable async ingestion: Celery with retry, Flower monitoring
- Streamlit UI updated with session continuity, URL ingestion, query type badges
- All 6 documentation files updated with Phase F content

---

## Phase G: Architecture Optimization — Parallel Query Pipeline

After Phase F, the system was functionally complete. The next question: where is the time actually going per query? A profiling pass on a typical query revealed the two biggest latency contributors in the Phase E additions were **CRAG grading** and **contextual compression** — both implemented as serial for-loops over retrieved chunks.

---

### The Serial CRAG Bottleneck

CRAG's original implementation was straightforward:

```python
graded: list[GradedChunk] = []
for chunk in chunks:
    try:
        raw = self._chain.invoke({"query": query, "chunk": chunk.content[:800]}).strip().lower()
        grade = "irrelevant" if "irrelevant" in raw else ("ambiguous" if "ambiguous" in raw else "relevant")
    except Exception:
        grade = "ambiguous"
    graded.append(GradedChunk(chunk=chunk, grade=grade))
```

Each LLM call takes 400–1200ms. With 5 chunks, that's 2000–6000ms of serial waiting. The chunks are completely independent — there is no reason to wait for chunk 1's grade before starting chunk 2's grade.

**The fix**: Extract the loop body into `_grade_one(chunk: RetrievedChunk) -> GradedChunk` and run all chunks concurrently with `ThreadPoolExecutor.map()`:

```python
def _grade_one(chunk: RetrievedChunk) -> GradedChunk:
    try:
        raw = self._chain.invoke({"query": query, "chunk": chunk.content[:800]}).strip().lower()
        grade = "irrelevant" if "irrelevant" in raw else ("ambiguous" if "ambiguous" in raw else "relevant")
    except Exception as e:
        logger.warning("CRAG grading failed for chunk from %s: %s", chunk.source_name, e)
        grade = "ambiguous"
    return GradedChunk(chunk=chunk, grade=grade)

from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=min(len(chunks), 8)) as ex:
    graded: list[GradedChunk] = list(ex.map(_grade_one, chunks))
```

**Result**: 5 chunks × 800ms serial → ~800ms concurrent. A roughly 5× latency reduction for the grading step.

**Why `ex.map()` instead of `ex.submit()` + `as_completed()`**: `map()` preserves order. CRAG grading doesn't care about order (all grades are independent), but using `map()` ensures the result list aligns with the input list without any manual bookkeeping.

---

### The Serial Contextual Compression Bottleneck

Same pattern: the original compressor was a serial for-loop over chunks. Same fix: `_compress_one()` closure inside `compress()` (so it captures `query` and `chain` from the outer scope), `ThreadPoolExecutor.map()`:

```python
def _compress_one(chunk: RetrievedChunk) -> RetrievedChunk | None:
    try:
        excerpt = self._chain.invoke({"query": query, "chunk": chunk.content}).strip()
    except Exception as e:
        logger.warning("Compression failed for chunk from %s: %s", chunk.source_name, e)
        return chunk  # graceful fallback: keep original

    if "[NOT RELEVANT]" in excerpt or len(excerpt) < min_length:
        return None  # drop
    return RetrievedChunk(content=excerpt, source_name=chunk.source_name, ...)

from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(max_workers=min(len(chunks), 8)) as ex:
    results = list(ex.map(_compress_one, chunks))
compressed = [r for r in results if r is not None]
```

**Why `min(len(chunks), 8)` for `max_workers`?** Thread pool overhead is not zero. Spawning 8 threads for 2 chunks wastes resources. The `min()` caps the pool size at the actual number of items, so single-chunk compression runs in exactly 1 thread with no overhead.

---

### Test Continuity Under Parallelization

A critical question before merging: would the existing tests break? The test suite for CRAG and contextual compression uses `MagicMock` with `side_effect` lists:

```python
mock_chain = MagicMock()
mock_chain.invoke.side_effect = ["relevant", "irrelevant", "ambiguous"]
```

With the serial for-loop, the three calls consume `side_effect[0]`, `side_effect[1]`, `side_effect[2]` in order. With `ThreadPoolExecutor.map()`, the items are submitted in input order and `map()` returns results in input order — but the threads may execute in any order.

The concern: does execution-order randomness break `side_effect` consumption?

**Answer**: No. `MagicMock.side_effect` is consumed by call order, not by thread scheduling order. `ThreadPoolExecutor.map()` submits all items before any thread starts executing (the submission loop is single-threaded). The side effect sequence may be consumed in a different order than input order, but since the test assertions check the result list (which `map()` returns in input order), the test still passes.

All 7 tests in `test_crag.py` and all 7 in `test_contextual_compressor.py` continued to pass unchanged after the parallelization. Mock-based tests are implementation-agnostic — they don't care whether the logic is serial or parallel.

---

## Phase H: Multi-Agent SDK System

The Phase E multi-agent evaluation was minimal — a few Python scripts that called the API and compared output. Phase H redesigned it from scratch as a proper agent architecture using the Anthropic API directly (not via LangChain).

---

### Why Not LangGraph for the Orchestrator?

The RAG pipeline uses LangGraph for the query loop. Why not use it for the orchestrator too?

Three reasons:

1. **The orchestrator agents need to run different Claude model instances with different system prompts.** LangGraph nodes share one graph's configuration. To give the DiagnosticAgent a different persona and tool set from the EvalAgent, you'd need either a separate compiled graph per agent type or a complex dispatch mechanism.

2. **The orchestrator loop terminates based on tool results, not a fixed graph structure.** The EvalAgent's output determines whether the DiagnosticAgent runs at all. LangGraph's conditional edges can model this, but the logic is cleaner as Python: `if pass_rate < 0.8: run_parallel_diagnosis()`.

3. **The tool-use loop in the Anthropic SDK is 40 lines of code.** AgentRunner in `base.py` is a minimal, readable implementation of the exact same loop LangChain and LangGraph wrap. For the orchestrator, the wrapping adds more complexity than it removes.

---

### AgentRunner: The Core Primitive

`AgentRunner` is a single class that takes a system prompt, a list of tool schemas (Anthropic format), and a dict of tool handlers, then runs the standard agentic loop:

1. Call `client.messages.create()` with current message history.
2. If `stop_reason == "end_turn"`: return the last text block.
3. If `stop_reason == "tool_use"`: execute each tool call, append results as `tool_result` messages, go to step 1.
4. If `iteration >= max_iterations`: return a "reached limit" message.

The retry logic (`_call_api()`) wraps step 1 with exponential backoff for transient errors. This means a long multi-agent run (30+ minutes, 60+ LLM calls) can survive a brief API overload without the entire session failing.

The `shared_state` injection in `run()` prepends accumulated context from the orchestrator's blackboard to the task message. Agents don't re-discover what previous agents already found — they start with that knowledge already in front of them.

---

### The Blackboard Pattern

The blackboard is a plain Python `dict` owned by the orchestrator. Every tool handler is a closure over it. After each agent run, the handler extracts key facts from the result text and writes them back:

```
Before EvalAgent runs:  shared_state = {}
After EvalAgent runs:   shared_state = {
    "eval_report": "Pass rate was 87.5%...",
    "pass_rate": 0.875,
    "failing_ids": "gd-003, gd-007"
}
DiagnosticAgent receives: task = "[Context from previous agents]\n  pass_rate: 0.875\n  failing_ids: gd-003, gd-007\n\n<actual task>"
```

The extraction uses lightweight regex rather than asking Claude to parse its own previous output. `_extract_pass_rate()` looks for "pass rate: 87.5%" or "14/16 passed"; `_extract_failing_ids()` finds all `gd-NNN` patterns. Regex is faster, cheaper, and deterministic for these structured patterns.

---

### Why Parallel Sub-Agents?

The diagnosis phase involves two agents with different purposes:
- **DiagnosticAgent**: Inspects retrieval configuration, runs debug searches, identifies why specific questions fail.
- **LogAgent**: Reads audit logs, summarises error patterns, checks metric trends.

Both need the eval results (already in `shared_state`). Neither needs the other's output before starting. They are textbook candidates for parallel execution.

A new `run_parallel_diagnosis` tool was added to the orchestrator's tool schema. The orchestrator's system prompt explicitly prefers it over separate calls: "Use `run_parallel_diagnosis` (NOT separate calls) — it runs DiagnosticAgent and LogAgent concurrently, saving ~50% time."

The implementation copies `shared_state` before passing to each sub-agent (`dict(shared_state)`) — a snapshot, not the live reference. This prevents race conditions where one agent's result writes a key while the other is still reading it.

---

### Session Design: One Run, One Shared State

The entire orchestration session (eval → diagnose → fix → verify → report) operates over one `shared_state` dict created at the start of `run()`. No database, no Redis, no file system — the blackboard is in-process memory for the duration of one orchestrator call.

This is intentional. The orchestrator runs for 5–15 minutes on a single machine. The overhead of serialising findings to Redis for a 15-minute process is pure waste. The findings are transient — they describe the state of the RAG system *at the time of the run*. Persisting them past the run's lifetime would require a GC policy, a schema, and migration logic. The only persistent output is the final `IMPROVEMENT_REPORT.md` written by `write_improvement_report`.

---

### What the Orchestrator Can and Cannot Do

**Can do:**
- Evaluate the live API against the golden dataset
- Read application logs and audit database
- Diagnose why specific questions fail (debug retrieval, inspect chunk content)
- Apply a limited set of safe configuration changes (7 whitelisted settings)
- Verify that a fix improved pass rate before writing the report
- Run RAGAS evaluation for LLM quality metrics

**Cannot do:**
- Modify source code (not in tool list — only config)
- Apply more than 2 config fixes per session (hardcoded guard in system prompt)
- Access production secrets or credentials
- Make changes that aren't reversible (every `apply_config_fix` is undoable with another call)

This is a deliberate constraint. The orchestrator has enough autonomy to be useful (evaluate → diagnose → fix → verify) but not enough to cause irreversible damage (no code writes, limited fix count, config-only changes).

---

## Phase I: Autonomous Parameter Tuner

Phase H's multi-agent orchestrator could diagnose and report problems but not close the loop — a human still had to read the report and manually tweak config values. Phase I adds the actuator: an autonomous hill-climbing tuner that adjusts config parameters, tests the change with two gates, and keeps or reverts automatically.

---

### The Core Idea

The tuner treats the system like a black box with knobs. It turns a knob (PATCH /tuner/params), measures the output (average faithfulness across 16 golden questions), and decides whether to keep the turn or undo it. This is hill-climbing in config space — the same concept as hyperparameter optimisation but at the RAG system level.

```
baseline eval → Claude suggests param change → apply → Gate 1 (unit tests) → Gate 2 (faithfulness) → keep or revert → repeat
```

---

### The Two-Gate Architecture

A single gate (faithfulness only) would keep parameter changes that improve answer quality but break existing tests. This is unacceptable — a hidden correctness regression is worse than a quality gain.

Two gates, applied in order:

**Gate 1 — Unit tests (~58s, fast fail):**
```bash
pytest tests/ --ignore=tests/test_golden_regression.py -q --tb=no
```
If any of the 358 tests fail, revert immediately. Do not run Gate 2. A correctness regression is never worth a faithfulness improvement.

**Gate 2 — Faithfulness (~4 min):**
POST /query × 16 golden questions, average the `faithfulness_score` from each response. If the average improves over the current best, keep. Otherwise revert.

The order matters: Gate 1 is 4× faster. Fast fail on correctness before spending 4 minutes on quality evaluation.

---

### The PATCH /tuner/params Endpoint

The key enabler: parameter changes take effect instantly without server restart. The reason: every module imports `settings = get_settings()`. `get_settings()` uses Python's `@lru_cache`, so every module holds a reference to the **same** Settings object instance. `setattr(settings, 'hybrid_alpha', 0.7)` in the PATCH handler is immediately visible in `vector_store._alpha_merge()` and `enhanced_graph.py`.

```python
# Verified in Python shell:
from src.core.config import get_settings
s1, s2 = get_settings(), get_settings()
s1 is s2          # True — same object
s1.hybrid_alpha = 0.7
s2.hybrid_alpha   # 0.7 — change propagates immediately
```

No restart. No downtime. The tuner can run 10 iterations while the server stays up and serving users.

---

### What Claude Decides

Claude (claude-opus-4-7) sees the full decision context on each iteration:

- Current parameter values
- Average faithfulness score (e.g., 0.71)
- The 5 lowest-scoring golden questions with their scores
- Full history of what was tried: `enable_crag=True: 0.71 → 0.74 (KEPT)`, `hybrid_alpha=0.7: 0.74 → 0.72 (REVERTED no improvement)`, etc.
- History also records `broke_tests` separately so Claude knows not to retry suggestions that broke correctness

Claude responds with one JSON object: `{"param": "enable_contextual_compression", "value": true, "reason": "low-scoring questions contain long chunks with mixed relevance"}`. The tuner applies it.

---

### Tunable Parameters

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| `hybrid_alpha` | 0.5 | 0.0–1.0 | BM25 vs dense balance |
| `retrieval_top_k` | 5 | 3–15 | Chunks passed to LLM |
| `reranker_candidate_k` | 20 | 5–30 | Cross-encoder candidate pool |
| `enable_crag` | False | bool | Grade/drop irrelevant chunks |
| `enable_contextual_compression` | False | bool | Extract query-relevant excerpt per chunk |

---

### The Stopping Criterion

The tuner stops after 2 consecutive non-improvements. This prevents wasting evaluation time on a local maximum. The rationale: if two different Claude suggestions both fail to improve, the current configuration is likely already near optimal for the current document set and golden questions.

Usage:
```bash
python -m agents.tuner --iterations 5 --api http://localhost:8000
```
Each run writes `monitoring/reports/tuner_YYYYMMDD_HHMMSS.md` with the full decision log.

