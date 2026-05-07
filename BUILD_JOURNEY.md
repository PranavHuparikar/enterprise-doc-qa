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
- Test coverage: ~65% on src/
- CI run time: under 5 minutes (zero API cost)
