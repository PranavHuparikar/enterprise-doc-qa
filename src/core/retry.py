"""
retry.py — Tenacity retry decorators for external API calls.

Why tenacity?
OpenAI and Pinecone return HTTP 429 (rate limit) and 5xx (transient server
errors) regularly under load. Without retries, a single flaky request fails
the entire query. With exponential backoff:
  attempt 1 → immediate
  attempt 2 → wait ~1s
  attempt 3 → wait ~2s
  attempt 4 → wait ~4s  (max)
Total worst-case overhead: ~7s for 4 attempts, which is acceptable for
user-facing queries but far better than a hard failure.

INTERVIEW TALKING POINT:
"I wrapped all external API calls in tenacity retry decorators. The key
design choice was exponential backoff with jitter — jitter prevents the
thundering herd problem where all retrying clients hit the server at the
same moment after a rate-limit window resets."
"""

import logging

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
    before_sleep_log,
)

logger = logging.getLogger(__name__)


def _is_retryable(exc: BaseException) -> bool:
    """Return True for transient errors: rate limits (429) and server errors (5xx).

    LangChain wraps provider-specific exceptions (openai.RateLimitError, etc.)
    in its own chain, so we match by message text rather than exception type.
    This keeps the retry logic provider-agnostic.
    """
    msg = str(exc).lower()
    return any(kw in msg for kw in [
        "rate limit", "429", "too many requests",
        "503", "502", "500", "internal server error",
        "service unavailable", "timeout", "connection",
    ])


# ── Retry decorator for LLM / Vision API calls ────────────────────────────────

openai_retry = retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=1, max=8, jitter=1),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
