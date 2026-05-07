"""
auth.py — API key authentication + per-endpoint rate limiting.

INTERVIEW TALKING POINT:
"I added two security layers: authentication and rate limiting.
Auth uses a simple bearer token pattern — X-API-Key header —
which is the standard for internal service-to-service APIs.
Rate limiting is per-key at 60 req/min for general endpoints
and 10 req/min for expensive endpoints (eval, report, ingest),
preventing both accidental and intentional API abuse.

In production, these keys would come from an identity provider,
not a .env file. But the middleware code stays identical —
only the key source changes."

WHY NOT JWT?
JWT makes sense for user-facing apps with sessions and roles.
For a document Q&A API consumed by internal services, a static
pre-shared key is simpler, harder to misconfigure, and auditable.
"""

from fastapi import Request, HTTPException, status
from fastapi.security import APIKeyHeader
from slowapi import Limiter
from slowapi.util import get_remote_address

from src.core.config import get_settings
from src.core.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# ── Rate limiter singleton ────────────────────────────────────────────────────

def _rate_limit_key(request: Request) -> str:
    """
    Rate limit by API key when auth is enabled, else by client IP.
    This ensures authenticated clients each get their own quota,
    while unauthenticated dev traffic is still bounded.
    """
    key = request.headers.get("X-API-Key")
    if key:
        return f"key:{key}"
    return f"ip:{get_remote_address(request)}"


limiter = Limiter(key_func=_rate_limit_key)

# ── Auth header extractor ─────────────────────────────────────────────────────

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# Paths that bypass auth (health probes, API docs)
_OPEN_PATHS = {"/health", "/docs", "/redoc", "/openapi.json", "/favicon.ico"}


async def verify_api_key(request: Request) -> None:
    """
    FastAPI dependency that verifies the X-API-Key header.

    Behaviour:
    - If API_KEY is not configured (empty): auth is disabled — all requests pass.
      This allows zero-config local development.
    - If API_KEY is configured: header must match exactly.
    - Paths in _OPEN_PATHS always pass (Kubernetes liveness/readiness probes
      must reach /health without credentials).

    INTERVIEW: Why not raise 403 instead of 401?
    401 = "you didn't authenticate". 403 = "you authenticated but lack permission".
    A missing or wrong API key is an authentication failure, so 401 is correct.
    The WWW-Authenticate header tells clients how to authenticate.
    """
    # Open paths bypass auth regardless
    if request.url.path in _OPEN_PATHS:
        return

    configured_key = settings.api_key
    if not configured_key:
        return  # Auth disabled in dev mode

    provided_key = request.headers.get("X-API-Key", "")
    if not provided_key:
        logger.warning(f"[Auth] Missing API key — {request.method} {request.url.path}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Constant-time comparison prevents timing attacks
    import hmac
    if not hmac.compare_digest(provided_key.encode(), configured_key.encode()):
        logger.warning(f"[Auth] Invalid API key — {request.method} {request.url.path}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
