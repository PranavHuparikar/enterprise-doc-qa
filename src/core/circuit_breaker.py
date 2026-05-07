"""
circuit_breaker.py — Circuit breaker pattern for external service calls.

INTERVIEW TALKING POINT:
"The circuit breaker is the production reliability pattern I'm most
proud of adding. Without it, if Pinecone goes down for 5 minutes,
every user request hangs for ~15 seconds (4 tenacity retries × backoff)
before failing. With the circuit breaker, after 5 consecutive failures,
the breaker opens: subsequent requests fail immediately in <1ms, and we
return a graceful degraded response rather than hanging the user.

This is the same pattern Netflix's Hystrix popularised. The state machine
is: CLOSED (normal) → OPEN (fast-fail) → HALF_OPEN (probe recovery)."

State machine:

  CLOSED ──────────────────────────────────► OPEN
  (normal ops)   [N consecutive failures]   (fast-fail)
                                                │
                                           [timeout]
                                                │
                                                ▼
                                           HALF_OPEN
                                         (let 1 through)
                                           │        │
                                     [success]  [failure]
                                           │        │
                                           ▼        ▼
                                        CLOSED    OPEN
"""

import time
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, TypeVar, Any

from src.core.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


class CircuitState(Enum):
    CLOSED    = "closed"     # Normal — requests pass through
    OPEN      = "open"       # Failing — requests fail immediately
    HALF_OPEN = "half_open"  # Recovery probe — one request allowed


@dataclass
class CircuitBreaker:
    """
    Thread-safe circuit breaker for a single external service.

    Args:
        name: Service name for logging (e.g. "pinecone", "openai")
        failure_threshold: Consecutive failures before opening circuit
        recovery_timeout: Seconds to wait in OPEN before trying HALF_OPEN
        expected_exception: Exception type(s) that count as failures
    """
    name: str
    failure_threshold: int = 5
    recovery_timeout: float = 60.0
    expected_exception: type = Exception

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0.0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def __post_init__(self):
        logger.info(
            f"[CircuitBreaker:{self.name}] initialized — "
            f"threshold={self.failure_threshold}, timeout={self.recovery_timeout}s"
        )

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                elapsed = time.time() - self._last_failure_time
                if elapsed >= self.recovery_timeout:
                    logger.info(
                        f"[CircuitBreaker:{self.name}] OPEN → HALF_OPEN "
                        f"(waited {elapsed:.0f}s)"
                    )
                    self._state = CircuitState.HALF_OPEN
            return self._state

    def call(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """
        Execute func through the circuit breaker.

        CLOSED: Execute normally. Failure increments counter.
        OPEN:   Raise CircuitOpenError immediately — no execution.
        HALF_OPEN: Execute once. Success → CLOSED. Failure → OPEN.

        INTERVIEW: Why not just let tenacity handle all retries?
        Tenacity retries within a single request. The circuit breaker
        tracks state *across* requests. If request 1 fails 4 times with
        tenacity, request 2 still retries 4 times. The circuit breaker
        stops request 2 immediately if the service is already known-bad.
        The two are complementary, not alternatives.
        """
        current_state = self.state

        if current_state == CircuitState.OPEN:
            raise CircuitOpenError(
                f"Circuit {self.name} is OPEN — service unavailable. "
                f"Retry in {self.recovery_timeout - (time.time() - self._last_failure_time):.0f}s."
            )

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exception as e:
            self._on_failure(str(e))
            raise

    def _on_success(self) -> None:
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                logger.info(f"[CircuitBreaker:{self.name}] HALF_OPEN → CLOSED (recovery confirmed)")
            self._state = CircuitState.CLOSED
            self._failure_count = 0

    def _on_failure(self, reason: str) -> None:
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()

            if self._state == CircuitState.HALF_OPEN:
                logger.warning(
                    f"[CircuitBreaker:{self.name}] HALF_OPEN → OPEN (probe failed: {reason})"
                )
                self._state = CircuitState.OPEN
            elif self._failure_count >= self.failure_threshold:
                logger.error(
                    f"[CircuitBreaker:{self.name}] CLOSED → OPEN "
                    f"(threshold {self.failure_threshold} reached: {reason})"
                )
                self._state = CircuitState.OPEN
            else:
                logger.warning(
                    f"[CircuitBreaker:{self.name}] failure {self._failure_count}/"
                    f"{self.failure_threshold}: {reason}"
                )

    def get_status(self) -> dict:
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self._failure_count,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout_seconds": self.recovery_timeout,
            "seconds_until_retry": max(
                0,
                self.recovery_timeout - (time.time() - self._last_failure_time)
            ) if self._state == CircuitState.OPEN else 0,
        }

    def reset(self) -> None:
        """Manual reset — useful after a confirmed deployment fix."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
        logger.info(f"[CircuitBreaker:{self.name}] manually reset to CLOSED")


class CircuitOpenError(Exception):
    """Raised when a call is rejected because the circuit is OPEN."""
    pass


# ── Singletons for each external service ─────────────────────────────────────

_breakers: dict[str, CircuitBreaker] = {}


def get_breaker(name: str, failure_threshold: int = 5, recovery_timeout: float = 60.0) -> CircuitBreaker:
    """Get or create a circuit breaker by service name."""
    if name not in _breakers:
        _breakers[name] = CircuitBreaker(
            name=name,
            failure_threshold=failure_threshold,
            recovery_timeout=recovery_timeout,
        )
    return _breakers[name]


def get_all_statuses() -> list[dict]:
    """Return status of all registered circuit breakers — used in /health."""
    return [cb.get_status() for cb in _breakers.values()]
