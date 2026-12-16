"""Provider abstraction and shared error taxonomy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from models.schemas import ModelRequest, ModelResponse, StreamEvent


class ErrorKind(StrEnum):
    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    QUOTA_EXHAUSTED = "quota_exhausted"
    TIMEOUT = "timeout"
    TRANSIENT = "transient"
    BAD_REQUEST = "bad_request"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    CONTENT_BLOCKED = "content_blocked"
    PROVIDER_DOWN = "provider_down"
    UNKNOWN = "unknown"


RETRYABLE_KINDS = frozenset(
    {
        ErrorKind.RATE_LIMIT,
        ErrorKind.QUOTA_EXHAUSTED,
        ErrorKind.TIMEOUT,
        ErrorKind.TRANSIENT,
        ErrorKind.PROVIDER_DOWN,
    }
)


class ProviderError(Exception):
    def __init__(
        self,
        kind: ErrorKind,
        message: str,
        *,
        provider: str = "",
        status: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.provider = provider
        self.status = status
        self.retry_after_s = retry_after_s

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS

    def as_info(self):
        from models.schemas import ProviderErrorInfo

        return ProviderErrorInfo(
            kind=self.kind.value,
            message=self.message,
            status=self.status,
            retry_after_s=self.retry_after_s,
        )

    def __str__(self) -> str:
        prefix = f"[{self.provider}] " if self.provider else ""
        return f"{prefix}{self.kind.value}: {self.message}"


class Capabilities(BaseModel):
    vision: bool = False
    tools: bool = False
    streaming: bool = False
    json_schema: bool = False
    # True when JSON can be requested best-effort via a prompt contract
    # (parsed afterwards) even though the API has no native JSON mode.
    structured_prompt: bool = False
    max_context: int | None = None

    def satisfies(self, request: ModelRequest) -> tuple[bool, str]:
        """Hard capability gate. Returns (ok, reason)."""
        if request.has_images() and not self.vision:
            return False, "request contains images but provider has no vision support"
        if request.needs_tools() and not self.tools:
            return False, "request requires tool calling but provider does not support tools"
        if request.response_schema is not None and not (self.json_schema or self.structured_prompt):
            return False, "request requires structured JSON output but provider does not support it"
        return True, ""


class HealthStatus(BaseModel):
    ok: bool
    detail: str = ""
    latency_ms: int | None = None


class BaseModelProvider(ABC):
    """The only interface the orchestrator/router knows about."""

    name: str
    capabilities: Capabilities = Capabilities()

    @abstractmethod
    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Single non-streaming completion. Must never raise SDK exceptions."""

    @abstractmethod
    def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Streaming completion. Implemented as an async generator."""

    @abstractmethod
    async def health_check(self) -> HealthStatus:
        """Cheap connectivity/authentication probe. Must not consume generation quota."""

    async def aclose(self) -> None:
        """Release network resources."""
        return None


class HealthTracker(BaseModel):
    """Rolling per-provider health used by the router."""

    failures: int = 0
    consecutive_failures: int = 0
    cooldown_until: float = 0.0
    last_error: str | None = None
    last_success_at: float | None = None
    error_counts: dict[str, int] = Field(default_factory=dict)

    def record_success(self, now: float) -> None:
        self.failures = 0
        self.consecutive_failures = 0
        self.cooldown_until = 0.0
        self.last_error = None
        self.last_success_at = now

    def record_failure(
        self, kind: str, message: str, now: float, retry_after_s: float | None
    ) -> None:
        self.failures += 1
        self.consecutive_failures += 1
        self.error_counts[kind] = self.error_counts.get(kind, 0) + 1
        self.last_error = f"{kind}: {message}"[:300]
        if retry_after_s:
            self.cooldown_until = max(self.cooldown_until, now + retry_after_s)
        elif self.consecutive_failures >= 2:
            # conservative backoff for transient failures without Retry-After
            backoff = min(30.0, 2.0**self.consecutive_failures)
            self.cooldown_until = max(self.cooldown_until, now + backoff)
