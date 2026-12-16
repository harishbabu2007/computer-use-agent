"""Tool-layer contracts: risk levels, structured results and execution context."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel, Field

from computer.types import ScreenCapture
from config.settings import Settings

if TYPE_CHECKING:
    from computer.base import BrowserBackend, DesktopBackend
    from tools.safety import SafetyGate


class RiskLevel(StrEnum):
    SAFE = "safe"
    CAUTION = "caution"
    DESTRUCTIVE = "destructive"


class ToolErrorKind(StrEnum):
    INVALID_ARGUMENTS = "invalid_arguments"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"
    DENIED = "denied"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    EXECUTION_FAILED = "execution_failed"
    DUPLICATE = "duplicate"
    UNSUPPORTED = "unsupported"


class ToolErrorInfo(BaseModel):
    kind: ToolErrorKind
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)
    retryable: bool = False


class ToolError(Exception):
    """Raised inside a tool handler for a user-facing, structured failure."""

    def __init__(
        self,
        kind: ToolErrorKind,
        message: str,
        *,
        detail: dict[str, Any] | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.detail = detail or {}
        self.retryable = retryable


class ToolResult(BaseModel):
    tool: str
    tool_call_id: str = ""
    ok: bool = False
    data: dict[str, Any] = Field(default_factory=dict)
    error: ToolErrorInfo | None = None
    duration_ms: int = 0
    risk: RiskLevel = RiskLevel.SAFE
    deduplicated: bool = False
    terminal: bool = False

    def observation(self, max_chars: int = 1_500) -> str:
        """Compact text handed back to the model as the tool result."""
        if not self.ok:
            kind = self.error.kind.value if self.error else "error"
            message = self.error.message if self.error else "unknown failure"
            if self.error and self.error.detail:
                message += f" ({json.dumps(self.error.detail, ensure_ascii=False)[:300]})"
            return f"ERROR {kind}: {message}"
        if self.deduplicated:
            return "SKIPPED: this exact tool call already ran; no action was repeated."
        try:
            payload = json.dumps(self.data, ensure_ascii=False, default=str)
        except TypeError:
            payload = str(self.data)
        if len(payload) > max_chars:
            payload = payload[: max_chars - 1] + "…"
        return f"OK {self.tool}: {payload}"


ConfirmationFn = Callable[[str], Awaitable[bool]]


class ExecutionRecorder(Protocol):
    """Persistence hooks for tool executions; implemented by MessageStore."""

    def was_tool_executed(self, session_id: str, task_id: str, tool_call_id: str) -> bool: ...

    def record_tool_execution(
        self,
        *,
        session_id: str,
        task_id: str,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        result: dict[str, Any] | None,
        status: str,
        error_kind: str | None = None,
        risk: str | None = None,
        duration_ms: int | None = None,
    ) -> bool: ...


@dataclass(slots=True)
class ToolContext:
    session_id: str
    task_id: str
    settings: Settings
    desktop: DesktopBackend | None = None
    browser: BrowserBackend | None = None
    recorder: ExecutionRecorder | None = None
    confirm: ConfirmationFn | None = None
    is_cancelled: Callable[[], bool] | None = None
    on_screenshot: Callable[[ScreenCapture], None] | None = None
    dry_run: bool | None = None
    safety: SafetyGate | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def dry_run_active(self) -> bool:
        return self.settings.dry_run if self.dry_run is None else self.dry_run

    def cancelled(self) -> bool:
        return bool(self.is_cancelled and self.is_cancelled())


__all__ = [
    "ConfirmationFn",
    "ExecutionRecorder",
    "RiskLevel",
    "ToolContext",
    "ToolError",
    "ToolErrorInfo",
    "ToolErrorKind",
    "ToolResult",
]
