"""Callbacks and results shared by the orchestrator and the CLI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from computer.types import ScreenCapture
from models.schemas import ToolCall
from tools.schemas import ConfirmationFn, RiskLevel, ToolResult

StopReason = Literal[
    "complete",
    "answer",
    "max_iterations",
    "max_actions",
    "timeout",
    "cancelled",
    "error",
]


class TaskResult(BaseModel):
    task_id: str
    success: bool = False
    summary: str = ""
    text: str = ""
    stop_reason: StopReason = "error"
    iterations: int = 0
    actions: int = 0
    error: str | None = None
    data: dict[str, object] = Field(default_factory=dict)


@dataclass(slots=True)
class AgentHooks:
    """UI/persistence integration points; every callback is optional."""

    on_text: Callable[[str], None] | None = None
    on_tool_call: Callable[[ToolCall, RiskLevel], None] | None = None
    on_tool_result: Callable[[ToolResult], None] | None = None
    on_status: Callable[[str], None] | None = None
    on_screenshot: Callable[[ScreenCapture], None] | None = None
    confirm: ConfirmationFn | None = None
    is_cancelled: Callable[[], bool] | None = None
    extras: dict[str, object] = field(default_factory=dict)

    def text(self, delta: str) -> None:
        if self.on_text is not None:
            self.on_text(delta)

    def status(self, message: str) -> None:
        if self.on_status is not None:
            self.on_status(message)

    def tool_call(self, call: ToolCall, risk: RiskLevel) -> None:
        if self.on_tool_call is not None:
            self.on_tool_call(call, risk)

    def tool_result(self, result: ToolResult) -> None:
        if self.on_tool_result is not None:
            self.on_tool_result(result)

    def cancelled(self) -> bool:
        return bool(self.is_cancelled and self.is_cancelled())


__all__ = ["AgentHooks", "StopReason", "TaskResult"]
