"""Typed, safety-gated tool execution."""

from tools.agent_tools import build_default_registry
from tools.registry import Tool, ToolRegistry
from tools.safety import SafetyDecision, SafetyGate, summarize_arguments
from tools.schemas import (
    ConfirmationFn,
    ExecutionRecorder,
    RiskLevel,
    ToolContext,
    ToolError,
    ToolErrorInfo,
    ToolErrorKind,
    ToolResult,
)

__all__ = [
    "ConfirmationFn",
    "ExecutionRecorder",
    "RiskLevel",
    "SafetyDecision",
    "SafetyGate",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolErrorInfo",
    "ToolErrorKind",
    "ToolRegistry",
    "ToolResult",
    "build_default_registry",
    "summarize_arguments",
]
