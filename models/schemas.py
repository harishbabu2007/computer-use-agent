"""Provider-neutral request/response IR.

Nothing outside `models/` may import an OpenAI or Google SDK type.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskType(StrEnum):
    CHAT = "chat"
    PLANNING = "planning"
    ACTION_SELECTION = "action_selection"
    UI_REASONING = "ui_reasoning"
    VISION = "vision"
    RECOVERY = "recovery"
    VERIFICATION = "verification"
    SUMMARIZATION = "summarization"


class FinishReason(StrEnum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"
    UNKNOWN = "unknown"


class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ImagePart(BaseModel):
    type: Literal["image"] = "image"
    data: bytes
    mime_type: str = "image/jpeg"
    detail: Literal["low", "high"] = "low"
    ref: str | None = None


Part = TextPart | ImagePart


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    # Provider-specific opaque token that must be echoed back with the call.
    # Gemini 3 requires a ``thought_signature`` on every function-call part.
    signature: str | None = None


class ToolResultMessage(BaseModel):
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False


class ModelMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    parts: list[Part] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_result: ToolResultMessage | None = None

    @property
    def text(self) -> str:
        return "\n".join(part.text for part in self.parts if isinstance(part, TextPart))

    @property
    def images(self) -> list[ImagePart]:
        return [part for part in self.parts if isinstance(part, ImagePart)]

    @classmethod
    def simple(cls, role: Literal["system", "user", "assistant"], text: str) -> ModelMessage:
        return cls(role=role, parts=[TextPart(text=text)])


class ToolSchema(BaseModel):
    """Function schema in the provider-neutral form."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ModelRequest(BaseModel):
    task_type: TaskType
    system: str = ""
    messages: list[ModelMessage] = Field(default_factory=list)
    tools: list[ToolSchema] = Field(default_factory=list)
    tool_choice: Literal["auto", "required", "none"] = "auto"
    response_schema: dict[str, Any] | None = None
    temperature: float = 0.2
    max_output_tokens: int | None = None
    timeout_s: float = 60.0
    meta: dict[str, Any] = Field(default_factory=dict)

    def has_images(self) -> bool:
        return any(message.images for message in self.messages)

    def needs_tools(self) -> bool:
        return self.tool_choice != "none" and bool(self.tools)


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    source: Literal["provider", "estimated"] = "provider"

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)


class ProviderErrorInfo(BaseModel):
    kind: str
    message: str
    status: int | None = None
    retry_after_s: float | None = None


class ModelResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: FinishReason = FinishReason.STOP
    usage: Usage = Field(default_factory=Usage)
    provider: str = ""
    model: str = ""
    routed_via: str | None = None
    latency_ms: int = 0
    raw_meta: dict[str, Any] = Field(default_factory=dict)
    error: ProviderErrorInfo | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class StreamEvent(BaseModel):
    """A single streaming delta."""

    type: Literal["text", "tool_call", "done", "error"]
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    error: ProviderErrorInfo | None = None
    finish_reason: FinishReason | None = None
