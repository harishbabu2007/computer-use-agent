"""Provider-neutral model layer.

Import the adapters/factory explicitly (`from models.factory import ...`) so that
testing the router does not import the OpenAI or Google SDKs.
"""

from models.base import (
    BaseModelProvider,
    Capabilities,
    ErrorKind,
    HealthStatus,
    HealthTracker,
    ProviderError,
)
from models.normalize import extract_json, sanitize_json_schema
from models.router import AllProvidersFailed, CallRecord, ModelRouter, Selection
from models.schemas import (
    FinishReason,
    ImagePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ProviderErrorInfo,
    StreamEvent,
    TaskType,
    TextPart,
    ToolCall,
    ToolResultMessage,
    ToolSchema,
    Usage,
)

__all__ = [
    "AllProvidersFailed",
    "BaseModelProvider",
    "CallRecord",
    "Capabilities",
    "ErrorKind",
    "FinishReason",
    "HealthStatus",
    "HealthTracker",
    "ImagePart",
    "ModelMessage",
    "ModelRequest",
    "ModelResponse",
    "ModelRouter",
    "ProviderError",
    "ProviderErrorInfo",
    "Selection",
    "StreamEvent",
    "TaskType",
    "TextPart",
    "ToolCall",
    "ToolResultMessage",
    "ToolSchema",
    "Usage",
    "extract_json",
    "sanitize_json_schema",
]
