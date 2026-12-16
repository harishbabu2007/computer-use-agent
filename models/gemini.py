"""Google Gemini adapter (official google-genai SDK).

Uses the async client, native function declarations (automatic function calling
disabled — the agent owns tool execution), inline image parts and JSON-schema
structured output.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config.settings import Settings
from models.base import BaseModelProvider, Capabilities, ErrorKind, HealthStatus, ProviderError
from models.schemas import (
    FinishReason,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StreamEvent,
    ToolCall,
    Usage,
)
from models.streaming import with_idle_timeout

log = logging.getLogger("agent.models.gemini")

# Documented Gemini 3 placeholder for functionCall parts that were not produced
# by Gemini itself (for example tool calls made by FreeLLMAPI).
_UNSIGNED_CALL_SIGNATURE = b"skip_thought_signature_validator"


class GeminiProvider(BaseModelProvider):
    name = "gemini"
    capabilities = Capabilities(
        vision=True, tools=True, streaming=True, json_schema=True, max_context=1_000_000
    )

    def __init__(self, settings: Settings) -> None:
        self._model = settings.gemini_model
        self._fallback_model = settings.gemini_fallback_model
        self._stream_idle_timeout = settings.model_stream_idle_timeout_s
        self._client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
        self._using_fallback = False

    @property
    def model(self) -> str:
        return self._fallback_model if self._using_fallback else self._model

    def model_for(self, request: ModelRequest) -> str:
        override = request.meta.get("gemini_model")
        return str(override) if override else self.model

    # --- mapping ----------------------------------------------------------
    def _to_contents(self, messages: list[ModelMessage]) -> list[types.Content]:
        """Map provider-neutral history onto Gemini contents.

        Gemini 3 rejects function-call parts without a thought signature. Tool
        calls made by another provider (for example FreeLLMAPI) carry no
        signature, so we replay them as native functionCall/functionResponse
        parts with Google's documented ``skip_thought_signature_validator``
        placeholder. Replaying them as plain assistant text made Gemini imitate
        that wording as a fake final answer instead of calling a tool.
        """
        contents: list[types.Content] = []
        native_call_ids: set[str] = set()
        for message in messages:
            if message.role == "system":
                continue  # system_instruction is set on the config
            if message.role == "tool" and message.tool_result is not None:
                result = message.tool_result
                if result.tool_call_id in native_call_ids:
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_function_response(
                                    name=result.name,
                                    response={"result": result.content},
                                )
                            ],
                        )
                    )
                else:
                    # An orphan result with no reconstructed call cannot be a
                    # native functionResponse; keep it as plain user context.
                    contents.append(
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text=(
                                        "Tool result from earlier context for "
                                        f"'{result.name}': {result.content}"
                                    )
                                )
                            ],
                        )
                    )
                continue
            parts: list[types.Part] = []
            for block in message.parts:
                if getattr(block, "type", None) == "text" and block.text:
                    parts.append(types.Part.from_text(text=block.text))
                elif getattr(block, "type", None) == "image":
                    parts.append(types.Part.from_bytes(data=block.data, mime_type=block.mime_type))
            calls = list(message.tool_calls)
            has_signed_call = any(call.signature for call in calls)
            dummy_assigned = False
            for call in calls:
                native_call_ids.add(call.id)
                signature = _decode_signature(call.signature)
                if signature is None and not has_signed_call and not dummy_assigned:
                    # First call in a foreign tool-call step needs a placeholder
                    # signature; parallel siblings may stay unsigned.
                    signature = _UNSIGNED_CALL_SIGNATURE
                    dummy_assigned = True
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(name=call.name, args=call.arguments),
                        thought_signature=signature,
                    )
                )
            if not parts:
                continue
            contents.append(
                types.Content(role="model" if message.role == "assistant" else "user", parts=parts)
            )
        return contents

    def _to_tools(self, request: ModelRequest) -> list[types.Tool] | None:
        if not request.tools:
            return None
        declarations = [
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.parameters,
            )
            for tool in request.tools
        ]
        return [types.Tool(function_declarations=declarations)]

    def _build_config(self, request: ModelRequest) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {"temperature": request.temperature}
        if request.system:
            kwargs["system_instruction"] = request.system
        if request.max_output_tokens:
            kwargs["max_output_tokens"] = request.max_output_tokens
        tools = self._to_tools(request)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_config"] = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY" if request.tool_choice == "required" else "AUTO"
                )
            )
            kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                disable=True
            )
        elif request.response_schema is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_schema"] = request.response_schema
        return types.GenerateContentConfig(**kwargs)

    def _can_auto_fallback(self, request: ModelRequest) -> bool:
        return not self._using_fallback and not request.meta.get("gemini_model")

    # --- generate ---------------------------------------------------------
    async def generate(self, request: ModelRequest) -> ModelResponse:
        started = time.perf_counter()
        for attempt in range(2):
            model = self.model_for(request)
            try:
                async with asyncio.timeout(max(5.0, request.timeout_s)):
                    response = await self._client.aio.models.generate_content(
                        model=model,
                        contents=self._to_contents(request.messages),
                        config=self._build_config(request),
                    )
            except Exception as exc:
                error = self._classify(exc)
                if (
                    attempt == 0
                    and error.kind is ErrorKind.QUOTA_EXHAUSTED
                    and self._can_auto_fallback(request)
                ):
                    self.use_fallback_model()
                    continue
                raise error from exc

            latency_ms = int((time.perf_counter() - started) * 1000)
            return self._parse_response(response, model, latency_ms)
        raise ProviderError(ErrorKind.QUOTA_EXHAUSTED, "Gemini quota exhausted", provider=self.name)

    def _parse_response(
        self, response: types.GenerateContentResponse, model: str, latency_ms: int
    ) -> ModelResponse:
        candidates = response.candidates or []
        if not candidates:
            blocked = getattr(response, "prompt_feedback", None)
            raise ProviderError(
                ErrorKind.CONTENT_BLOCKED,
                f"no candidates returned (block_reason={getattr(blocked, 'block_reason', None)})",
                provider=self.name,
            )
        candidate = candidates[0]
        parts = list(getattr(candidate.content, "parts", None) or []) if candidate.content else []
        text_parts = [
            part.text
            for part in parts
            if getattr(part, "text", None) and not getattr(part, "thought", False)
        ]
        tool_calls: list[ToolCall] = []
        for part in parts:
            call = getattr(part, "function_call", None)
            if not call:
                continue
            tool_calls.append(
                ToolCall(
                    id=f"gemini-{uuid.uuid4().hex[:12]}",
                    name=call.name or "",
                    arguments=dict(call.args or {}),
                    signature=_encode_signature(getattr(part, "thought_signature", None)),
                )
            )

        raw_finish = getattr(candidate, "finish_reason", None)
        finish_name = getattr(raw_finish, "name", str(raw_finish or "")).upper()
        if tool_calls:
            finish_reason = FinishReason.TOOL_CALLS
        elif finish_name == "STOP":
            finish_reason = FinishReason.STOP
        elif finish_name == "MAX_TOKENS":
            finish_reason = FinishReason.LENGTH
        elif finish_name in {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"}:
            finish_reason = FinishReason.CONTENT_FILTER
        else:
            finish_reason = FinishReason.UNKNOWN

        usage_meta = getattr(response, "usage_metadata", None)
        return ModelResponse(
            text="".join(text_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=Usage(
                prompt_tokens=getattr(usage_meta, "prompt_token_count", None),
                completion_tokens=getattr(usage_meta, "candidates_token_count", None),
                source="provider" if usage_meta else "estimated",
            ),
            provider=self.name,
            model=model,
            latency_ms=latency_ms,
            raw_meta={"finish_reason_raw": str(raw_finish)},
        )

    # --- streaming --------------------------------------------------------
    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        for attempt in range(2):
            model = self.model_for(request)
            tool_calls: list[ToolCall] = []
            finish_name = ""
            emitted = False
            try:
                async with asyncio.timeout(max(5.0, request.timeout_s)):
                    stream = await self._client.aio.models.generate_content_stream(
                        model=model,
                        contents=self._to_contents(request.messages),
                        config=self._build_config(request),
                    )
                async for chunk in with_idle_timeout(
                    stream,
                    idle_timeout_s=self._stream_idle_timeout,
                    first_event_timeout_s=max(5.0, request.timeout_s),
                    provider=self.name,
                ):
                    candidates = chunk.candidates or []
                    if candidates:
                        candidate = candidates[0]
                        raw_finish = getattr(candidate, "finish_reason", None)
                        if raw_finish is not None:
                            finish_name = getattr(raw_finish, "name", str(raw_finish))
                        parts = (
                            list(getattr(candidate.content, "parts", None) or [])
                            if candidate.content
                            else []
                        )
                        for part in parts:
                            if getattr(part, "text", None) and not getattr(part, "thought", False):
                                emitted = True
                                yield StreamEvent(type="text", text=part.text)
                            if getattr(part, "function_call", None):
                                tool_calls.append(
                                    ToolCall(
                                        id=f"gemini-{uuid.uuid4().hex[:12]}",
                                        name=part.function_call.name or "",
                                        arguments=dict(part.function_call.args or {}),
                                        signature=_encode_signature(
                                            getattr(part, "thought_signature", None)
                                        ),
                                    )
                                )
            except Exception as exc:
                error = self._classify(exc)
                if (
                    attempt == 0
                    and error.kind is ErrorKind.QUOTA_EXHAUSTED
                    and not emitted
                    and not tool_calls
                    and self._can_auto_fallback(request)
                ):
                    self.use_fallback_model()
                    continue
                yield StreamEvent(type="error", error=error.as_info())
                return

            if tool_calls:
                yield StreamEvent(
                    type="tool_call", tool_calls=tool_calls, finish_reason=FinishReason.TOOL_CALLS
                )
            else:
                finish = (
                    FinishReason.STOP
                    if finish_name.upper() in {"STOP", ""}
                    else FinishReason.UNKNOWN
                )
                yield StreamEvent(type="done", finish_reason=finish)
            return

    # --- health -----------------------------------------------------------
    async def health_check(self) -> HealthStatus:
        started = time.perf_counter()
        try:
            async with asyncio.timeout(12.0):
                model = await self._client.aio.models.get(model=self._model)
            latency = int((time.perf_counter() - started) * 1000)
            name = getattr(model, "name", self._model)
            return HealthStatus(ok=True, detail=f"{name} available", latency_ms=latency)
        except Exception as exc:
            if isinstance(exc, AttributeError):
                return HealthStatus(ok=True, detail=f"{self._model} configured (no metadata probe)")
            return HealthStatus(ok=False, detail=self._classify(exc).message)

    async def aclose(self) -> None:
        with suppress(Exception):  # pragma: no cover - best effort
            await self._client.aio.aclose()

    # --- errors -----------------------------------------------------------
    def _classify(self, exc: Exception) -> ProviderError:
        if isinstance(exc, ProviderError):
            return exc
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            detail = str(exc).strip() or "Gemini request timed out"
            return ProviderError(ErrorKind.TIMEOUT, detail[:300], provider=self.name)
        code = _status_code(exc)
        raw = str(exc).replace("\n", " ")
        compact = raw.lower().replace("_", "").replace(" ", "")
        message = raw[:300]
        if code == 429 or "RESOURCE_EXHAUSTED" in raw:
            daily = "perday" in compact or "daily" in raw.lower() or "freetierrequests" in compact
            kind = ErrorKind.QUOTA_EXHAUSTED if daily else ErrorKind.RATE_LIMIT
            retry_after = _retry_after_seconds(raw) if daily else 60.0
            return ProviderError(
                kind,
                f"Gemini quota/rate limit: {message}",
                provider=self.name,
                status=code or 429,
                retry_after_s=retry_after,
            )
        if code in (401, 403) or "API key" in message:
            return ProviderError(
                ErrorKind.AUTH,
                "Gemini rejected the API key. Check GEMINI_API_KEY.",
                provider=self.name,
                status=code,
            )
        if code == 404:
            return ProviderError(
                ErrorKind.BAD_REQUEST,
                f"Gemini model not found (check GEMINI_MODEL): {message}",
                provider=self.name,
                status=404,
            )
        if code == 400:
            lowered = message.lower()
            if "safety" in lowered or "blocked" in lowered:
                return ProviderError(
                    ErrorKind.CONTENT_BLOCKED, message, provider=self.name, status=400
                )
            return ProviderError(ErrorKind.BAD_REQUEST, message, provider=self.name, status=400)
        if code and code >= 500:
            return ProviderError(ErrorKind.TRANSIENT, message, provider=self.name, status=code)
        return ProviderError(ErrorKind.UNKNOWN, message, provider=self.name, status=code)

    def use_fallback_model(self) -> None:
        """Switch to GEMINI_FALLBACK_MODEL after quota exhaustion."""
        if not self._using_fallback:
            log.warning("Gemini switching to fallback model %s", self._fallback_model)
            self._using_fallback = True


def _retry_after_seconds(message: str) -> float:
    """Parse Gemini's 'Please retry in 18h55m8.3s' hint (daily quota)."""
    match = re.search(
        r"retry in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?",
        message,
        flags=re.IGNORECASE,
    )
    if not match or not any(match.groups()):
        return 3600.0
    hours, minutes, seconds = (float(part or 0.0) for part in match.groups())
    return max(60.0, hours * 3600.0 + minutes * 60.0 + seconds)


def _encode_signature(value: Any) -> str | None:
    """Base64 the SDK's bytes signature so it can travel in the typed IR."""
    if value is None:
        return None
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    return str(value)


def _decode_signature(value: str | None) -> bytes | None:
    if not value:
        return None
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        return value.encode("utf-8")


def _status_code(exc: Exception) -> int | None:
    for attribute in ("code", "status_code", "status"):
        raw = getattr(exc, attribute, None)
        if isinstance(raw, int):
            return raw
    if isinstance(exc, genai_errors.APIError):
        try:
            return int(exc.code)
        except (TypeError, ValueError):
            return None
    return None
