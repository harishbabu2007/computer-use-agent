"""FreeLLMAPI adapter — OpenAI-compatible gateway with model routing upstream.

The gateway requires a `model` field. `FREELLMAPI_MODEL=auto` means "let the
router pick"; per-task suffixes (auto:fast / auto:smart / auto:reliable) tune the
choice without pinning a specific upstream model.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)

from config.defaults import FREELLMAPI_TASK_SUFFIX
from config.settings import Settings
from models.base import BaseModelProvider, Capabilities, ErrorKind, HealthStatus, ProviderError
from models.normalize import apply_response_schema_hint, normalize_finish_reason
from models.schemas import (
    FinishReason,
    ImagePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    StreamEvent,
    ToolCall,
    Usage,
)
from models.streaming import with_idle_timeout

log = logging.getLogger("agent.models.freellmapi")


class FreeLLMAPIProvider(BaseModelProvider):
    name = "freellmapi"
    # Vision = "the gateway can route images to a vision-capable upstream model".
    # If the pinned model cannot see, the gateway answers 422 no_vision_model and
    # the router falls back to Gemini.
    capabilities = Capabilities(
        vision=True,
        tools=True,
        streaming=True,
        json_schema=False,
        structured_prompt=True,
        max_context=None,
    )

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.freellmapi_base_url
        self._default_model = settings.freellmapi_model
        self._timeout = settings.freellmapi_timeout_s
        self._first_event_timeout = settings.freellmapi_first_event_timeout_s
        self._stream_idle_timeout = settings.model_stream_idle_timeout_s
        self._client = AsyncOpenAI(
            api_key=settings.freellmapi_api_key.get_secret_value(),
            base_url=self._base_url,
            timeout=self._timeout,
            max_retries=0,
            default_headers={"User-Agent": "local-computer-use-agent/0.1"},
        )

    # --- model choice -----------------------------------------------------
    def model_for(self, request: ModelRequest) -> str:
        override = request.meta.get("freellmapi_model")
        if override:
            return str(override)
        if self._default_model.startswith("auto"):
            if self._default_model == "auto":
                return FREELLMAPI_TASK_SUFFIX.get(request.task_type.value, "auto")
            return self._default_model
        return self._default_model

    # --- request mapping --------------------------------------------------
    def _to_openai_messages(self, request: ModelRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        system = (
            apply_response_schema_hint(request.system, request.response_schema)
            if request.response_schema
            else request.system
        )
        if system:
            messages.append({"role": "system", "content": system})
        for message in request.messages:
            messages.append(self._convert_message(message))
        return messages

    @staticmethod
    def _convert_message(message: ModelMessage) -> dict[str, Any]:
        if message.role == "tool" and message.tool_result is not None:
            return {
                "role": "tool",
                "tool_call_id": message.tool_result.tool_call_id,
                "content": message.tool_result.content,
            }
        if message.role == "assistant" and message.tool_calls:
            return {
                "role": "assistant",
                "content": message.text or None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    for call in message.tool_calls
                ],
            }
        if message.images:
            content: list[dict[str, Any]] = []
            if message.text:
                content.append({"type": "text", "text": message.text})
            for image in message.images:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": _data_url(image),
                            "detail": image.detail,
                        },
                    }
                )
            return {"role": message.role, "content": content}
        return {"role": message.role, "content": message.text}

    # --- generate ---------------------------------------------------------
    async def generate(self, request: ModelRequest) -> ModelResponse:
        started = time.perf_counter()
        model = self.model_for(request)
        payload = self._build_payload(request, model)
        try:
            async with asyncio.timeout(max(5.0, request.timeout_s)):
                raw = await self._client.chat.completions.with_raw_response.create(**payload)
            completion = raw.parse()
            headers = {k.lower(): v for k, v in dict(raw.headers).items()}
        except (APITimeoutError, TimeoutError) as exc:
            detail = _short(exc)
            message = f"request timed out: {detail}" if detail else "request timed out"
            raise ProviderError(ErrorKind.TIMEOUT, message, provider=self.name) from exc
        except APIConnectionError as exc:
            raise ProviderError(
                ErrorKind.PROVIDER_DOWN,
                f"cannot reach {self._base_url}: {exc}",
                provider=self.name,
            ) from exc
        except AuthenticationError as exc:
            raise ProviderError(
                ErrorKind.AUTH,
                "FreeLLMAPI rejected the API key (401). Check FREELLMAPI_API_KEY.",
                provider=self.name,
                status=401,
            ) from exc
        except PermissionDeniedError as exc:
            raise ProviderError(
                ErrorKind.AUTH, f"permission denied: {exc}", provider=self.name, status=403
            ) from exc
        except RateLimitError as exc:
            raise ProviderError(
                ErrorKind.RATE_LIMIT,
                f"rate limited: {_short(exc)}",
                provider=self.name,
                status=429,
                retry_after_s=_retry_after(exc, default=None),
            ) from exc
        except BadRequestError as exc:
            raise _map_bad_request(exc, self.name) from exc
        except APIStatusError as exc:
            raise _map_status_error(exc, self.name) from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        choice = completion.choices[0] if completion.choices else None
        if choice is None:
            raise ProviderError(
                ErrorKind.UNKNOWN, "gateway returned no choices", provider=self.name
            )

        text = choice.message.content or ""
        tool_calls: list[ToolCall] = []
        for call in choice.message.tool_calls or []:
            raw_args = call.function.arguments or "{}"
            tool_calls.append(
                ToolCall(
                    id=call.id or f"freellmapi-{uuid.uuid4().hex[:10]}",
                    name=call.function.name,
                    arguments=_parse_arguments(raw_args),
                    raw_arguments=raw_args,
                )
            )

        finish = normalize_finish_reason(choice.finish_reason)
        usage = completion.usage
        return ModelResponse(
            text=text,
            tool_calls=tool_calls,
            finish_reason=FinishReason(finish),
            usage=Usage(
                prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                source="provider" if usage else "estimated",
            ),
            provider=self.name,
            model=model,
            routed_via=headers.get("x-routed-via"),
            latency_ms=latency_ms,
            raw_meta={
                "fallback_attempts": headers.get("x-fallback-attempts"),
                "fallback_trail": headers.get("x-fallback-trail"),
                "request_id": headers.get("x-request-id"),
            },
        )

    def _build_payload(self, request: ModelRequest, model: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._to_openai_messages(request),
            "temperature": request.temperature,
        }
        if request.max_output_tokens:
            payload["max_tokens"] = request.max_output_tokens
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]
            payload["tool_choice"] = request.tool_choice
        return payload

    # --- streaming --------------------------------------------------------
    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        model = self.model_for(request)
        payload = self._build_payload(request, model)
        payload["stream"] = True
        buffer: dict[int, dict[str, Any]] = {}
        finish: str | None = None
        first_event_timeout = max(1.0, min(self._first_event_timeout, request.timeout_s))
        try:
            async with asyncio.timeout(first_event_timeout):
                stream = await self._client.chat.completions.create(**payload)
            async for chunk in with_idle_timeout(
                stream,
                idle_timeout_s=self._stream_idle_timeout,
                first_event_timeout_s=first_event_timeout,
                provider=self.name,
            ):
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish = choice.finish_reason
                delta = choice.delta
                if delta and delta.content:
                    yield StreamEvent(type="text", text=delta.content)
                for call in (delta.tool_calls or []) if delta else []:
                    entry = buffer.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                    if call.id:
                        entry["id"] = call.id
                    if call.function and call.function.name:
                        entry["name"] += call.function.name
                    if call.function and call.function.arguments:
                        entry["arguments"] += call.function.arguments
        except Exception as exc:
            yield StreamEvent(type="error", error=_classify_exception(exc, self.name).as_info())
            return

        calls = [
            ToolCall(
                id=entry["id"] or f"freellmapi-{uuid.uuid4().hex[:10]}",
                name=entry["name"],
                arguments=_parse_arguments(entry["arguments"]),
                raw_arguments=entry["arguments"] or None,
            )
            for entry in buffer.values()
            if entry["name"]
        ]
        with_calls = bool(calls)
        finish_reason = (
            FinishReason.TOOL_CALLS if with_calls else FinishReason(normalize_finish_reason(finish))
        )
        yield StreamEvent(
            type="tool_call" if with_calls else "done",
            tool_calls=calls,
            finish_reason=finish_reason,
        )

    # --- health -----------------------------------------------------------
    async def health_check(self) -> HealthStatus:
        started = time.perf_counter()
        try:
            async with asyncio.timeout(12.0):
                models = await self._client.models.list()
            count = len(getattr(models, "data", []) or [])
            latency = int((time.perf_counter() - started) * 1000)
            return HealthStatus(
                ok=True,
                detail=f"{self._base_url} reachable, {count} models",
                latency_ms=latency,
            )
        except Exception as exc:
            return HealthStatus(ok=False, detail=_classify_exception(exc, self.name).message)

    async def aclose(self) -> None:
        await self._client.close()


def _data_url(image: ImagePart) -> str:
    return f"data:{image.mime_type};base64,{base64.b64encode(image.data).decode('ascii')}"


def _parse_arguments(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {}


def _short(exc: Exception) -> str:
    return str(exc).replace("\n", " ")[:300]


def _retry_after(exc: Exception, default: float | None = 30.0) -> float | None:
    response = getattr(exc, "response", None)
    if response is not None:
        header = response.headers.get("retry-after") if hasattr(response, "headers") else None
        if header:
            try:
                return float(header)
            except ValueError:
                return default
    return default


def _body_code(exc: Exception) -> str | None:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return str(error.get("code") or error.get("type") or "") or None
        return str(body.get("code") or "") or None
    return None


def _map_bad_request(exc: BadRequestError, provider: str) -> ProviderError:
    code = _body_code(exc)
    message = _short(exc)
    if code and "vision" in code:
        return ProviderError(
            ErrorKind.UNSUPPORTED_CAPABILITY,
            f"gateway has no vision-capable model available ({code})",
            provider=provider,
            status=400,
        )
    lowered = message.lower()
    if "model" in lowered and ("not found" in lowered or "unknown" in lowered):
        return ProviderError(
            ErrorKind.BAD_REQUEST,
            f"unknown model/profile at gateway: {message}",
            provider=provider,
            status=400,
        )
    return ProviderError(ErrorKind.BAD_REQUEST, message, provider=provider, status=400)


def _map_status_error(exc: APIStatusError, provider: str) -> ProviderError:
    status = getattr(exc, "status_code", None)
    message = _short(exc)
    if status == 429:
        return ProviderError(
            ErrorKind.RATE_LIMIT,
            message,
            provider=provider,
            status=429,
            retry_after_s=_retry_after(exc),
        )
    if status in (401, 403):
        return ProviderError(ErrorKind.AUTH, message, provider=provider, status=status)
    if status == 402:
        return ProviderError(ErrorKind.QUOTA_EXHAUSTED, message, provider=provider, status=402)
    if status and status >= 500:
        return ProviderError(ErrorKind.TRANSIENT, message, provider=provider, status=status)
    return ProviderError(ErrorKind.UNKNOWN, message, provider=provider, status=status)


def _classify_exception(exc: Exception, provider: str) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, (APITimeoutError, TimeoutError)):
        detail = _short(exc)
        message = detail if detail else "request timed out (gateway did not respond in time)"
        return ProviderError(ErrorKind.TIMEOUT, message, provider=provider)
    if isinstance(exc, APIConnectionError):
        return ProviderError(ErrorKind.PROVIDER_DOWN, _short(exc), provider=provider)
    if isinstance(exc, APIStatusError):
        return _map_status_error(exc, provider)
    return ProviderError(ErrorKind.UNKNOWN, _short(exc), provider=provider)
