"""Model layer: schema sanitising, JSON repair, routing and fallback."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from models.base import BaseModelProvider, Capabilities, ErrorKind, HealthStatus, ProviderError
from models.normalize import extract_json, sanitize_json_schema
from models.router import AllProvidersFailed, CallRecord, ModelRouter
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
    ToolSchema,
)
from tests.conftest import make_settings

# ---------------------------------------------------------------------------
# Schema sanitising
# ---------------------------------------------------------------------------


def test_sanitize_inlines_refs_and_optional_fields():
    schema = {
        "type": "object",
        "$defs": {
            "Action": {
                "type": "object",
                "properties": {
                    "kind": {"enum": ["click", "type"]},
                    "note": {"type": "string", "x-internal": True},
                },
                "required": ["kind"],
            }
        },
        "properties": {
            "action": {"$ref": "#/$defs/Action"},
            "reason": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "additionalProperties": False,
    }
    cleaned = sanitize_json_schema(schema)

    assert "$defs" not in cleaned
    action = cleaned["properties"]["action"]
    assert action["type"] == "object"
    assert action["properties"]["kind"]["enum"] == ["click", "type"]
    assert "x-internal" not in action["properties"]["note"]
    reason = cleaned["properties"]["reason"]
    assert reason == {"type": "string", "nullable": True}
    assert cleaned["type"] == "object"


def test_sanitize_survives_recursive_and_empty_schemas():
    recursive = {
        "type": "object",
        "properties": {"child": {"$ref": "#/definitions/Node"}},
        "definitions": {
            "Node": {
                "type": "object",
                "properties": {"child": {"$ref": "#/definitions/Node"}},
            }
        },
    }
    cleaned = sanitize_json_schema(recursive)
    assert cleaned["type"] == "object"

    empty = sanitize_json_schema(None)
    assert empty == {"type": "object", "properties": {}}


def test_extract_json_handles_fences_prose_and_trailing_commas():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert extract_json('Sure, here you go: {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    assert extract_json('{"a": 1, "b": [2, 3,],}') == {"a": 1, "b": [2, 3]}
    assert extract_json("no json here") is None
    assert extract_json('["not", "an", "object"]') is None
    assert extract_json("") is None


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeProvider(BaseModelProvider):
    def __init__(
        self,
        name: str,
        *,
        capabilities: Capabilities | None = None,
        response: ModelResponse | None = None,
        error: ProviderError | None = None,
        events: list[StreamEvent] | None = None,
        stream_error: ProviderErrorInfo | None = None,
    ) -> None:
        self.name = name
        self.capabilities = capabilities or Capabilities(
            vision=False, tools=True, streaming=True, structured_prompt=True
        )
        self._response = response
        self._error = error
        self._events = events or [StreamEvent(type="text", text="hello"), StreamEvent(type="done")]
        self._stream_error = stream_error
        self.calls: list[ModelRequest] = []
        self.stream_calls = 0
        self.closed = False

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.calls.append(request)
        if self._error is not None:
            raise self._error
        return self._response or ModelResponse(text=f"{self.name} answer", provider=self.name)

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        self.stream_calls += 1
        if self._stream_error is not None:
            yield StreamEvent(type="error", error=self._stream_error)
            return
        for event in self._events:
            yield event

    async def health_check(self) -> HealthStatus:
        return HealthStatus(ok=True, detail="fake")

    async def aclose(self) -> None:
        self.closed = True


class Clock:
    """Deterministic monotonic clock for cooldown tests."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def build_router(
    providers: dict[str, BaseModelProvider],
    settings,
    *,
    clock: Clock | None = None,
    recorder=None,
) -> ModelRouter:
    return ModelRouter(providers, settings=settings, clock=clock or Clock(), recorder=recorder)


def _settings(tmp_path, **overrides):
    return make_settings(tmp_path, **overrides)


def vision_request() -> ModelRequest:
    return ModelRequest(
        task_type=TaskType.VISION,
        messages=[
            ModelMessage(
                role="user",
                parts=[
                    TextPart(text="what is on screen?"),
                    ImagePart(data=b"\xff\xd8fake", mime_type="image/jpeg"),
                ],
            )
        ],
    )


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_vision_request_never_reaches_non_vision_provider(tmp_path):
    blind = FakeProvider("freellmapi", capabilities=Capabilities(vision=False, tools=True))
    sighted = FakeProvider("gemini", capabilities=Capabilities(vision=True, tools=True))
    router = ModelRouter({"freellmapi": blind, "gemini": sighted}, settings=_settings(tmp_path))

    assert router.candidates(vision_request()) == ["gemini"]
    assert any(s.provider == "freellmapi" for s in router.last_skipped)

    response = asyncio.run(router.generate(vision_request()))
    assert response.provider == "gemini"
    assert blind.calls == []


def test_tool_requests_skip_providers_without_tool_support(tmp_path):
    no_tools = FakeProvider("freellmapi", capabilities=Capabilities(tools=False))
    tools = FakeProvider("gemini", capabilities=Capabilities(tools=True))
    router = ModelRouter({"freellmapi": no_tools, "gemini": tools}, settings=_settings(tmp_path))

    request = ModelRequest(
        task_type=TaskType.ACTION_SELECTION,
        messages=[ModelMessage.simple("user", "click login")],
        tools=[ToolSchema(name="desktop_click", description="click", parameters={})],
    )
    assert router.candidates(request) == ["gemini"]
    assert no_tools.calls == []


def test_structured_requests_reach_prompt_schema_provider(tmp_path):
    prompt_schema = FakeProvider(
        "freellmapi", capabilities=Capabilities(tools=True, structured_prompt=True)
    )
    router = ModelRouter({"freellmapi": prompt_schema}, settings=_settings(tmp_path))
    request = ModelRequest(
        task_type=TaskType.SUMMARIZATION,
        messages=[ModelMessage.simple("user", "summarise")],
        response_schema={"type": "object", "properties": {"summary": {"type": "string"}}},
    )
    assert router.candidates(request) == ["freellmapi"]


# ---------------------------------------------------------------------------
# Fallback, recording, cooldown
# ---------------------------------------------------------------------------


async def test_fallback_on_retryable_error(tmp_path):
    failing = FakeProvider(
        "freellmapi",
        error=ProviderError(ErrorKind.TIMEOUT, "upstream timed out", provider="freellmapi"),
    )
    backup = FakeProvider(
        "gemini",
        response=ModelResponse(
            text="from backup", provider="gemini", model="gemini-3.8-flash", latency_ms=42
        ),
        capabilities=Capabilities(vision=True, tools=True),
    )
    records: list[CallRecord] = []
    router = ModelRouter(
        {"freellmapi": failing, "gemini": backup},
        settings=_settings(tmp_path),
        recorder=records.append,
    )

    request = ModelRequest(task_type=TaskType.CHAT, messages=[ModelMessage.simple("user", "hi")])
    response = await router.generate(request, session_id="s1", task_id="t1")

    assert response.provider == "gemini"
    assert len(failing.calls) == 1
    assert [record.provider for record in records] == ["freellmapi", "gemini"]
    assert records[0].status == "error"
    assert records[0].error_kind == ErrorKind.TIMEOUT.value
    assert records[-1].provider == "gemini"
    assert records[-1].session_id == "s1"
    assert records[-1].status == "ok"


async def test_all_providers_failed_preserves_errors(tmp_path):
    first = FakeProvider(
        "freellmapi", error=ProviderError(ErrorKind.PROVIDER_DOWN, "down", provider="freellmapi")
    )
    second = FakeProvider(
        "gemini", error=ProviderError(ErrorKind.AUTH, "bad key", provider="gemini")
    )
    router = ModelRouter({"freellmapi": first, "gemini": second}, settings=_settings(tmp_path))

    with pytest.raises(AllProvidersFailed) as excinfo:
        await router.generate(
            ModelRequest(task_type=TaskType.CHAT, messages=[ModelMessage.simple("user", "hi")])
        )
    kinds = {err.kind for err in excinfo.value.errors}
    assert kinds == {ErrorKind.PROVIDER_DOWN, ErrorKind.AUTH}
    assert "freellmapi" in str(excinfo.value)


async def test_failure_puts_provider_on_cooldown(tmp_path):
    clock = Clock()
    flaky = FakeProvider(
        "freellmapi",
        error=ProviderError(
            ErrorKind.RATE_LIMIT, "slow down", provider="freellmapi", retry_after_s=30.0
        ),
    )
    backup = FakeProvider("gemini")
    router = ModelRouter(
        {"freellmapi": flaky, "gemini": backup},
        settings=_settings(tmp_path),
        clock=clock,
    )
    request = ModelRequest(
        task_type=TaskType.CHAT,
        messages=[ModelMessage.simple("user", "hi")],
    )

    first = await router.generate(request)
    assert first.provider == "gemini"
    assert len(flaky.calls) == 1

    # Cooling down: the healthy provider is used and the flaky one is skipped.
    second = await router.generate(request)
    assert second.provider == "gemini"
    assert len(flaky.calls) == 1
    assert router.candidates(request) == ["gemini"]

    # ...until the cooldown expires.
    clock.advance(31.0)
    assert router.candidates(request) == ["freellmapi", "gemini"]


async def test_timeout_cooldown_is_brief_and_last_resort_tries_soonest(tmp_path):
    clock = Clock()
    first_down = FakeProvider(
        "freellmapi",
        error=ProviderError(
            ErrorKind.TIMEOUT, "gateway slow", provider="freellmapi", retry_after_s=30.0
        ),
    )
    second_down = FakeProvider(
        "gemini",
        error=ProviderError(
            ErrorKind.TIMEOUT, "gemini slow", provider="gemini", retry_after_s=10.0
        ),
    )
    router = ModelRouter(
        {"freellmapi": first_down, "gemini": second_down},
        settings=_settings(tmp_path),
        clock=clock,
    )
    request = ModelRequest(
        task_type=TaskType.ACTION_SELECTION,
        messages=[ModelMessage.simple("user", "open chrome")],
    )

    with pytest.raises(AllProvidersFailed):
        await router.generate(request)
    assert len(first_down.calls) == 1
    assert len(second_down.calls) == 1
    assert router.candidates(request) == []

    # Every capable provider is cooling down. Instead of returning an empty
    # response, retry the one whose cooldown ends soonest (gemini here).
    clock.advance(1.0)
    with pytest.raises(AllProvidersFailed):
        await router.generate(request)
    assert len(first_down.calls) == 1
    assert len(second_down.calls) == 2

    # Once the shorter cooldown expires it is a normal candidate again.
    clock.advance(10.0)
    assert router.candidates(request) == ["gemini"]


async def test_single_timeout_uses_twenty_second_cooldown(tmp_path):
    clock = Clock()
    slow = FakeProvider(
        "freellmapi",
        error=ProviderError(ErrorKind.TIMEOUT, "gateway did not answer", provider="freellmapi"),
    )
    router = ModelRouter({"freellmapi": slow}, settings=_settings(tmp_path), clock=clock)
    request = ModelRequest(
        task_type=TaskType.ACTION_SELECTION,
        messages=[ModelMessage.simple("user", "open chrome")],
    )

    with pytest.raises(AllProvidersFailed):
        await router.generate(request)
    assert router.health()["freellmapi"].cooldown_until == clock.now + 20.0
    assert router.candidates(request) == []

    # Even with the sole provider cooling, a retry is attempted rather than
    # ending the turn with an empty response.
    clock.advance(21.0)
    assert router.candidates(request) == ["freellmapi"]


async def test_stream_with_no_capable_provider_raises_instead_of_empty(tmp_path):
    first = FakeProvider("freellmapi")
    second = FakeProvider("gemini")
    router = ModelRouter({"freellmapi": first, "gemini": second}, settings=_settings(tmp_path))

    with pytest.raises(AllProvidersFailed):
        async for _ in router.stream(vision_request()):
            pass


async def test_stream_error_keeps_retry_after_cooldown(tmp_path):
    clock = Clock()
    provider = FakeProvider(
        "freellmapi",
        stream_error=ProviderErrorInfo(
            kind=ErrorKind.RATE_LIMIT.value, message="slow down", retry_after_s=42.0
        ),
    )
    router = ModelRouter({"freellmapi": provider}, settings=_settings(tmp_path), clock=clock)
    request = ModelRequest(
        task_type=TaskType.ACTION_SELECTION,
        messages=[ModelMessage.simple("user", "open classroom")],
    )

    with pytest.raises(AllProvidersFailed):
        async for _ in router.stream(request):
            pass

    assert router.health()["freellmapi"].cooldown_until == clock.now + 42.0


async def test_capability_rejection_does_not_cool_down(tmp_path):
    class Unsupported(FakeProvider):
        async def generate(self, request: ModelRequest) -> ModelResponse:
            self.calls.append(request)
            raise ProviderError(
                ErrorKind.UNSUPPORTED_CAPABILITY, "no vision models", provider=self.name
            )

    provider = Unsupported("freellmapi", capabilities=Capabilities(vision=True, tools=True))
    router = ModelRouter({"freellmapi": provider}, settings=_settings(tmp_path))
    request = ModelRequest(task_type=TaskType.CHAT, messages=[ModelMessage.simple("user", "hi")])
    with pytest.raises(AllProvidersFailed):
        await router.generate(request)
    assert router.health()["freellmapi"].cooldown_until == 0.0


async def test_error_records_are_written(tmp_path):
    failing = FakeProvider(
        "freellmapi", error=ProviderError(ErrorKind.TRANSIENT, "boom", provider="freellmapi")
    )
    records: list[CallRecord] = []
    router = ModelRouter(
        {"freellmapi": failing}, settings=_settings(tmp_path), recorder=records.append
    )
    with pytest.raises(AllProvidersFailed):
        await router.generate(
            ModelRequest(task_type=TaskType.CHAT, messages=[ModelMessage.simple("user", "hi")]),
            session_id="s",
            task_id="t",
        )
    assert router.health()["freellmapi"].failures == 1
    assert len(records) == 1
    assert records[0].status == "error"
    assert records[0].error_kind == ErrorKind.TRANSIENT.value


async def test_unexpected_exception_is_wrapped(tmp_path):
    class Exploding(FakeProvider):
        async def generate(self, request: ModelRequest) -> ModelResponse:
            raise AttributeError("sdk changed shape")

    router = ModelRouter({"freellmapi": Exploding("freellmapi")}, settings=_settings(tmp_path))
    with pytest.raises(AllProvidersFailed) as excinfo:
        await router.generate(
            ModelRequest(task_type=TaskType.CHAT, messages=[ModelMessage.simple("user", "hi")])
        )
    assert excinfo.value.errors[0].kind is ErrorKind.UNKNOWN


# ---------------------------------------------------------------------------
# Structured output best effort
# ---------------------------------------------------------------------------


async def test_structured_output_is_parsed_for_prompt_only_providers(tmp_path):
    provider = FakeProvider(
        "freellmapi",
        capabilities=Capabilities(tools=True, structured_prompt=True),
        response=ModelResponse(
            text='```json\n{"summary": "done", "steps": ["a"]}\n```', provider="freellmapi"
        ),
    )
    router = ModelRouter({"freellmapi": provider}, settings=_settings(tmp_path))
    response = await router.generate(
        ModelRequest(
            task_type=TaskType.SUMMARIZATION,
            messages=[ModelMessage.simple("user", "summarise")],
            response_schema={"type": "object", "properties": {"summary": {"type": "string"}}},
        ),
        session_id="s",
    )
    assert response.raw_meta["structured"] == {"summary": "done", "steps": ["a"]}


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


async def collect(router: ModelRouter, request: ModelRequest) -> list[StreamEvent]:
    return [event async for event in router.stream(request)]


async def test_stream_falls_back_before_first_text(tmp_path):
    broken = FakeProvider(
        "freellmapi",
        stream_error=ProviderErrorInfo(kind=ErrorKind.PROVIDER_DOWN.value, message="down"),
    )
    backup = FakeProvider(
        "gemini",
        events=[
            StreamEvent(type="text", text="hi"),
            StreamEvent(type="done", finish_reason=FinishReason.STOP),
        ],
        capabilities=Capabilities(vision=True, tools=True, streaming=True),
    )
    router = ModelRouter({"freellmapi": broken, "gemini": backup}, settings=_settings(tmp_path))

    events = await collect(
        router, ModelRequest(task_type=TaskType.CHAT, messages=[ModelMessage.simple("user", "hi")])
    )
    assert [e.type for e in events] == ["text", "done"]
    assert backup.stream_calls == 1


async def test_stream_does_not_duplicate_after_partial_output(tmp_path):
    partial = FakeProvider(
        "freellmapi",
        events=[
            StreamEvent(type="text", text="Half an ans"),
            StreamEvent(
                type="error",
                error=ProviderErrorInfo(kind=ErrorKind.TRANSIENT.value, message="dropped"),
            ),
        ],
    )
    backup = FakeProvider(
        "gemini",
        events=[StreamEvent(type="text", text="full answer"), StreamEvent(type="done")],
        capabilities=Capabilities(vision=True, tools=True, streaming=True),
    )
    router = ModelRouter({"freellmapi": partial, "gemini": backup}, settings=_settings(tmp_path))

    events = await collect(
        router, ModelRequest(task_type=TaskType.CHAT, messages=[ModelMessage.simple("user", "hi")])
    )
    assert [e.type for e in events] == ["text", "error"]
    assert backup.stream_calls == 0


# ---------------------------------------------------------------------------
# Maintenance
# ---------------------------------------------------------------------------


async def test_aclose_closes_every_provider(tmp_path):
    first = FakeProvider("freellmapi")
    second = FakeProvider("gemini")
    router = ModelRouter({"freellmapi": first, "gemini": second}, settings=_settings(tmp_path))
    await router.aclose()
    assert first.closed and second.closed


def test_status_lines_report_capabilities(tmp_path):
    router = ModelRouter(
        {
            "freellmapi": FakeProvider("freellmapi"),
            "gemini": FakeProvider(
                "gemini", capabilities=Capabilities(vision=True, tools=True, streaming=True)
            ),
        },
        settings=_settings(tmp_path),
    )
    lines = router.status_lines()
    assert lines[0].startswith("freellmapi: caps=TS")
    assert "caps=VTS" in lines[1]
