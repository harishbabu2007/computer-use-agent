"""Gemini adapter mapping: tool calls and thought signatures.

Gemini 3 rejects follow-up requests whose function-call parts lack the
``thought_signature`` it sent. These tests pin the round-trip through our
provider-neutral IR (no network calls).
"""

from __future__ import annotations

import base64

from google.genai import types

from models.base import ErrorKind
from models.gemini import GeminiProvider, _decode_signature, _encode_signature
from models.schemas import ModelMessage, ModelRequest, TaskType, ToolCall, ToolResultMessage
from tests.conftest import make_settings

DAILY_QUOTA_MESSAGE = (
    "429 RESOURCE_EXHAUSTED. "
    + "x" * 350
    + " Quota exceeded for metric: generativelanguage.googleapis.com/"
    "generate_content_free_tier_requests, limit: 20. "
    "Generate content requests per day limit exceeded on Free Tier. "
    "Please retry in 18h55m8.345125638s."
)


class QuotaError(Exception):
    code = 429

    def __init__(self, message: str = DAILY_QUOTA_MESSAGE) -> None:
        super().__init__(message)


def _text_response(text: str) -> types.GenerateContentResponse:
    part = types.Part.from_text(text=text)
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[part]),
                finish_reason=types.FinishReason.STOP,
            )
        ]
    )


def _provider(tmp_path) -> GeminiProvider:
    return GeminiProvider(make_settings(tmp_path))


def _response_with_call(signature: bytes | None) -> types.GenerateContentResponse:
    part = types.Part(
        function_call=types.FunctionCall(name="desktop_click", args={"element_id": "e1"}),
        thought_signature=signature,
    )
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))]
    )


def test_tool_call_response_captures_the_thought_signature(tmp_path):
    provider = _provider(tmp_path)

    parsed = provider._parse_response(_response_with_call(b"sig-bytes"), "gemini-3.8-flash", 5)

    assert len(parsed.tool_calls) == 1
    call = parsed.tool_calls[0]
    assert call.name == "desktop_click"
    assert call.arguments == {"element_id": "e1"}
    assert base64.b64decode(call.signature or "") == b"sig-bytes"


def test_tool_call_without_signature_stays_valid_for_older_models(tmp_path):
    provider = _provider(tmp_path)

    parsed = provider._parse_response(_response_with_call(None), "gemini-2.5-flash", 5)

    assert parsed.tool_calls[0].signature is None


def test_assistant_tool_call_is_resent_with_its_signature(tmp_path):
    provider = _provider(tmp_path)
    call = ToolCall(
        id="call-1",
        name="desktop_click",
        arguments={"element_id": "e1"},
        signature=base64.b64encode(b"sig-bytes").decode(),
    )

    contents = provider._to_contents([ModelMessage(role="assistant", tool_calls=[call])])

    assert len(contents) == 1
    part = contents[0].parts[0]
    assert part.function_call is not None and part.function_call.name == "desktop_click"
    assert part.thought_signature == b"sig-bytes"


def test_unsigned_foreign_tool_call_is_replayed_with_dummy_signature(tmp_path):
    provider = _provider(tmp_path)
    call = ToolCall(
        id="freellmapi-call-1",
        name="browser_connect_profile",
        arguments={"profile": "Profile 3"},
    )
    messages = [
        ModelMessage.simple("user", "open college"),
        ModelMessage(role="assistant", tool_calls=[call]),
        ModelMessage(
            role="tool",
            tool_result=ToolResultMessage(
                tool_call_id="freellmapi-call-1",
                name="browser_connect_profile",
                content="OK switched",
            ),
        ),
    ]

    contents = provider._to_contents(messages)

    assert len(contents) == 3
    assistant = contents[1]
    assert assistant.role == "model"
    part = assistant.parts[0]
    assert part.function_call is not None
    assert part.function_call.name == "browser_connect_profile"
    assert part.function_call.args == {"profile": "Profile 3"}
    assert part.thought_signature == b"skip_thought_signature_validator"
    # History must not contain assistant text that a model could imitate as a
    # fake final answer (the earlier bug produced "Called tool ...").
    assert all(not (item.text or "").strip() for item in assistant.parts)
    result = contents[2]
    assert result.role == "user"
    assert result.parts[0].function_response is not None
    assert result.parts[0].function_response.name == "browser_connect_profile"
    assert result.parts[0].function_response.response == {"result": "OK switched"}


def test_parallel_foreign_tool_calls_only_sign_the_first_part(tmp_path):
    provider = _provider(tmp_path)
    calls = [
        ToolCall(id="c1", name="desktop_wait", arguments={"seconds": 1}),
        ToolCall(id="c2", name="browser_snapshot", arguments={}),
    ]
    messages = [
        ModelMessage(role="assistant", tool_calls=calls),
        ModelMessage(
            role="tool",
            tool_result=ToolResultMessage(tool_call_id="c1", name="desktop_wait", content="waited"),
        ),
        ModelMessage(
            role="tool",
            tool_result=ToolResultMessage(
                tool_call_id="c2", name="browser_snapshot", content="page"
            ),
        ),
    ]

    contents = provider._to_contents(messages)

    assert len(contents) == 3
    assert contents[0].parts[0].thought_signature == b"skip_thought_signature_validator"
    assert contents[0].parts[1].thought_signature is None
    assert contents[1].parts[0].function_response.name == "desktop_wait"
    assert contents[2].parts[0].function_response.name == "browser_snapshot"


def test_signed_gemini_tool_call_keeps_native_function_parts(tmp_path):
    provider = _provider(tmp_path)
    call = ToolCall(
        id="gemini-1",
        name="desktop_click",
        arguments={"element_id": "e1"},
        signature=base64.b64encode(b"sig").decode(),
    )
    messages = [
        ModelMessage(role="assistant", tool_calls=[call]),
        ModelMessage(
            role="tool",
            tool_result=ToolResultMessage(
                tool_call_id="gemini-1", name="desktop_click", content="clicked"
            ),
        ),
    ]

    contents = provider._to_contents(messages)

    assert contents[0].parts[0].function_call.name == "desktop_click"
    assert contents[1].parts[0].function_response is not None
    assert contents[1].parts[0].function_response.name == "desktop_click"


def test_orphan_tool_result_without_signed_call_is_replayed_as_text(tmp_path):
    provider = _provider(tmp_path)
    messages = [
        ModelMessage(
            role="tool",
            tool_result=ToolResultMessage(
                tool_call_id="missing", name="desktop_click", content="clicked"
            ),
        )
    ]

    contents = provider._to_contents(messages)

    assert contents[0].parts[0].function_response is None
    assert "clicked" in (contents[0].parts[0].text or "")


def test_daily_quota_is_detected_even_when_it_appears_past_the_preview_cutoff(tmp_path):
    provider = _provider(tmp_path)

    error = provider._classify(QuotaError())

    assert error.kind is ErrorKind.QUOTA_EXHAUSTED
    assert error.retry_after_s is not None and error.retry_after_s > 3600


class _FakeModels:
    def __init__(self, primary: str) -> None:
        self.primary = primary
        self.models: list[str] = []

    async def generate_content(self, *, model: str, **_: object) -> types.GenerateContentResponse:
        self.models.append(model)
        if model == self.primary:
            raise QuotaError()
        return _text_response("from fallback")

    async def generate_content_stream(self, *, model: str, **_: object):
        self.models.append(model)
        if model == self.primary:
            raise QuotaError()

        async def chunks():
            yield _text_response("from fallback stream")

        return chunks()


class _FakeAio:
    def __init__(self, primary: str) -> None:
        self.models = _FakeModels(primary)


class _FakeClient:
    def __init__(self, primary: str) -> None:
        self.aio = _FakeAio(primary)


async def test_generate_switches_to_fallback_model_on_daily_quota(tmp_path):
    settings = make_settings(tmp_path)
    provider = GeminiProvider(settings)
    fake = _FakeClient(settings.gemini_model)
    provider._client = fake  # type: ignore[assignment]
    request = ModelRequest(
        task_type=TaskType.ACTION_SELECTION,
        messages=[ModelMessage.simple("user", "open classroom")],
    )

    response = await provider.generate(request)

    assert response.text == "from fallback"
    assert response.model == settings.gemini_fallback_model
    assert fake.aio.models.models == [settings.gemini_model, settings.gemini_fallback_model]


async def test_stream_switches_to_fallback_model_on_daily_quota(tmp_path):
    settings = make_settings(tmp_path)
    provider = GeminiProvider(settings)
    fake = _FakeClient(settings.gemini_model)
    provider._client = fake  # type: ignore[assignment]
    request = ModelRequest(
        task_type=TaskType.ACTION_SELECTION,
        messages=[ModelMessage.simple("user", "open classroom")],
    )

    events = [event async for event in provider.stream(request)]

    assert any(event.type == "text" and event.text == "from fallback stream" for event in events)
    assert events[-1].type == "done"
    assert fake.aio.models.models == [settings.gemini_model, settings.gemini_fallback_model]


async def test_daily_quota_does_not_retry_after_text_was_streamed(tmp_path):
    settings = make_settings(tmp_path)
    provider = GeminiProvider(settings)

    class Models:
        def __init__(self) -> None:
            self.models: list[str] = []

        async def generate_content_stream(self, *, model: str, **_: object):
            self.models.append(model)

            async def chunks():
                yield _text_response("partial")
                raise QuotaError()

            return chunks()

    class Aio:
        models = Models()

    class Client:
        aio = Aio()

    fake = Client()
    provider._client = fake  # type: ignore[assignment]
    request = ModelRequest(
        task_type=TaskType.ACTION_SELECTION,
        messages=[ModelMessage.simple("user", "open classroom")],
    )

    events = [event async for event in provider.stream(request)]

    assert events[0].type == "text" and events[0].text == "partial"
    assert events[-1].type == "error"
    assert fake.aio.models.models == [settings.gemini_model]


def test_signature_helpers_round_trip_and_tolerate_plain_text():
    assert _encode_signature(b"\x00sig") == base64.b64encode(b"\x00sig").decode()
    assert _decode_signature(_encode_signature(b"\x00sig")) == b"\x00sig"
    assert _decode_signature(None) is None
    # Non-base64 keeps working instead of raising.
    assert _decode_signature("not base64!!") == b"not base64!!"
