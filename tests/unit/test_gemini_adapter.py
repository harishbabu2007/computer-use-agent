"""Gemini adapter mapping: tool calls and thought signatures.

Gemini 3 rejects follow-up requests whose function-call parts lack the
``thought_signature`` it sent. These tests pin the round-trip through our
provider-neutral IR (no network calls).
"""

from __future__ import annotations

import base64

from google.genai import types

from models.gemini import GeminiProvider, _decode_signature, _encode_signature
from models.schemas import ModelMessage, ToolCall
from tests.conftest import make_settings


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


def test_signature_helpers_round_trip_and_tolerate_plain_text():
    assert _encode_signature(b"\x00sig") == base64.b64encode(b"\x00sig").decode()
    assert _decode_signature(_encode_signature(b"\x00sig")) == b"\x00sig"
    assert _decode_signature(None) is None
    # Non-base64 keeps working instead of raising.
    assert _decode_signature("not base64!!") == b"not base64!!"
