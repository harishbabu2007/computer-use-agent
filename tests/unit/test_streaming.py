"""Provider streams must fail when a connection goes silent.

A gateway can accept a streaming request and then never send a chunk. Without
an idle guard the agent waits forever, which is exactly what a stuck task looks
like. These tests use fake SDK clients; no network is touched.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from models.base import ErrorKind
from models.freellmapi import FreeLLMAPIProvider
from models.gemini import GeminiProvider
from models.schemas import ModelMessage, ModelRequest, StreamEvent
from models.streaming import StreamIdleTimeout, with_idle_timeout
from tests.conftest import make_settings


class StallingStream:
    """An async iterator that never produces an event."""

    def __aiter__(self) -> StallingStream:
        return self

    async def __anext__(self) -> Any:
        await asyncio.sleep(30)
        raise StopAsyncIteration


async def test_idle_guard_passes_normal_events_through():
    async def source():
        yield 1
        yield 2

    values = [
        value async for value in with_idle_timeout(source(), idle_timeout_s=1.0, provider="fake")
    ]

    assert values == [1, 2]


async def test_idle_guard_raises_after_a_stall():
    seen: list[int] = []

    async def source():
        yield 1
        await asyncio.sleep(30)
        yield 2

    with pytest.raises(StreamIdleTimeout) as excinfo:
        async for value in with_idle_timeout(source(), idle_timeout_s=0.05, provider="fake"):
            seen.append(value)

    assert seen == [1]
    assert "sent no data" in str(excinfo.value)


class FakeCompletions:
    async def create(self, **_: Any) -> StallingStream:
        return StallingStream()


class FakeChat:
    completions = FakeCompletions()


class FakeOpenAIClient:
    chat = FakeChat()


class SlowFirstEventStream:
    """Delays the first event, then finishes normally."""

    def __init__(self, delay_s: float) -> None:
        self._delay_s = delay_s
        self._yielded = False

    def __aiter__(self) -> SlowFirstEventStream:
        return self

    async def __anext__(self) -> Any:
        if not self._yielded:
            self._yielded = True
            await asyncio.sleep(self._delay_s)
            return "first"
        raise StopAsyncIteration


async def test_first_event_gets_its_own_longer_timeout():
    async def source():
        await asyncio.sleep(0.08)
        yield 1
        yield 2

    values = [
        value
        async for value in with_idle_timeout(
            source(), idle_timeout_s=0.02, first_event_timeout_s=1.0, provider="fake"
        )
    ]

    assert values == [1, 2]


async def test_first_event_timeout_is_used_when_nothing_arrives():
    async def source():
        await asyncio.sleep(31)
        yield 1

    with pytest.raises(StreamIdleTimeout) as excinfo:
        async for _ in with_idle_timeout(
            source(), idle_timeout_s=5.0, first_event_timeout_s=0.05, provider="gemini"
        ):
            pass

    assert "first event" in str(excinfo.value)
    assert "gemini" in str(excinfo.value)


class FakeGeminiModels:
    async def generate_content_stream(self, **_: Any) -> StallingStream:
        return StallingStream()


class FakeGeminiAio:
    models = FakeGeminiModels()


class FakeGeminiClient:
    aio = FakeGeminiAio()


def request() -> ModelRequest:
    return ModelRequest(
        task_type="chat",
        messages=[ModelMessage.simple("user", "hello")],
        timeout_s=5.0,
    )


async def test_freellmapi_stream_times_out_on_a_silent_socket(tmp_path):
    provider = FreeLLMAPIProvider(
        make_settings(
            tmp_path,
            model_stream_idle_timeout_s=0.05,
            freellmapi_first_event_timeout_s=0.05,
        )
    )
    provider._client = FakeOpenAIClient()  # type: ignore[assignment]

    events: list[StreamEvent] = [event async for event in provider.stream(request())]

    assert events
    assert events[-1].type == "error"
    assert events[-1].error is not None
    assert events[-1].error.kind == ErrorKind.TIMEOUT.value
    assert events[-1].error.message


class SlowHeaderCompletions:
    async def create(self, **_: Any) -> StallingStream:
        await asyncio.sleep(30)
        return StallingStream()


class SlowHeaderChat:
    completions = SlowHeaderCompletions()


class SlowHeaderClient:
    chat = SlowHeaderChat()


async def test_freellmapi_fails_fast_when_the_gateway_never_answers(tmp_path):
    provider = FreeLLMAPIProvider(
        make_settings(tmp_path, freellmapi_first_event_timeout_s=0.05, model_request_timeout_s=5.0)
    )
    provider._client = SlowHeaderClient()  # type: ignore[assignment]

    events: list[StreamEvent] = [event async for event in provider.stream(request())]

    assert events[-1].type == "error"
    assert events[-1].error is not None
    assert events[-1].error.kind == ErrorKind.TIMEOUT.value
    assert "timed out" in events[-1].error.message


async def test_gemini_stream_times_out_on_a_silent_socket(tmp_path):
    provider = GeminiProvider(make_settings(tmp_path, model_stream_idle_timeout_s=0.05))
    provider._client = FakeGeminiClient()  # type: ignore[assignment]

    events: list[StreamEvent] = [event async for event in provider.stream(request())]

    assert events
    assert events[-1].type == "error"
    assert events[-1].error is not None
    assert events[-1].error.kind == ErrorKind.TIMEOUT.value
