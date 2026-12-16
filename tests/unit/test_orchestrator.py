"""Agent loop tests using a scripted router, real registry and real SQLite.

Nothing here touches Windows, Playwright or a provider SDK: the orchestrator is
exercised through the same protocols production uses.
"""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Callable, Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from agent.hooks import AgentHooks
from agent.orchestrator import AgentOrchestrator
from computer.chrome_detect import ChromeProfile
from computer.types import (
    BrowserPageInfo,
    BrowserTabInfo,
    Rect,
    ScreenCapture,
    UiNode,
    WindowInfo,
)
from config.settings import Settings, VisionMode
from memory.context_manager import ContextManager
from memory.database import Database
from memory.message_store import MessageStore
from memory.session_manager import SessionManager
from models.router import CallRecord
from models.schemas import (
    FinishReason,
    ImagePart,
    ModelMessage,
    ProviderErrorInfo,
    StreamEvent,
    TextPart,
    ToolCall,
)
from tests.conftest import make_settings
from tools.registry import Tool, ToolRegistry
from tools.schemas import RiskLevel, ToolContext, ToolError, ToolErrorKind, ToolResult

# ---------------------------------------------------------------------------
# Scripted router
# ---------------------------------------------------------------------------


def text_turn(text: str) -> list[StreamEvent]:
    return [
        StreamEvent(type="text", text=text),
        StreamEvent(type="done", finish_reason=FinishReason.STOP),
    ]


def tool_turn(*calls: ToolCall) -> list[StreamEvent]:
    return [
        StreamEvent(type="tool_call", tool_calls=list(calls)),
        StreamEvent(type="done", finish_reason=FinishReason.TOOL_CALLS),
    ]


def call(call_id: str, name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


class ScriptedRouter:
    """Yields pre-baked event turns and records the requests it receives."""

    def __init__(self, turns: Sequence[list[StreamEvent]]) -> None:
        self.turns = list(turns)
        self.requests = []
        self.recorder = None

    def set_recorder(self, recorder: Callable[[CallRecord], None] | None) -> None:
        self.recorder = recorder

    async def stream(
        self, request: Any, *, session_id: str | None = None, task_id: str | None = None
    ) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        if not self.turns:
            raise AssertionError("the orchestrator asked for more turns than scripted")
        turn = self.turns.pop(0)
        for event in turn:
            yield event


# ---------------------------------------------------------------------------
# Fake backends
# ---------------------------------------------------------------------------


def screen_capture(payload: bytes = b"jpeg-bytes") -> ScreenCapture:
    return ScreenCapture(
        width=640,
        height=360,
        bytes=len(payload),
        base64_jpeg=base64.b64encode(payload).decode("ascii"),
        scale=0.5,
    )


class FakeDesktop:
    def __init__(self) -> None:
        self.windows = [
            WindowInfo(
                handle=10,
                title="Notepad",
                process="notepad.exe",
                rect=Rect(left=0, top=0, right=800, bottom=600),
                is_foreground=True,
            )
        ]
        self.nodes = [UiNode(element_id="e0", role="Edit", name="Text", depth=1)]
        self.capture_calls = 0

    async def list_windows(self, *, include_minimized: bool = True) -> list[WindowInfo]:
        return self.windows

    async def ui_tree(self, **_: Any) -> list[UiNode]:
        return self.nodes

    async def capture_screen(self, *, region: Rect | None = None) -> ScreenCapture:
        self.capture_calls += 1
        return screen_capture()


class FakeBrowser:
    ready = True

    def __init__(self, *, snapshot_error: Exception | None = None) -> None:
        self.snapshot_error = snapshot_error
        self.snapshot_calls = 0
        self.screenshot_calls = 0
        self.capture = screen_capture(b"browser-shot")
        self.active_profile = "Default"
        self._profiles: list[Any] = [
            ChromeProfile("Default", "Person 1", "enabled"),
            ChromeProfile("Profile 3", "iitj.ac.in", "enabled"),
        ]

    def profiles(self) -> list[Any]:
        return self._profiles

    async def snapshot(self, *, max_chars: int = 20_000) -> BrowserPageInfo:
        self.snapshot_calls += 1
        if self.snapshot_error is not None:
            raise self.snapshot_error
        return BrowserPageInfo(
            url="https://example.com/",
            title="Example",
            tab_index=0,
            aria='- heading "Example" [ref=e1]\n- button "Go" [ref=e2]',
            element_count=2,
        )

    async def list_tabs(self) -> list[BrowserTabInfo]:
        return [BrowserTabInfo(index=0, url="https://example.com/", title="Example", active=True)]

    async def screenshot(self) -> ScreenCapture:
        self.screenshot_calls += 1
        return self.capture


# ---------------------------------------------------------------------------
# Tool catalogue
# ---------------------------------------------------------------------------


class EchoArgs(BaseModel):
    value: str = "x"


class CompleteArgs(BaseModel):
    summary: str
    success: bool = True


class EmptyArgs(BaseModel):
    pass


def build_registry(calls: list[tuple[str, Any]], *, with_risky: bool = False) -> ToolRegistry:
    async def echo(args: EchoArgs, ctx: ToolContext) -> dict[str, Any]:
        calls.append(("fake_action", args.value))
        return {"value": args.value}

    async def explode(args: EmptyArgs, ctx: ToolContext) -> dict[str, Any]:
        raise ToolError(ToolErrorKind.NOT_FOUND, "the element vanished")

    async def complete(args: CompleteArgs, ctx: ToolContext) -> dict[str, Any]:
        calls.append(("task_complete", args.summary))
        return {"summary": args.summary, "success": args.success}

    async def risky(args: EmptyArgs, ctx: ToolContext) -> dict[str, Any]:
        calls.append(("risky_delete", True))
        return {"deleted": True}

    async def browser_probe(args: EmptyArgs, ctx: ToolContext) -> dict[str, Any]:
        calls.append(("browser_probe", ctx.session_id))
        return {"probed": True}

    registry = ToolRegistry()
    registry.register(
        Tool(name="fake_action", description="Record a value.", args_model=EchoArgs, handler=echo)
    )
    registry.register(
        Tool(name="explode", description="Always fails.", args_model=EmptyArgs, handler=explode)
    )
    registry.register(
        Tool(
            name="task_complete",
            description="Finish the task.",
            args_model=CompleteArgs,
            handler=complete,
            terminal=True,
        )
    )
    registry.register(
        Tool(
            name="browser_probe",
            description="Read the page.",
            args_model=EmptyArgs,
            handler=browser_probe,
            risk=RiskLevel.CAUTION,
            requires="browser",
        )
    )
    if with_risky:
        registry.register(
            Tool(
                name="risky_delete",
                description="Delete something permanently.",
                args_model=EmptyArgs,
                handler=risky,
                risk=RiskLevel.DESTRUCTIVE,
            )
        )
    return registry


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


class IncrementingClock:
    """Makes recovery sleeps instantaneous while keeping time monotonic."""

    def __init__(self, step: float = 1.0, start: float = 0.0) -> None:
        self.value = start
        self.step = step

    def __call__(self) -> float:
        current = self.value
        self.value += self.step
        return current


def sequence_clock(values: Sequence[float]) -> Callable[[], float]:
    iterator = iter(values)
    last = values[-1]

    def clock() -> float:
        nonlocal last
        candidate = next(iterator, None)
        if candidate is not None:
            last = candidate
        return last

    return clock


@pytest.fixture()
def env(tmp_path):
    databases: list[Database] = []

    def make(
        *,
        turns: Sequence[list[StreamEvent]],
        settings: Settings | None = None,
        calls: list[tuple[str, Any]] | None = None,
        with_risky: bool = False,
        desktop: Any = None,
        browser: Any = None,
        hooks: AgentHooks | None = None,
        summarizer: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> SimpleNamespace:
        settings = settings or make_settings(tmp_path)
        database = Database(settings.db_path)
        database.connect()
        databases.append(database)
        sessions = SessionManager(database)
        store = MessageStore(database)
        session = sessions.create("New conversation")
        context = ContextManager(sessions, store, settings)
        router = ScriptedRouter(turns)
        registry = build_registry(calls if calls is not None else [], with_risky=with_risky)
        orchestrator = AgentOrchestrator(
            settings,
            router=router,
            registry=registry,
            sessions=sessions,
            messages=store,
            context=context,
            summarizer=summarizer,
            desktop=desktop,
            browser=browser,
            hooks=hooks,
            clock=clock or IncrementingClock(step=1.0),
        )
        return SimpleNamespace(
            orchestrator=orchestrator,
            router=router,
            registry=registry,
            sessions=sessions,
            store=store,
            session=session,
            settings=settings,
            db=database,
            context=context,
        )

    yield make
    for database in databases:
        database.close()


# ---------------------------------------------------------------------------
# Answer-only turns
# ---------------------------------------------------------------------------


async def test_answer_only_turn_persists_and_autotitles(env):
    e = env(turns=[text_turn("Done thinking.")])

    result = await e.orchestrator.run(e.session.session_id, "Summarise my day")

    assert result.stop_reason == "answer"
    assert result.success is True
    assert result.text == "Done thinking."
    assert result.actions == 0 and result.iterations == 1
    assert e.store.count(e.session.session_id) == 2
    assert e.sessions.get(e.session.session_id).title == "Summarise my day"
    assert e.router.requests[0].tools
    assert e.router.requests[0].system


async def test_tool_free_answer_needs_no_backend(env):
    e = env(turns=[text_turn("No observation needed.")])

    result = await e.orchestrator.run(e.session.session_id, "hello")

    assert result.success
    messages = e.router.requests[0].messages
    assert [message.role for message in messages] == ["user"]


async def test_desktop_initial_observation_is_in_the_first_request(env):
    desktop = FakeDesktop()
    e = env(turns=[text_turn("I can see Notepad.")], desktop=desktop)

    await e.orchestrator.run(e.session.session_id, "hello")

    texts = [message.text for message in e.router.requests[0].messages]
    assert any("Desktop state" in text for text in texts)
    assert any("[e0] Edit" in text for text in texts)


async def test_initial_observation_failure_degrades_to_a_note(env):
    browser = FakeBrowser(snapshot_error=RuntimeError("tab crashed"))
    e = env(turns=[text_turn("I will inspect manually.")], browser=browser)

    result = await e.orchestrator.run(e.session.session_id, "open the page")

    assert result.stop_reason == "answer"
    texts = [message.text for message in e.router.requests[0].messages]
    assert any("Initial observation was unavailable" in text for text in texts)


async def test_unconnected_browser_starts_with_profile_setup(env):
    browser = FakeBrowser()
    browser.ready = False
    e = env(turns=[text_turn("Which profile?")], browser=browser)

    result = await e.orchestrator.run(e.session.session_id, "open the college portal")

    assert result.stop_reason == "answer"
    # Choosing a profile must not silently connect the configured one first.
    assert browser.snapshot_calls == 0
    texts = [message.text for message in e.router.requests[0].messages]
    setup = next(text for text in texts if "Chrome is not connected yet" in text)
    assert "Profile 3 — iitj.ac.in" in setup
    assert "browser_connect_profile" in setup
    assert "through Windows" in setup


# ---------------------------------------------------------------------------
# Tool loop and completion
# ---------------------------------------------------------------------------


async def test_tool_call_then_task_complete(env):
    calls: list[tuple[str, Any]] = []
    e = env(
        turns=[
            tool_turn(call("c1", "fake_action", value="first")),
            tool_turn(call("c2", "task_complete", summary="It worked")),
        ],
        calls=calls,
    )

    result = await e.orchestrator.run(e.session.session_id, "do the thing")

    assert result.stop_reason == "complete"
    assert result.success is True
    assert result.summary == "It worked"
    assert result.actions == 2
    assert calls == [("fake_action", "first"), ("task_complete", "It worked")]
    tool_messages = [message for message in e.router.requests[1].messages if message.role == "tool"]
    assert tool_messages and "OK fake_action" in tool_messages[0].tool_result.content


async def test_task_complete_can_report_failure(env):
    e = env(turns=[tool_turn(call("c1", "task_complete", summary="Impossible", success=False))])

    result = await e.orchestrator.run(e.session.session_id, "do the impossible")

    assert result.stop_reason == "complete"
    assert result.success is False
    assert result.summary == "Impossible"


async def test_tool_error_is_returned_to_the_model_and_the_loop_continues(env):
    e = env(
        turns=[
            tool_turn(call("c1", "explode")),
            text_turn("That tool failed; I will try another way."),
        ]
    )

    result = await e.orchestrator.run(e.session.session_id, "try it")

    assert result.stop_reason == "answer"
    tool_message = next(m for m in e.router.requests[1].messages if m.role == "tool")
    assert tool_message.tool_result.is_error is True
    assert tool_message.tool_result.content.startswith("ERROR not_found")


async def test_duplicate_tool_call_is_not_executed_twice(env):
    calls: list[tuple[str, Any]] = []
    e = env(
        turns=[
            tool_turn(call("c1", "fake_action", value="once")),
            tool_turn(call("c1", "fake_action", value="once")),
            text_turn("done"),
        ],
        calls=calls,
    )

    result = await e.orchestrator.run(e.session.session_id, "do it once")

    assert result.stop_reason == "answer"
    assert calls == [("fake_action", "once")]
    second_tool = [m for m in e.router.requests[2].messages if m.role == "tool"][-1]
    assert "SKIPPED" in second_tool.tool_result.content


async def test_batch_limit_rejects_extra_calls_in_the_same_turn(env, tmp_path):
    calls: list[tuple[str, Any]] = []
    e = env(
        turns=[
            tool_turn(
                call("c1", "fake_action", value="1"),
                call("c2", "fake_action", value="2"),
                call("c3", "fake_action", value="3"),
                call("c4", "fake_action", value="4"),
            ),
            text_turn("stopping here"),
        ],
        calls=calls,
        settings=make_settings(tmp_path, agent_max_batch_actions=2),
    )

    result = await e.orchestrator.run(e.session.session_id, "batch it")

    assert result.stop_reason == "answer"
    assert calls == [("fake_action", "1"), ("fake_action", "2")]
    denied = [
        m for m in e.router.requests[1].messages if m.role == "tool" and m.tool_result.is_error
    ]
    assert len(denied) == 2
    assert all("batch limit is 2" in m.tool_result.content for m in denied)


# ---------------------------------------------------------------------------
# Budgets and cancellation
# ---------------------------------------------------------------------------


async def test_max_actions_stops_before_the_next_turn(env, tmp_path):
    e = env(
        turns=[tool_turn(call("c1", "fake_action"))],
        settings=make_settings(tmp_path, agent_max_actions=1),
    )

    result = await e.orchestrator.run(e.session.session_id, "act forever")

    assert result.stop_reason == "max_actions"
    assert result.actions == 1
    assert "1 actions" in result.summary


async def test_max_iterations_stops_the_loop(env, tmp_path):
    e = env(
        turns=[tool_turn(call("c1", "fake_action"))],
        settings=make_settings(tmp_path, agent_max_iterations=1),
    )

    result = await e.orchestrator.run(e.session.session_id, "act forever")

    assert result.stop_reason == "max_iterations"
    assert result.iterations == 1
    assert "1 model turns" in result.summary


async def test_task_timeout_is_enforced(env):
    e = env(
        turns=[tool_turn(call("c1", "fake_action"))],
        clock=sequence_clock([0, 0, 1_000, 1_000]),
    )

    result = await e.orchestrator.run(e.session.session_id, "run long")

    assert result.stop_reason == "timeout"
    assert len(e.router.requests) == 1


async def test_cancellation_before_the_first_model_call(env):
    e = env(turns=[text_turn("never used")], hooks=AgentHooks(is_cancelled=lambda: True))

    result = await e.orchestrator.run(e.session.session_id, "stop now")

    assert result.stop_reason == "cancelled"
    assert e.router.requests == []


async def test_cancellation_while_streaming(env):
    state = {"calls": 0}

    def cancelled() -> bool:
        state["calls"] += 1
        return state["calls"] > 2

    e = env(turns=[text_turn("partial text")], hooks=AgentHooks(is_cancelled=cancelled))
    seen: list[str] = []
    e.orchestrator.hooks.on_text = seen.append

    result = await e.orchestrator.run(e.session.session_id, "stream it")

    assert result.stop_reason == "cancelled"
    assert seen == ["partial text"]


# ---------------------------------------------------------------------------
# Model failures
# ---------------------------------------------------------------------------


async def test_model_error_is_retried_with_a_recovery_note(env):
    error_turn = [
        StreamEvent(
            type="error",
            error=ProviderErrorInfo(kind="rate_limit", message="slow down"),
            finish_reason=FinishReason.ERROR,
        )
    ]
    e = env(turns=[error_turn, text_turn("recovered")])

    result = await e.orchestrator.run(e.session.session_id, "keep trying")

    assert result.stop_reason == "answer"
    assert result.text == "recovered"
    assert len(e.router.requests) == 2
    notes = [m.text for m in e.router.requests[1].messages if "[system note]" in m.text]
    assert notes and "slow down" in notes[0]


async def test_partial_text_then_error_is_not_replayed(env):
    partial = [
        StreamEvent(type="text", text="half an answer"),
        StreamEvent(
            type="error",
            error=ProviderErrorInfo(kind="network", message="socket closed"),
            finish_reason=FinishReason.ERROR,
        ),
    ]
    e = env(turns=[partial, text_turn("should not be used")])

    result = await e.orchestrator.run(e.session.session_id, "answer me")

    assert result.stop_reason == "error"
    assert "socket closed" in (result.error or "")
    assert len(e.router.requests) == 1


async def test_repeated_model_errors_exhaust_recovery(env, tmp_path):
    error_turn = [
        StreamEvent(
            type="error",
            error=ProviderErrorInfo(kind="unavailable", message="down"),
            finish_reason=FinishReason.ERROR,
        )
    ]
    e = env(turns=[error_turn], settings=make_settings(tmp_path, agent_max_recovery_attempts=0))

    result = await e.orchestrator.run(e.session.session_id, "try once")

    assert result.stop_reason == "error"
    assert "down" in (result.error or "")


async def test_empty_response_is_retried_then_reported(env, tmp_path):
    empty = [StreamEvent(type="done", finish_reason=FinishReason.STOP)]
    e = env(turns=[empty, empty], settings=make_settings(tmp_path, agent_max_recovery_attempts=1))

    result = await e.orchestrator.run(e.session.session_id, "say something")

    assert result.stop_reason == "error"
    assert "neither text nor tool calls" in (result.error or "").lower()
    assert len(e.router.requests) == 2


# ---------------------------------------------------------------------------
# Safety and recording
# ---------------------------------------------------------------------------


async def test_destructive_tool_is_denied_without_confirmation(env):
    calls: list[tuple[str, Any]] = []
    e = env(
        turns=[tool_turn(call("c1", "risky_delete")), text_turn("not deleting")],
        calls=calls,
        with_risky=True,
    )

    result = await e.orchestrator.run(e.session.session_id, "delete everything")

    assert result.stop_reason == "answer"
    assert calls == []
    tool_message = next(m for m in e.router.requests[1].messages if m.role == "tool")
    assert "ERROR denied" in tool_message.tool_result.content
    status = e.db.scalar(
        "SELECT status FROM tool_executions WHERE tool_call_id = ? AND task_id = ?",
        ("c1", result.task_id),
    )
    assert status == "denied"


async def test_confirmation_allows_a_risky_tool(env):
    calls: list[tuple[str, Any]] = []
    asked: list[str] = []

    async def confirm(prompt: str) -> bool:
        asked.append(prompt)
        return True

    e = env(
        turns=[tool_turn(call("c1", "risky_delete")), text_turn("deleted")],
        calls=calls,
        with_risky=True,
        hooks=AgentHooks(confirm=confirm),
    )

    result = await e.orchestrator.run(e.session.session_id, "delete it")

    assert result.stop_reason == "answer"
    assert calls == [("risky_delete", True)]
    assert asked and "risky_delete" in asked[0]


async def test_model_calls_are_recorded_into_sqlite(env):
    e = env(turns=[text_turn("ok")])

    await e.orchestrator.run(e.session.session_id, "record this")

    assert e.router.recorder is not None
    e.router.recorder(
        CallRecord(
            task_type="chat",
            provider="freellmapi",
            model="auto:fast",
            status="ok",
            session_id=e.session.session_id,
            task_id="t1",
        )
    )
    row = e.db.query_one(
        "SELECT provider, task_type, status FROM model_calls WHERE session_id = ?",
        (e.session.session_id,),
    )
    assert row["provider"] == "freellmapi"
    assert row["task_type"] == "chat"
    assert row["status"] == "ok"


# ---------------------------------------------------------------------------
# Context management
# ---------------------------------------------------------------------------


async def test_session_summary_is_injected_into_the_system_prompt(env):
    e = env(turns=[text_turn("got it")])
    e.sessions.update_summary(e.session.session_id, "Earlier: the user prefers Chrome.")

    await e.orchestrator.run(e.session.session_id, "continue")

    assert "Earlier: the user prefers Chrome." in e.router.requests[0].system


async def test_new_task_is_not_contaminated_by_the_previous_task(env):
    e = env(turns=[text_turn("first answer"), text_turn("second answer")])

    await e.orchestrator.run(e.session.session_id, "open google classroom and read announcements")
    await e.orchestrator.run(e.session.session_id, "open google.com and youtube.com")

    second = e.router.requests[1]
    assert [message.role for message in second.messages] == ["user"]
    assert second.messages[0].text == "open google.com and youtube.com"
    assert "background only" in second.system
    assert "open google classroom" in second.system
    assert "first answer" in second.system
    # The live current task must not be duplicated into the background prompt.
    assert second.system.count("open google.com and youtube.com") == 0


async def test_summarizer_runs_when_the_context_requires_it(env):
    class SpySummarizer:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def maybe_summarize(self, session_id: str) -> bool:
            self.calls.append(session_id)
            return True

    spy = SpySummarizer()
    e = env(turns=[text_turn("ok")], summarizer=spy)
    e.context.needs_summarization = lambda session_id, fixed_tokens=0: True

    await e.orchestrator.run(e.session.session_id, "continue")

    assert spy.calls == [e.session.session_id]


def test_working_context_trimming_keeps_tool_pairs_together(env):
    e = env(turns=[text_turn("unused")])
    long_text = "x" * 400
    first_tool = e.orchestrator._tool_message(call("c1", "fake_action"), _ok_result("c1"))
    second_tool = e.orchestrator._tool_message(call("c2", "fake_action"), _ok_result("c2"))
    working = [
        ModelMessage(
            role="assistant",
            parts=[TextPart(text=long_text)],
            tool_calls=[call("c1", "fake_action")],
        ),
        first_tool,
        ModelMessage(
            role="assistant",
            parts=[TextPart(text=long_text)],
            tool_calls=[call("c2", "fake_action")],
        ),
        second_tool,
        ModelMessage.simple("user", "latest instruction"),
    ]

    e.orchestrator._trim_working(working, budget=80)
    e.orchestrator._trim_working(working, budget=80)

    assert working[0].text.startswith("[2 earlier step(s) were omitted")
    assert sum("earlier step(s) were omitted" in m.text for m in working) == 1
    roles = [message.role for message in working]
    assert roles == ["user", "user"]
    assert working[-1].text == "latest instruction"


async def test_vision_every_step_attaches_before_and_after_actions(env, tmp_path):
    browser = FakeBrowser()
    captured: list[ScreenCapture] = []

    async def confirm(prompt: str) -> bool:
        return True

    e = env(
        turns=[tool_turn(call("c1", "browser_probe")), text_turn("looks right")],
        browser=browser,
        hooks=AgentHooks(confirm=confirm),
        settings=make_settings(tmp_path, vision_mode=VisionMode.EVERY_STEP),
    )
    e.orchestrator.hooks.on_screenshot = captured.append

    result = await e.orchestrator.run(e.session.session_id, "open the page and look")

    assert result.stop_reason == "answer"
    assert browser.snapshot_calls >= 1
    assert browser.screenshot_calls >= 2
    first_images = [
        part
        for message in e.router.requests[0].messages
        for part in message.parts
        if isinstance(part, ImagePart)
    ]
    second_images = [
        part
        for message in e.router.requests[1].messages
        for part in message.parts
        if isinstance(part, ImagePart)
    ]
    assert first_images and second_images
    assert e.router.requests[0].task_type.value == "vision"


def _ok_result(call_id: str) -> ToolResult:
    return ToolResult(tool="fake_action", tool_call_id=call_id, ok=True, data={"value": "x"})
