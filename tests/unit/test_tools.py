"""Tool registry: schemas, validation, risk gating, timeouts, dedupe, recording."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from computer.chrome_detect import ChromeProfile
from computer.types import (
    ActionOutcome,
    BackendError,
    BackendErrorKind,
    BrowserPageInfo,
    BrowserTabInfo,
    LaunchedApplication,
    Rect,
    ScreenCapture,
    WindowInfo,
)
from config.settings import SafetyMode
from tests.conftest import make_settings
from tools.agent_tools import TaskCompleteArgs, build_default_registry
from tools.registry import Tool, ToolRegistry
from tools.safety import SafetyGate, summarize_arguments
from tools.schemas import RiskLevel, ToolContext, ToolErrorKind


class FakeDesktop:
    ready = True

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.click_error: BackendError | None = None

    async def capture_screen(self, *, region=None) -> ScreenCapture:
        self.calls.append(("capture_screen", {"region": region}))
        return ScreenCapture(width=100, height=50, bytes=12, base64_jpeg="abc")

    async def click(self, **kwargs) -> ActionOutcome:
        self.calls.append(("click", kwargs))
        if self.click_error is not None:
            raise self.click_error
        return ActionOutcome(detail="clicked")

    async def type_text(self, **kwargs) -> ActionOutcome:
        self.calls.append(("type_text", kwargs))
        return ActionOutcome(detail="typed")

    async def press_keys(self, *, keys: list[str]) -> ActionOutcome:
        self.calls.append(("press_keys", {"keys": keys}))
        return ActionOutcome(detail="pressed")

    async def tile_windows(
        self,
        *,
        left_title: str | None = None,
        left_handle: int | None = None,
        right_title: str | None = None,
        right_handle: int | None = None,
        layout: str = "side_by_side",
        gap: int = 0,
    ) -> list[WindowInfo]:
        self.calls.append(
            (
                "tile_windows",
                {
                    "left_title": left_title,
                    "left_handle": left_handle,
                    "right_title": right_title,
                    "right_handle": right_handle,
                    "layout": layout,
                    "gap": gap,
                },
            )
        )
        if layout == "stacked":
            rects = [
                Rect(left=0, top=0, right=1000, bottom=400),
                Rect(left=0, top=400, right=1000, bottom=800),
            ]
        else:
            rects = [
                Rect(left=0, top=0, right=500, bottom=800),
                Rect(left=500, top=0, right=1000, bottom=800),
            ]
        return [
            WindowInfo(handle=left_handle or 1, title=left_title or "Code", rect=rects[0]),
            WindowInfo(handle=right_handle or 2, title=right_title or "Notepad", rect=rects[1]),
        ]

    async def move_window(
        self,
        *,
        title: str | None = None,
        handle: int | None = None,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> WindowInfo:
        self.calls.append(
            (
                "move_window",
                {
                    "title": title,
                    "handle": handle,
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                },
            )
        )
        return WindowInfo(
            handle=handle or 1,
            title=title or "App",
            rect=Rect(left=x, top=y, right=x + width, bottom=y + height),
        )

    async def snap_window(
        self, *, title: str | None = None, handle: int | None = None, position: str
    ) -> WindowInfo:
        self.calls.append(("snap_window", {"title": title, "handle": handle, "position": position}))
        rect = Rect(left=0, top=0, right=640, bottom=720)
        return WindowInfo(handle=handle or 1, title=title or "App", rect=rect)

    async def close_window(
        self, *, title: str | None = None, handle: int | None = None
    ) -> ActionOutcome:
        self.calls.append(("close_window", {"title": title, "handle": handle}))
        return ActionOutcome(detail="closed")

    async def list_windows(self, *, include_minimized: bool = True) -> list[WindowInfo]:
        self.calls.append(("list_windows", {"include_minimized": include_minimized}))
        return [WindowInfo(handle=1, title="Notepad", is_foreground=True)]

    async def open_application(
        self, *, app: str, profile: str | None = None, url: str | None = None
    ) -> LaunchedApplication:
        self.calls.append(("open_application", {"app": app, "profile": profile, "url": url}))
        return LaunchedApplication(
            app=app,
            executable="C:/Program Files/Google/Chrome/Application/chrome.exe",
            arguments=[f"--profile-directory={profile}"] if profile else [],
            pid=99,
            detail=f"started {app}",
        )


class FakeBrowser:
    ready = True

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.active_profile = "Default"
        self.active_profile_name = "Person 1"

    def profiles(self) -> list[Any]:
        return [
            ChromeProfile("Default", "Person 1", "enabled"),
            ChromeProfile("Profile 3", "iitj.ac.in", "enabled"),
        ]

    async def use_profile(self, profile: str) -> str:
        self.calls.append(f"use_profile:{profile}")
        if profile in {"Profile 3", "iitj.ac.in"}:
            self.active_profile = "Profile 3"
            self.active_profile_name = "iitj.ac.in"
        return self.active_profile

    async def snapshot(self, *, max_chars: int = 20_000) -> BrowserPageInfo:
        self.calls.append("snapshot")
        return BrowserPageInfo(
            url="https://classroom.google.com/",
            title="Classroom",
            profile=self.active_profile,
            profile_name=self.active_profile_name,
        )

    async def open(self, url: str, *, new_tab: bool = False) -> BrowserPageInfo:
        self.calls.append("open")
        return BrowserPageInfo(url=url, title="Example", tab_index=0)

    async def close_tab(self, *, index: int | None = None) -> list[BrowserTabInfo]:
        self.calls.append(f"close_tab:{index}")
        return []

    async def click(
        self,
        *,
        target: str,
        target_kind: str = "text",
        button: str = "left",
    ) -> ActionOutcome:
        self.calls.append(f"click:{target_kind}:{target}:{button}")
        return ActionOutcome(detail="clicked")

    async def list_tabs(self) -> list[BrowserTabInfo]:
        self.calls.append("list_tabs")
        return [BrowserTabInfo(index=0, url="https://example.com", title="Example", active=True)]


class FakeRecorder:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.executed: set[tuple[str, str, str]] = set()

    def was_tool_executed(self, session_id: str, task_id: str, tool_call_id: str) -> bool:
        return (session_id, task_id, tool_call_id) in self.executed

    def record_tool_execution(self, **kwargs: Any) -> bool:
        key = (kwargs["session_id"], kwargs["task_id"], kwargs["tool_call_id"])
        if key in self.executed:
            return False
        self.executed.add(key)
        self.rows.append(kwargs)
        return True


def ctx(settings, **overrides: Any) -> ToolContext:
    values: dict[str, Any] = {
        "session_id": "s1",
        "task_id": "t1",
        "settings": settings,
        "desktop": FakeDesktop(),
        "browser": FakeBrowser(),
    }
    values.update(overrides)
    return ToolContext(**values)


def approve() -> Any:
    async def _confirm(prompt: str) -> bool:
        return True

    return _confirm


def decline() -> Any:
    async def _confirm(prompt: str) -> bool:
        return False

    return _confirm


# ---------------------------------------------------------------------------
# Catalogue / schemas
# ---------------------------------------------------------------------------


def test_catalogue_contains_core_tools_and_sanitised_schemas(tmp_path):
    registry = build_default_registry(make_settings(tmp_path))
    names = set(registry.names())
    assert {
        "desktop_screenshot",
        "desktop_click",
        "desktop_ui_tree",
        "browser_open",
        "browser_snapshot",
        "browser_click",
        "task_complete",
    } <= names
    assert "browser_eval_js" not in names  # disabled by default

    for schema in registry.schemas():
        assert "$defs" not in str(schema.parameters)
        assert schema.parameters.get("type") == "object"
        assert schema.description


async def test_desktop_open_application_starts_chrome_in_a_profile(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()

    result = await build_default_registry(settings).execute(
        tool_call_id="c1",
        name="desktop_open_application",
        arguments={"app": "chrome", "profile": "Profile 3"},
        ctx=ctx(settings, desktop=desktop),
    )

    assert result.ok
    assert result.data["app"] == "chrome"
    assert result.data["pid"] == 99
    assert desktop.calls == [
        ("open_application", {"app": "chrome", "profile": "Profile 3", "url": None})
    ]


async def test_desktop_open_application_rejects_profile_for_other_apps(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()

    result = await build_default_registry(settings).execute(
        tool_call_id="c1",
        name="desktop_open_application",
        arguments={"app": "notepad", "profile": "Default"},
        ctx=ctx(settings, desktop=desktop),
    )

    assert result.ok is False
    assert result.error is not None
    assert "only apply to Chrome" in str(result.error.detail)
    assert desktop.calls == []


async def test_desktop_tile_windows_places_two_windows_side_by_side(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()

    result = await build_default_registry(settings).execute(
        tool_call_id="c1",
        name="desktop_tile_windows",
        arguments={
            "left": {"title": "Visual Studio Code"},
            "right": {"handle": 44},
            "layout": "side_by_side",
        },
        ctx=ctx(settings, desktop=desktop),
    )

    assert result.ok
    assert result.data["verified"] is True
    assert result.data["layout"] == "side_by_side"
    assert [window["handle"] for window in result.data["windows"]] == [1, 44]
    assert desktop.calls[0] == (
        "tile_windows",
        {
            "left_title": "Visual Studio Code",
            "left_handle": None,
            "right_title": None,
            "right_handle": 44,
            "layout": "side_by_side",
            "gap": 0,
        },
    )


async def test_desktop_open_application_accepts_arbitrary_app_name(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()

    result = await build_default_registry(settings).execute(
        tool_call_id="c1",
        name="desktop_open_application",
        arguments={"app": "Microsoft Word"},
        ctx=ctx(settings, desktop=desktop),
    )

    assert result.ok
    assert desktop.calls == [
        ("open_application", {"app": "Microsoft Word", "profile": None, "url": None})
    ]


async def test_desktop_move_and_snap_window(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()
    registry = build_default_registry(settings)

    moved = await registry.execute(
        tool_call_id="c1",
        name="desktop_move_window",
        arguments={"title": "Untitled - Notepad", "x": 100, "y": 50, "width": 800, "height": 600},
        ctx=ctx(settings, desktop=desktop),
    )
    snapped = await registry.execute(
        tool_call_id="c2",
        name="desktop_snap_window",
        arguments={"handle": 77, "position": "right"},
        ctx=ctx(settings, desktop=desktop),
    )

    assert moved.ok
    assert moved.data["rect"] == {
        "left": 100,
        "top": 50,
        "right": 900,
        "bottom": 650,
        "width": 800,
        "height": 600,
    }
    assert snapped.ok
    assert snapped.data["position"] == "right"
    assert desktop.calls == [
        (
            "move_window",
            {
                "title": "Untitled - Notepad",
                "handle": None,
                "x": 100,
                "y": 50,
                "width": 800,
                "height": 600,
            },
        ),
        ("snap_window", {"title": None, "handle": 77, "position": "right"}),
    ]


async def test_desktop_type_text_forwards_replace_flag(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()

    result = await build_default_registry(settings).execute(
        tool_call_id="c1",
        name="desktop_type_text",
        arguments={"text": "sample.txt", "submit": True, "replace": True},
        ctx=ctx(settings, desktop=desktop, confirm=approve()),
    )

    assert result.ok
    assert desktop.calls == [("type_text", {"text": "sample.txt", "submit": True, "replace": True})]


async def test_desktop_open_application_accepts_vscode(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()

    result = await build_default_registry(settings).execute(
        tool_call_id="c1",
        name="desktop_open_application",
        arguments={"app": "vscode"},
        ctx=ctx(settings, desktop=desktop),
    )

    assert result.ok
    assert desktop.calls == [("open_application", {"app": "vscode", "profile": None, "url": None})]


def test_js_tool_only_registered_when_allowed(tmp_path):
    settings = make_settings(tmp_path, browser_allow_js_eval=True)
    assert "browser_eval_js" in build_default_registry(settings)


def test_profile_tools_are_registered(tmp_path):
    registry = build_default_registry(make_settings(tmp_path))
    assert {"browser_list_profiles", "browser_connect_profile"} <= set(registry.names())
    # Choosing/opening a Chrome profile is reversible and must not prompt.
    assert registry.risk_of("browser_connect_profile") is RiskLevel.SAFE


async def test_browser_list_profiles_reports_the_active_profile(tmp_path):
    settings = make_settings(tmp_path)
    browser = FakeBrowser()

    result = await build_default_registry(settings).execute(
        tool_call_id="c1",
        name="browser_list_profiles",
        arguments={},
        ctx=ctx(settings, browser=browser),
    )

    assert result.ok
    assert result.data["active"] == "Default"
    assert [entry["directory"] for entry in result.data["profiles"]] == ["Default", "Profile 3"]
    assert result.data["profiles"][1]["label"] == "iitj.ac.in"
    assert result.data["profiles"][0]["active"] is True
    assert result.data["profiles"][1]["active"] is False


async def test_browser_connect_profile_switches_and_returns_a_snapshot(tmp_path):
    settings = make_settings(tmp_path)
    browser = FakeBrowser()

    result = await build_default_registry(settings).execute(
        tool_call_id="c1",
        name="browser_connect_profile",
        arguments={"profile": "iitj.ac.in"},
        ctx=ctx(settings, browser=browser, confirm=approve()),
    )

    assert result.ok
    assert result.data["switched_to"] == "Profile 3"
    assert result.data["profile"] == "Profile 3"
    assert result.data["profile_name"] == "iitj.ac.in"
    assert "use_profile:iitj.ac.in" in browser.calls


def test_registry_rejects_duplicate_registration():
    registry = ToolRegistry()
    tool = Tool(
        name="x",
        description="d",
        args_model=TaskCompleteArgs,
        handler=lambda *_: None,
    )
    registry.register(tool)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(tool)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


async def test_invalid_arguments_are_structured(tmp_path):
    registry = build_default_registry(make_settings(tmp_path))
    result = await registry.execute(
        tool_call_id="c1", name="desktop_click", arguments={}, ctx=ctx(make_settings(tmp_path))
    )
    assert result.ok is False
    assert result.error.kind is ToolErrorKind.INVALID_ARGUMENTS
    assert result.error.detail["fields"]
    assert "element_id" in str(result.error.detail)


async def test_unknown_tool_is_not_found(tmp_path):
    registry = build_default_registry(make_settings(tmp_path))
    result = await registry.execute(
        tool_call_id="c1", name="launch_missiles", arguments={}, ctx=ctx(make_settings(tmp_path))
    )
    assert result.error.kind is ToolErrorKind.NOT_FOUND


async def test_extra_arguments_are_rejected(tmp_path):
    registry = build_default_registry(make_settings(tmp_path))
    result = await registry.execute(
        tool_call_id="c1",
        name="desktop_screenshot",
        arguments={"region": None, "sneaky": True},
        ctx=ctx(make_settings(tmp_path)),
    )
    assert result.error.kind is ToolErrorKind.INVALID_ARGUMENTS


# ---------------------------------------------------------------------------
# Risk gating
# ---------------------------------------------------------------------------


async def test_confirmed_caution_tool_runs_once(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()
    recorder = FakeRecorder()
    context = ctx(settings, desktop=desktop, recorder=recorder, confirm=approve())
    registry = build_default_registry(settings)

    result = await registry.execute(
        tool_call_id="c1",
        name="desktop_click",
        arguments={"x": 10, "y": 20},
        ctx=context,
    )
    assert result.ok
    assert desktop.calls[0][0] == "click"
    assert rec_status(recorder) == ["ok"]

    replay = await registry.execute(
        tool_call_id="c1",
        name="desktop_click",
        arguments={"x": 10, "y": 20},
        ctx=context,
    )
    assert replay.ok and replay.deduplicated
    assert sum(1 for name, _ in desktop.calls if name == "click") == 1


def rec_status(recorder: FakeRecorder) -> list[str]:
    return [row["status"] for row in recorder.rows]


async def test_declined_confirmation_is_denied_and_not_executed(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()
    recorder = FakeRecorder()
    registry = build_default_registry(settings)
    result = await registry.execute(
        tool_call_id="c1",
        name="desktop_click",
        arguments={"element_id": "e1"},
        ctx=ctx(settings, desktop=desktop, recorder=recorder, confirm=decline()),
    )
    assert result.error.kind is ToolErrorKind.DENIED
    assert "declined" in result.error.message
    assert desktop.calls == []
    assert rec_status(recorder) == ["denied"]


async def test_safety_mode_never_blocks_risky_but_allows_reads(tmp_path):
    settings = make_settings(tmp_path, safety_mode=SafetyMode.NEVER)
    desktop = FakeDesktop()
    registry = build_default_registry(settings)
    context = ctx(settings, desktop=desktop)

    read = await registry.execute(
        tool_call_id="c1", name="desktop_list_windows", arguments={}, ctx=context
    )
    assert read.ok

    write = await registry.execute(
        tool_call_id="c2", name="desktop_click", arguments={"x": 1, "y": 2}, ctx=context
    )
    assert write.error.kind is ToolErrorKind.DENIED
    assert "SAFETY_MODE=never" in write.error.message


async def test_dry_run_blocks_writes_but_allows_screenshots(tmp_path):
    settings = make_settings(tmp_path, dry_run=True)
    desktop = FakeDesktop()
    registry = build_default_registry(settings)
    context = ctx(settings, desktop=desktop, confirm=approve())

    shot = await registry.execute(
        tool_call_id="c1", name="desktop_screenshot", arguments={}, ctx=context
    )
    assert shot.ok

    click = await registry.execute(
        tool_call_id="c2", name="desktop_click", arguments={"x": 1, "y": 2}, ctx=context
    )
    assert click.error.kind is ToolErrorKind.DENIED
    assert "DRY_RUN" in click.error.message
    assert not any(name == "click" for name, _ in desktop.calls)


async def test_destructive_only_runs_clicks_and_typing_without_prompt(tmp_path):
    settings = make_settings(tmp_path, safety_mode=SafetyMode.DESTRUCTIVE_ONLY)
    desktop = FakeDesktop()
    browser = FakeBrowser()
    prompts: list[str] = []

    async def confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return True

    registry = build_default_registry(settings)
    context = ctx(settings, desktop=desktop, browser=browser, confirm=confirm)

    desktop_click = await registry.execute(
        tool_call_id="c1", name="desktop_click", arguments={"x": 1, "y": 2}, ctx=context
    )
    browser_click = await registry.execute(
        tool_call_id="c2",
        name="browser_click",
        arguments={"target": "e12", "target_kind": "ref"},
        ctx=context,
    )

    assert desktop_click.ok and browser_click.ok
    assert prompts == []
    assert any(name == "click" for name, _ in desktop.calls)
    assert "click:ref:e12:left" in browser.calls


async def test_destructive_only_still_requires_confirmation_for_closing(tmp_path):
    settings = make_settings(tmp_path, safety_mode=SafetyMode.DESTRUCTIVE_ONLY)
    desktop = FakeDesktop()
    browser = FakeBrowser()
    prompts: list[str] = []

    async def decline_with_log(prompt: str) -> bool:
        prompts.append(prompt)
        return False

    registry = build_default_registry(settings)
    context = ctx(settings, desktop=desktop, browser=browser, confirm=decline_with_log)

    close_window = await registry.execute(
        tool_call_id="c1",
        name="desktop_close_window",
        arguments={"title": "Notepad"},
        ctx=context,
    )
    close_tab = await registry.execute(
        tool_call_id="c2",
        name="browser_close_tab",
        arguments={"index": 0},
        ctx=context,
    )

    assert close_window.error.kind is ToolErrorKind.DENIED
    assert close_tab.error.kind is ToolErrorKind.DENIED
    assert len(prompts) == 2
    assert not any(name == "close_window" for name, _ in desktop.calls)
    assert not any(call.startswith("close_tab") for call in browser.calls)

    # With no interactive channel at all, destructive tools are refused too.
    no_channel = ctx(settings, desktop=desktop, browser=browser)
    refused = await registry.execute(
        tool_call_id="c3", name="desktop_close_window", arguments={"handle": 1}, ctx=no_channel
    )
    assert refused.error.kind is ToolErrorKind.DENIED
    assert "confirmation" in refused.error.message.lower()
    assert not any(name == "close_window" for name, _ in desktop.calls)


async def test_destructive_only_respects_dry_run_for_clicks(tmp_path):
    settings = make_settings(tmp_path, safety_mode=SafetyMode.DESTRUCTIVE_ONLY, dry_run=True)
    desktop = FakeDesktop()
    registry = build_default_registry(settings)
    context = ctx(settings, desktop=desktop, confirm=approve())

    click = await registry.execute(
        tool_call_id="c1", name="desktop_click", arguments={"x": 1, "y": 2}, ctx=context
    )

    assert click.error.kind is ToolErrorKind.DENIED
    assert "DRY_RUN" in click.error.message
    assert not any(name == "click" for name, _ in desktop.calls)


async def test_always_mode_confirms_reads_and_denies_without_channel(tmp_path):
    settings = make_settings(tmp_path, safety_mode=SafetyMode.ALWAYS)
    registry = build_default_registry(settings)
    result = await registry.execute(
        tool_call_id="c1",
        name="desktop_screenshot",
        arguments={},
        ctx=ctx(settings),
    )
    assert result.error.kind is ToolErrorKind.DENIED
    assert "confirmation" in result.error.message.lower()


async def test_missing_backend_is_unavailable(tmp_path):
    settings = make_settings(tmp_path)
    registry = build_default_registry(settings)
    result = await registry.execute(
        tool_call_id="c1",
        name="browser_snapshot",
        arguments={},
        ctx=ctx(settings, browser=None),
    )
    assert result.error.kind is ToolErrorKind.UNAVAILABLE


# ---------------------------------------------------------------------------
# Execution semantics
# ---------------------------------------------------------------------------


async def test_backend_error_kind_is_mapped(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()
    desktop.click_error = BackendError(BackendErrorKind.NOT_FOUND, "element disappeared")
    registry = build_default_registry(settings)
    result = await registry.execute(
        tool_call_id="c1",
        name="desktop_click",
        arguments={"element_id": "e9"},
        ctx=ctx(settings, desktop=desktop, confirm=approve()),
    )
    assert result.error.kind is ToolErrorKind.NOT_FOUND
    assert "element disappeared" in result.error.message


async def test_timeout_is_structured(tmp_path):
    settings = make_settings(tmp_path)

    async def slow(_args, _ctx) -> dict[str, Any]:
        await asyncio.sleep(5)
        return {}

    registry = ToolRegistry(default_timeout_s=1)
    registry.register(
        Tool(
            name="slow_tool",
            description="slow",
            args_model=TaskCompleteArgs,
            handler=slow,
            timeout_s=0.05,
        )
    )
    result = await registry.execute(
        tool_call_id="c1",
        name="slow_tool",
        arguments={"summary": "wait"},
        ctx=ctx(settings),
    )
    assert result.error.kind is ToolErrorKind.TIMEOUT
    assert result.error.retryable


async def test_secrets_in_errors_are_redacted(tmp_path):
    settings = make_settings(tmp_path)

    async def leaky(_args, _ctx) -> dict[str, Any]:
        raise RuntimeError("upstream said api_key=supersecretvalue123 failed")

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="leaky",
            description="leaky",
            args_model=TaskCompleteArgs,
            handler=leaky,
        )
    )
    result = await registry.execute(
        tool_call_id="c1",
        name="leaky",
        arguments={"summary": "x"},
        ctx=ctx(settings),
    )
    assert "supersecretvalue" not in result.error.message
    assert "supersecretvalue" not in result.observation()


async def test_task_complete_is_terminal(tmp_path):
    registry = build_default_registry(make_settings(tmp_path))
    result = await registry.execute(
        tool_call_id="c1",
        name="task_complete",
        arguments={"summary": "Opened Chrome and searched", "success": True},
        ctx=ctx(make_settings(tmp_path)),
    )
    assert result.ok and result.terminal
    assert result.data["summary"].startswith("Opened Chrome")


async def test_screenshot_is_attached(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()
    seen: list[ScreenCapture] = []
    registry = build_default_registry(settings)
    result = await registry.execute(
        tool_call_id="c1",
        name="desktop_screenshot",
        arguments={},
        ctx=ctx(settings, desktop=desktop, on_screenshot=seen.append),
    )
    assert result.ok
    assert seen and seen[0].width == 100
    assert "base64" not in str(result.data)


async def test_cancellation_blocks_execution(tmp_path):
    settings = make_settings(tmp_path)
    desktop = FakeDesktop()
    registry = build_default_registry(settings)
    result = await registry.execute(
        tool_call_id="c1",
        name="desktop_click",
        arguments={"x": 1, "y": 2},
        ctx=ctx(settings, desktop=desktop, confirm=approve(), is_cancelled=lambda: True),
    )
    assert result.error.kind is ToolErrorKind.CANCELLED
    assert desktop.calls == []


async def test_result_observation_is_model_friendly(tmp_path):
    registry = build_default_registry(make_settings(tmp_path))
    result = await registry.execute(
        tool_call_id="c1",
        name="desktop_list_windows",
        arguments={},
        ctx=ctx(make_settings(tmp_path)),
    )
    assert result.observation().startswith("OK desktop_list_windows:")
    assert "Notepad" in result.observation()


# ---------------------------------------------------------------------------
# Safety helpers
# ---------------------------------------------------------------------------


def test_arguments_summary_masks_secrets():
    summary = summarize_arguments(
        {"text": "hello", "password": "hunter2hunter2", "url": "https://x.test/?token=abcdef123456"}
    )
    assert "hunter2hunter2" not in summary
    assert "abcdef123456" not in summary
    assert "***" in summary


async def test_gate_denies_when_confirmation_raises():
    gate = SafetyGate(SafetyMode.RISKY_ONLY, confirm=bad_confirm())
    decision = await gate.check(
        tool_name="desktop_click",
        risk=RiskLevel.CAUTION,
        description="click",
        arguments={"x": 1, "y": 2},
    )
    assert decision.denied
    assert "confirmation failed" in decision.reason


def bad_confirm():
    async def _confirm(_: str) -> bool:
        raise RuntimeError("terminal gone")

    return _confirm
