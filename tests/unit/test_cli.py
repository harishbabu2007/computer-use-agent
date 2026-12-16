"""CLI tests for the pure parts: commands, rendering, retention and wiring.

The prompt_toolkit shell is exercised indirectly; these tests never start a
background loop, Chrome or the real desktop.
"""

from __future__ import annotations

import asyncio
import io
import os
import time
from types import SimpleNamespace

import pytest
from rich.console import Console

from agent.hooks import TaskResult
from cli import maintenance
from cli.commands import HELP_ROWS, SlashCommands
from cli.hotkey import MOD_ALT, MOD_CONTROL, MOD_SHIFT, parse_hotkey
from cli.interface import InteractiveShell
from cli.maintenance import purge_screenshots
from cli.render import Renderer
from cli.runtime import _build_browser, build_runtime
from computer.types import LaunchedApplication
from config.settings import Settings
from memory.message_store import MessageStore
from memory.models import Session
from memory.session_manager import SessionManager
from models.schemas import ToolCall
from tests.conftest import make_settings
from tools.schemas import RiskLevel, ToolErrorInfo, ToolErrorKind, ToolResult

# ---------------------------------------------------------------------------
# Screenshot retention
# ---------------------------------------------------------------------------


def _write(path, size: int, *, age_hours: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    if age_hours:
        stamp = time.time() - age_hours * 3600
        os.utime(path, (stamp, stamp))


def test_purge_removes_only_expired_screenshots(tmp_path):
    settings = make_settings(tmp_path, screenshot_retention_hours=24)
    settings.prepare_directories()
    old = settings.screenshot_dir / "old.jpg"
    fresh = settings.screenshot_dir / "fresh.jpg"
    _write(old, 10, age_hours=48)
    _write(fresh, 10, age_hours=1)

    result = purge_screenshots(settings)

    assert result.deleted == 1
    assert result.bytes_freed == 10
    assert not old.exists()
    assert fresh.exists()


def test_zero_retention_disables_the_age_rule(tmp_path):
    settings = make_settings(tmp_path, screenshot_retention_hours=0)
    settings.prepare_directories()
    ancient = settings.screenshot_dir / "ancient.jpg"
    _write(ancient, 10, age_hours=10_000)

    result = purge_screenshots(settings)

    assert result.deleted == 0
    assert ancient.exists()


def test_size_cap_deletes_the_oldest_files_first(tmp_path, monkeypatch):
    monkeypatch.setattr(maintenance, "MAX_SCREENSHOT_BYTES", 100)
    settings = make_settings(tmp_path, screenshot_retention_hours=24)
    settings.prepare_directories()
    oldest = settings.screenshot_dir / "a.jpg"
    middle = settings.screenshot_dir / "b.jpg"
    newest = settings.screenshot_dir / "c.jpg"
    _write(oldest, 60, age_hours=3)
    _write(middle, 60, age_hours=2)
    _write(newest, 60, age_hours=1)

    result = purge_screenshots(settings)

    assert result.deleted == 2
    assert not oldest.exists() and not middle.exists()
    assert newest.exists()


def test_purge_is_a_no_op_without_a_directory(tmp_path):
    settings = make_settings(tmp_path)
    assert not settings.screenshot_dir.exists()

    result = purge_screenshots(settings)

    assert result.deleted == 0


# ---------------------------------------------------------------------------
# Hotkey parsing
# ---------------------------------------------------------------------------


def test_parse_default_emergency_hotkey():
    spec = parse_hotkey("ctrl+alt+shift+q")
    assert spec.modifiers == MOD_CONTROL | MOD_ALT | MOD_SHIFT
    assert spec.vk == ord("Q")
    assert spec.combination == "ctrl+alt+shift+q"


def test_parse_function_key_and_named_key():
    assert parse_hotkey("ctrl+f12").vk == 0x7B
    assert parse_hotkey("alt+space").vk == 0x20


@pytest.mark.parametrize(
    "combination",
    ["", "ctrl", "q", "ctrl+q+w", "ctrl+nope"],
)
def test_invalid_hotkeys_are_rejected(combination):
    with pytest.raises(ValueError):
        parse_hotkey(combination)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _renderer() -> tuple[Renderer, io.StringIO]:
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False, width=100, color_system=None)
    return Renderer(console), buffer


def test_streaming_text_closes_the_line_before_status():
    renderer, buffer = _renderer()
    renderer.stream("hello")
    renderer.stream(" world")
    renderer.status("thinking")

    output = buffer.getvalue()
    assert "hello world" in output
    assert "· thinking" in output


def test_tool_lines_show_risk_and_structured_errors():
    renderer, buffer = _renderer()
    renderer.tool_call(
        ToolCall(id="1", name="browser_click", arguments={"target": "Go"}), RiskLevel.SAFE
    )
    renderer.tool_result(ToolResult(tool="browser_click", ok=True, data={"clicked": "Go"}))
    renderer.tool_result(
        ToolResult(
            tool="browser_click",
            ok=False,
            error=ToolErrorInfo(kind=ToolErrorKind.NOT_FOUND, message="no element matched"),
        )
    )
    renderer.tool_result(ToolResult(tool="fake", ok=True, deduplicated=True))

    output = buffer.getvalue()
    assert "browser_click" in output
    assert "not_found" in output
    assert "skipped duplicate" in output


def test_model_text_is_never_interpreted_as_markup():
    renderer, buffer = _renderer()
    renderer.stream("[bold red]not markup[/]")

    assert "[bold red]not markup[/]" in buffer.getvalue()


def test_result_panel_reports_stats_and_failure():
    renderer, buffer = _renderer()
    renderer.result(
        TaskResult(
            task_id="t1",
            success=False,
            summary="Could not sign in",
            stop_reason="max_actions",
            iterations=3,
            actions=5,
        )
    )

    output = buffer.getvalue()
    assert "Could not sign in" in output
    assert "max_actions" in output
    assert "Stopped" in output


# ---------------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------------


@pytest.fixture()
def shell_parts(db):
    sessions = SessionManager(db)
    messages = MessageStore(db)
    renderer, buffer = _renderer()
    asked: list[str] = []

    def confirm(prompt: str) -> bool:
        asked.append(prompt)
        return True

    commands = SlashCommands(sessions, messages, renderer, confirm=confirm)
    return commands, sessions, messages, buffer, asked


def test_help_and_exit(shell_parts):
    commands, _, _, buffer, _ = shell_parts

    assert commands.dispatch("/help") is True
    assert any(command.startswith("/sessions") for command, _ in HELP_ROWS)
    assert "/sessions" in buffer.getvalue()
    assert commands.dispatch("/exit") is False


def test_unknown_command_keeps_the_shell_alive(shell_parts):
    commands, _, _, buffer, _ = shell_parts

    assert commands.dispatch("/nope") is True
    assert "Unknown command" in buffer.getvalue()


def test_new_rename_and_sessions(shell_parts):
    commands, sessions, _, buffer, _ = shell_parts

    commands.dispatch("/new Project alpha")
    active = sessions.get_active()
    assert active.title == "Project alpha"
    assert "New session" in buffer.getvalue()

    commands.dispatch("/rename Renamed project")
    assert sessions.get(active.session_id).title == "Renamed project"

    commands.dispatch("/sessions")
    assert "Renamed project" in buffer.getvalue()


def test_switch_by_prefix_and_index(shell_parts):
    commands, sessions, _, buffer, _ = shell_parts

    first = sessions.create("First")
    second = sessions.create("Second")
    sessions.set_active(first.session_id)

    commands.dispatch(f"/switch {second.session_id[:6]}")
    assert sessions.get_active().session_id == second.session_id

    commands.dispatch("/switch 1")
    assert sessions.get_active().session_id in {first.session_id, second.session_id}
    assert "Switched to" in buffer.getvalue()


class _FixedSessionList:
    """Minimal SessionManager stand-in with a deterministic order."""

    def __init__(self, sessions: list[Session]) -> None:
        self._sessions = sessions

    def list(self, *args: object, **kwargs: object) -> list[Session]:
        return list(self._sessions)


def _fake_session(session_id: str, title: str) -> Session:
    return Session(
        session_id=session_id,
        title=title,
        status="active",
        summary=None,
        summary_updated_at=None,
        token_estimate=0,
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
    )


def _resolve_against(references: list[Session], reference: str):
    renderer, buffer = _renderer()
    commands = SlashCommands(
        _FixedSessionList(references),  # type: ignore[arg-type]
        messages=None,  # type: ignore[arg-type]
        renderer=renderer,
        confirm=lambda _: True,
    )
    return commands._resolve(reference), buffer.getvalue()


def test_digit_only_id_prefix_is_preferred_over_a_list_index():
    sessions = [_fake_session("94463512", "numeric id"), _fake_session("ab12cd34", "other")]

    resolved, output = _resolve_against(sessions, "944635")

    assert resolved is not None and resolved.session_id == "94463512"
    assert output == ""


def test_short_numbers_still_mean_list_positions():
    sessions = [_fake_session("21234567", "starts with two"), _fake_session("ab12cd34", "second")]

    resolved, _ = _resolve_against(sessions, "2")

    assert resolved is not None and resolved.session_id == "ab12cd34"


def test_numeric_reference_falls_back_to_an_id_when_no_index_matches():
    sessions = [_fake_session("1234abcd", "short prefix")]

    resolved, _ = _resolve_against(sessions, "123")

    assert resolved is not None and resolved.session_id == "1234abcd"


def test_unknown_numeric_reference_reports_a_list_number_error():
    sessions = [_fake_session("94463512", "numeric id")]

    resolved, output = _resolve_against(sessions, "777777")

    assert resolved is None
    assert "No session #777777" in output


def test_switch_reports_ambiguous_or_missing_references(shell_parts):
    commands, sessions, _, buffer, _ = shell_parts

    sessions.create("Alpha one")
    sessions.create("Alpha two")
    commands.dispatch("/switch Alpha")
    assert "matches 2 sessions" in buffer.getvalue()

    commands.dispatch("/switch zzzzzz")
    assert "No session matches" in buffer.getvalue()


def test_history_shows_recent_messages(shell_parts):
    commands, sessions, messages, buffer, _ = shell_parts
    active = sessions.get_active()
    messages.add(active.session_id, "user", "Find the invoice")
    messages.add(active.session_id, "assistant", "I found it.")

    commands.dispatch("/history 10")

    output = buffer.getvalue()
    assert "Find the invoice" in output
    assert "I found it." in output


def test_clear_asks_for_confirmation_and_removes_messages(shell_parts):
    commands, sessions, messages, buffer, asked = shell_parts
    active = sessions.get_active()
    messages.add(active.session_id, "user", "secret")

    commands.dispatch("/clear")

    assert asked and "Delete all messages" in asked[0]
    assert messages.count(active.session_id) == 0
    assert "Cleared 1 message" in buffer.getvalue()


def test_delete_active_session_replaces_it(shell_parts):
    commands, sessions, _, buffer, _ = shell_parts
    active = sessions.get_active()
    sessions.create("Another conversation")
    sessions.set_active(active.session_id)

    commands.dispatch("/delete")

    assert active.session_id not in {s.session_id for s in sessions.list()}
    assert "Deleted" in buffer.getvalue()
    assert sessions.get_active() is not None


def test_delete_accepts_an_id_and_cancellation_keeps_it(shell_parts):
    commands, sessions, _, buffer, asked = shell_parts
    doomed = sessions.create("Doomed")
    sessions.set_active(doomed.session_id)
    commands.confirm = lambda prompt: False

    commands.dispatch(f"/delete {doomed.session_id[:6]}")

    assert sessions.get(doomed.session_id).title == "Doomed"
    assert "Cancelled" in buffer.getvalue()
    assert not asked  # replaced by the lambda above


def test_stop_is_informational(shell_parts):
    commands, _, _, buffer, _ = shell_parts

    assert commands.dispatch("/stop") is True
    assert "Ctrl+C" in buffer.getvalue()


def test_is_command_detection():
    assert SlashCommands.is_command("  /help")
    assert not SlashCommands.is_command("open chrome")


# ---------------------------------------------------------------------------
# Runtime wiring
# ---------------------------------------------------------------------------


def test_build_runtime_wires_orchestrator_and_tools(tmp_path):
    settings: Settings = make_settings(tmp_path)

    runtime = build_runtime(settings)
    try:
        assert runtime.orchestrator.registry is runtime.registry
        assert runtime.orchestrator.router is runtime.router
        assert runtime.orchestrator.sessions is runtime.sessions
        assert "task_complete" in runtime.registry
        assert "browser_click" in runtime.registry
        assert runtime.orchestrator.summarizer is not None
        active = runtime.active_session()
        assert active.session_id == runtime.sessions.get_active().session_id
    finally:
        asyncio.run(runtime.aclose())


# ---------------------------------------------------------------------------
# Windows-first Chrome launch
# ---------------------------------------------------------------------------


class LaunchDesktop:
    def __init__(self, running: set[str]) -> None:
        self.running = running
        self.opened: list[tuple[str, str | None, str | None]] = []
        self.moves = 0

    async def open_application(
        self, *, app: str, profile: str | None = None, url: str | None = None
    ) -> LaunchedApplication:
        self.opened.append((app, profile, url))
        if app == "chrome" and profile:
            self.running.add(profile)
        return LaunchedApplication(app=app, executable="chrome.exe", pid=7, detail="started")

    async def bring_windows_to_current_desktop(self) -> int:
        self.moves += 1
        return 1


def test_browser_launcher_opens_chrome_through_windows_first(tmp_path, monkeypatch):
    running: set[str] = set()
    desktop = LaunchDesktop(running)
    monkeypatch.setattr("computer.chrome_detect.running_profile_directories", lambda: set(running))
    browser = _build_browser(make_settings(tmp_path), desktop)

    note = asyncio.run(browser._profile_launcher("Profile 3"))

    assert desktop.opened == [("chrome", "Profile 3", None)]
    assert desktop.moves == 1
    assert "opened Chrome profile 'Profile 3' through Windows" in note


def test_browser_launcher_reuses_an_already_running_profile(tmp_path, monkeypatch):
    running = {"Profile 3"}
    desktop = LaunchDesktop(running)
    monkeypatch.setattr("computer.chrome_detect.running_profile_directories", lambda: set(running))
    browser = _build_browser(make_settings(tmp_path), desktop)

    note = asyncio.run(browser._profile_launcher("Profile 3"))

    assert desktop.opened == []
    assert desktop.moves == 1
    assert "already running" in note


# ---------------------------------------------------------------------------
# Interactive shell plumbing (threads, queue, confirmations)
# ---------------------------------------------------------------------------


class StubRuntime:
    """Duck-typed Runtime: no providers, Chrome or desktop involved."""

    def __init__(self, settings: Settings, *, ask: bool = False) -> None:
        self.settings = settings
        self.ask = ask
        self.closed = 0
        self.sessions = None
        self.messages = None

    def active_session(self):
        return SimpleNamespace(session_id="stub-session")

    async def run(self, text: str, hooks, *, session_id: str | None = None):
        hooks.text(f"working on {text}")
        hooks.status("thinking")
        if self.ask:
            approved = await hooks.confirm("Allow the test action?")
            hooks.text(f" approved={approved}")
        return TaskResult(
            task_id="stub-task",
            success=True,
            summary=f"finished {text}",
            stop_reason="answer",
            iterations=1,
            actions=0,
        )

    async def aclose(self) -> None:
        self.closed += 1


def test_interactive_shell_streams_a_task_from_the_loop_thread(tmp_path):
    settings = make_settings(tmp_path)
    settings.prepare_directories()
    renderer, buffer = _renderer()
    runtime = StubRuntime(settings)
    shell = InteractiveShell(runtime, renderer)  # type: ignore[arg-type]
    try:
        result = shell.run_task("hello")
    finally:
        shell.shutdown()

    output = buffer.getvalue()
    assert result is not None and result.success
    assert "working on hello" in output
    assert "finished hello" in output
    assert runtime.closed == 1


def test_interactive_shell_resolves_confirmation_through_the_queue(tmp_path):
    settings = make_settings(tmp_path)
    settings.prepare_directories()
    renderer, buffer = _renderer()
    runtime = StubRuntime(settings, ask=True)
    shell = InteractiveShell(runtime, renderer)  # type: ignore[arg-type]
    shell._confirm_sync = lambda prompt: True  # type: ignore[method-assign]
    try:
        result = shell.run_task("confirm")
    finally:
        shell.shutdown()

    assert result is not None and result.success
    assert "approved=True" in buffer.getvalue()


class _ScriptedPrompt:
    def __init__(self, lines: list[str]) -> None:
        self._lines = iter(lines)

    def prompt(self, _: str) -> str:
        return next(self._lines)


def test_shell_run_processes_a_task_and_exits_cleanly(tmp_path):
    settings = make_settings(tmp_path)
    settings.prepare_directories()
    renderer, buffer = _renderer()
    runtime = StubRuntime(settings)
    shell = InteractiveShell(runtime, renderer)  # type: ignore[arg-type]
    shell._prompt = _ScriptedPrompt(["hello", "/exit"])  # type: ignore[assignment]
    shell.hotkey.start = lambda: False  # type: ignore[method-assign]
    shell.hotkey.stop = lambda: None  # type: ignore[method-assign]

    shell.run()

    output = buffer.getvalue()
    assert "finished hello" in output
    assert "Bye" in output
    assert runtime.closed == 1
