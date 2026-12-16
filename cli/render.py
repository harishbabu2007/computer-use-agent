"""Rich rendering for the interactive shell and one-shot runs.

All model text is printed through ``rich.text.Text`` so page content or model
output can never inject console markup. Rendering happens on the main thread
only; the agent loop hands work over through the shell's event queue.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent.hooks import TaskResult
from computer.types import ScreenCapture
from config.settings import Settings
from memory.models import Message, Session
from models.schemas import ToolCall
from tools.schemas import RiskLevel, ToolResult

_RISK_STYLE = {
    RiskLevel.SAFE: "cyan",
    RiskLevel.CAUTION: "yellow",
    RiskLevel.DESTRUCTIVE: "red",
}


def _shorten(value: str, limit: int) -> str:
    value = " ".join(value.split())
    if len(value) <= limit:
        return value
    return value[: limit - 1] + "…"


def _age(timestamp: str) -> str:
    try:
        from memory.session_manager import SessionManager

        return SessionManager.relative_age(timestamp)
    except Exception:
        return timestamp


class Renderer:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()
        self._line_open = False

    # --- transcript -------------------------------------------------------
    def stream(self, delta: str) -> None:
        if not delta:
            return
        self._line_open = True
        self.console.print(Text(delta), end="", highlight=False, soft_wrap=True)

    def newline(self) -> None:
        if self._line_open:
            self.console.print()
            self._line_open = False

    def status(self, message: str) -> None:
        self.newline()
        self.console.print(Text(f"· {message}", style="dim"))

    def info(self, message: str) -> None:
        self.newline()
        self.console.print(Text(message, style="bright_black"))

    def warn(self, message: str) -> None:
        self.newline()
        self.console.print(Text(f"! {message}", style="yellow"))

    def error(self, message: str) -> None:
        self.newline()
        self.console.print(Text(f"✖ {message}", style="bold red"))

    # --- tools ------------------------------------------------------------
    def tool_call(self, call: ToolCall, risk: RiskLevel) -> None:
        self.newline()
        style = _RISK_STYLE.get(risk, "cyan")
        arguments = _shorten(json.dumps(call.arguments, ensure_ascii=False, default=str), 180)
        line = Text()
        line.append("→ ", style=style)
        line.append(call.name, style=f"bold {style}")
        if arguments and arguments != "{}":
            line.append(f" {arguments}", style="dim")
        if risk is not RiskLevel.SAFE:
            line.append(f"  [{risk.value}]", style=style)
        self.console.print(line)

    def tool_result(self, result: ToolResult) -> None:
        self.newline()
        if result.deduplicated:
            self.console.print(Text(f"  ↺ {result.tool}: skipped duplicate", style="dim"))
            return
        if result.ok:
            detail = _shorten(str(result.data), 160) if result.data else ""
            line = Text("  ✓ ", style="green")
            line.append(result.tool, style="green")
            if detail and detail != "{}":
                line.append(f" {detail}", style="dim")
            self.console.print(line)
            return
        kind = result.error.kind.value if result.error else "error"
        message = result.error.message if result.error else "unknown failure"
        line = Text("  ✖ ", style="red")
        line.append(f"{result.tool} [{kind}]", style="red")
        line.append(f" {_shorten(message, 200)}", style="dim")
        self.console.print(line)

    def screenshot(self, capture: ScreenCapture) -> None:
        if capture.path is not None:
            self.console.print(Text(f"  ⧉ screenshot {capture.path.name}", style="dim"))

    # --- results ----------------------------------------------------------
    def result(self, result: TaskResult) -> None:
        self.newline()
        body = result.summary or result.text or result.error or "No output."
        stats = (
            f"{result.iterations} turn(s), {result.actions} action(s), stop={result.stop_reason}"
        )
        style = (
            "green" if result.success else ("yellow" if result.stop_reason != "error" else "red")
        )
        title = "Done" if result.success else "Stopped"
        self.console.print(
            Panel(
                Text(body),
                title=title,
                subtitle=stats,
                border_style=style,
                padding=(0, 1),
            )
        )

    # --- settings / sessions ---------------------------------------------
    def banner(self, settings: Settings, session: Session) -> None:
        lines = [
            Text("Local computer-use agent", style="bold"),
            Text(
                f"Chrome: {settings.chrome_connection_mode.value} "
                f"(profile {settings.chrome_profile_dir}) · "
                f"vision: {settings.vision_mode.value} · "
                f"safety: {settings.safety_mode.value}"
            ),
            Text(
                f"Emergency stop: {settings.emergency_hotkey} or Ctrl+C · "
                f"session {session.session_id}"
            ),
            Text("Type a task, or /help for commands. /exit quits.", style="dim"),
        ]
        self.console.print(
            Panel(
                Text("\n").join(lines),
                border_style="blue",
                padding=(0, 1),
            )
        )

    def sessions_table(self, sessions: Sequence[Session], active_id: str | None) -> None:
        table = Table(title="Sessions", show_lines=False)
        table.add_column("#", justify="right", style="dim")
        table.add_column("id", style="cyan")
        table.add_column("title", overflow="fold")
        table.add_column("age", style="dim")
        table.add_column("tokens", justify="right", style="dim")
        for index, session in enumerate(sessions, start=1):
            marker = "*" if session.session_id == active_id else " "
            table.add_row(
                str(index),
                session.session_id,
                f"{marker} {session.title}",
                _age(session.updated_at),
                str(session.token_estimate),
            )
        self.console.print(table)

    def history(self, messages: Sequence[Message], *, chars: int = 400) -> None:
        if not messages:
            self.info("No messages in this session yet.")
            return
        for message in messages:
            when = message.created_at
            with contextlib.suppress(ValueError):
                when = datetime.fromisoformat(message.created_at).strftime("%H:%M:%S")
            role_style = "blue" if message.role == "user" else "green"
            header = Text()
            header.append(f"{message.role}", style=f"bold {role_style}")
            header.append(f" {when}", style="dim")
            self.console.print(header)
            self.console.print(Text(_shorten(message.content, chars), style="dim"))
            self.console.print()

    def help_table(self, rows: Sequence[tuple[str, str]]) -> None:
        table = Table(title="Commands", show_header=False, box=None)
        table.add_column("command", style="cyan", no_wrap=True)
        table.add_column("description")
        for command, description in rows:
            table.add_row(command, description)
        self.console.print(table)
        self.console.print(
            Text(
                "Ctrl+C interrupts a running task; the emergency hotkey works globally.",
                style="dim",
            )
        )

    def farewell(self) -> None:
        self.newline()
        self.console.print(Text("Session saved. Bye.", style="dim"))


__all__ = ["Renderer"]
