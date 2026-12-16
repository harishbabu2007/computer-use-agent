"""Interactive prompt_toolkit shell.

Threading model:

* the main thread owns input and all Rich output;
* one background thread runs a persistent asyncio loop, so the Chrome
  connection survives across tasks;
* agent callbacks only enqueue events, which the main thread drains while the
  task runs;
* confirmations are futures resolved on the main thread by the same queue.

This keeps Playwright bound to a single event loop while input stays responsive
and Ctrl+C can request a safe stop.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import queue
import threading
import time
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.history import FileHistory

from agent.hooks import AgentHooks, TaskResult
from cli.commands import HELP_ROWS, SlashCommands
from cli.hotkey import EmergencyHotkey
from cli.render import Renderer
from cli.runtime import Runtime

log = logging.getLogger("agent.cli.interface")

_PROMPT = "you › "
_CONFIRM_PROMPT = "confirm › "

# Event tags carried through the queue.
_TEXT = "text"
_STATUS = "status"
_TOOL_CALL = "tool_call"
_TOOL_RESULT = "tool_result"
_SCREENSHOT = "screenshot"
_CONFIRM = "confirm"


class InteractiveShell:
    def __init__(self, runtime: Runtime, renderer: Renderer) -> None:
        self.runtime = runtime
        self.renderer = renderer
        self.settings = runtime.settings
        self.events: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self.cancel_event = threading.Event()
        self._closed = False

        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="agent-loop", daemon=True)
        self._thread.start()

        history_path = self.settings.data_dir / "cli-history"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        self._commands = [row[0].split(" ", 1)[0] for row in HELP_ROWS]
        self._history_path = history_path
        # PromptSession needs a real console; build it on first use so tests and
        # one-shot commands can import and construct the shell safely.
        self._prompt: Any = None
        self._confirm_prompt: Any = None

        self.commands = SlashCommands(
            runtime.sessions,
            runtime.messages,
            renderer,
            confirm=self._confirm_sync,
        )
        self.hotkey = EmergencyHotkey(self.cancel_event, self.settings.emergency_hotkey)

    # --- prompts ----------------------------------------------------------
    def _prompt_session(self) -> Any:
        if self._prompt is None:
            self._prompt = PromptSession(
                history=FileHistory(str(self._history_path)),
                completer=WordCompleter(self._commands, ignore_case=True),
                complete_while_typing=False,
                enable_history_search=True,
            )
        return self._prompt

    def _confirmation_session(self) -> Any:
        if self._confirm_prompt is None:
            self._confirm_prompt = PromptSession()
        return self._confirm_prompt

    # --- lifecycle --------------------------------------------------------
    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        with contextlib.suppress(RuntimeError):
            self.loop.run_forever()

    def run(self) -> None:
        self.hotkey.start()
        self.renderer.banner(self.settings, self.runtime.active_session())
        try:
            self._input_loop()
        finally:
            self.shutdown()

    def _input_loop(self) -> None:
        while True:
            try:
                raw = self._prompt_session().prompt(_PROMPT)
            except KeyboardInterrupt:
                self.renderer.info("Use /exit or Ctrl+D to quit.")
                continue
            except EOFError:
                return
            text = raw.strip()
            if not text:
                continue
            if SlashCommands.is_command(text):
                if not self.commands.dispatch(text):
                    return
                continue
            self.run_task(text)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.hotkey.stop()
        if self._thread.is_alive() and self.loop.is_running():
            try:
                closing = asyncio.run_coroutine_threadsafe(self.runtime.aclose(), self.loop)
                closing.result(timeout=20.0)
            except Exception:
                log.debug("runtime close failed", exc_info=True)
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._thread.join(timeout=5.0)
        else:
            with contextlib.suppress(Exception):
                self.loop.run_until_complete(self.runtime.aclose())
        with contextlib.suppress(Exception):
            self.loop.close()
        self.renderer.farewell()

    # --- tasks ------------------------------------------------------------
    def run_task(self, text: str) -> TaskResult | None:
        session_id = self.runtime.active_session().session_id
        self.cancel_event.clear()
        try:
            future = asyncio.run_coroutine_threadsafe(
                self.runtime.run(text, self._hooks(), session_id=session_id),
                self.loop,
            )
        except RuntimeError as exc:
            self.renderer.error(f"Agent loop is not running: {exc}")
            return None

        interrupted = False
        while not future.done():
            try:
                self._pump()
                time.sleep(0.02)
            except KeyboardInterrupt:
                if not interrupted:
                    interrupted = True
                    self.cancel_event.set()
                    self.renderer.status("Interrupt requested — finishing the current step safely…")
        self._pump()
        try:
            result = future.result()
        except Exception as exc:
            log.exception("task crashed")
            self.renderer.error(f"Task failed: {type(exc).__name__}: {exc}")
            return None
        self.renderer.result(result)
        return result

    def _hooks(self) -> AgentHooks:
        return AgentHooks(
            on_text=lambda delta: self.events.put((_TEXT, delta)),
            on_status=lambda message: self.events.put((_STATUS, message)),
            on_tool_call=lambda call, risk: self.events.put((_TOOL_CALL, call, risk)),
            on_tool_result=lambda result: self.events.put((_TOOL_RESULT, result)),
            on_screenshot=lambda capture: self.events.put((_SCREENSHOT, capture)),
            confirm=self._confirm_async,
            is_cancelled=self.cancel_event.is_set,
        )

    # --- event pump (main thread) ----------------------------------------
    def _pump(self) -> None:
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                return
            self._render_event(event)

    def _render_event(self, event: tuple[Any, ...]) -> None:
        tag = event[0]
        if tag == _TEXT:
            self.renderer.stream(str(event[1]))
        elif tag == _STATUS:
            self.renderer.status(str(event[1]))
        elif tag == _TOOL_CALL:
            self.renderer.tool_call(event[1], event[2])
        elif tag == _TOOL_RESULT:
            self.renderer.tool_result(event[1])
        elif tag == _SCREENSHOT:
            self.renderer.screenshot(event[1])
        elif tag == _CONFIRM:
            prompt, future = event[1], event[2]
            try:
                approved = self._confirm_sync(str(prompt))
            except BaseException:
                self.cancel_event.set()
                approved = False
            if not future.done():
                future.set_result(approved)

    # --- confirmations ----------------------------------------------------
    async def _confirm_async(self, prompt: str) -> bool:
        if self.cancel_event.is_set():
            return False
        future: concurrent.futures.Future[bool] = concurrent.futures.Future()
        self.events.put((_CONFIRM, prompt, future))
        return await asyncio.wrap_future(future)

    def _confirm_sync(self, prompt: str) -> bool:
        try:
            answer = self._confirmation_session().prompt(f"{prompt} [y/N] ")
        except (KeyboardInterrupt, EOFError):
            return False
        return answer.strip().casefold() in {"y", "yes"}


def run_interactive(runtime: Runtime, renderer: Renderer | None = None) -> None:
    InteractiveShell(runtime, renderer or Renderer()).run()


__all__ = ["InteractiveShell", "run_interactive"]
