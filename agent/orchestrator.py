"""The agent loop: observe, ask the model, execute tools, verify, repeat.

Only this module coordinates model calls, tools and budget accounting. It never
imports a provider SDK or a Windows/Playwright type; it talks to the router,
registry and backend protocols.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from agent.hooks import AgentHooks, TaskResult
from agent.prompts import build_session_context, build_system_prompt
from computer.types import ScreenCapture
from config.defaults import (
    DEFAULT_SESSION_TITLE,
    TOKENS_PER_IMAGE,
    TOKENS_PER_MESSAGE_OVERHEAD,
)
from config.settings import Settings
from memory.context_manager import ContextManager
from memory.message_store import MessageStore
from memory.session_manager import SessionManager
from memory.summarizer import Summarizer
from memory.tokens import estimate_text_tokens
from models.router import AllProvidersFailed, ModelRouter
from models.schemas import (
    ImagePart,
    ModelMessage,
    ModelRequest,
    ProviderErrorInfo,
    TaskType,
    TextPart,
    ToolCall,
    ToolResultMessage,
)
from perception.observer import Observer, screenshot_hint
from tools.registry import ToolRegistry
from tools.schemas import (
    RiskLevel,
    ToolContext,
    ToolErrorInfo,
    ToolErrorKind,
    ToolResult,
)

log = logging.getLogger("agent.orchestrator")

_WEB_TASK_RE = re.compile(
    r"\b(chrome|browser|web|website|webpage|page|tab|url|http|https|link|online|"
    r"google|search|gmail|youtube|facebook|twitter|instagram|linkedin|amazon|"
    r"netflix|reddit|wikipedia|github|portal|site)\b",
    re.IGNORECASE,
)
_TOOL_OBSERVATION_CHARS = 8_000
_MAX_WORKING_RATIO = 0.5


def _error_text(error: ProviderErrorInfo | None) -> str:
    if error is None:
        return "unknown model error"
    return f"{error.kind}: {error.message}"[:500]


class AgentOrchestrator:
    """Runs one user task end-to-end against the configured backends."""

    def __init__(
        self,
        settings: Settings,
        *,
        router: ModelRouter,
        registry: ToolRegistry,
        sessions: SessionManager,
        messages: MessageStore,
        context: ContextManager,
        summarizer: Summarizer | None = None,
        desktop: Any = None,
        browser: Any = None,
        observer: Observer | None = None,
        hooks: AgentHooks | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.router = router
        self.registry = registry
        self.sessions = sessions
        self.messages = messages
        self.context = context
        self.summarizer = summarizer
        self.desktop = desktop
        self.browser = browser
        self.observer = observer or Observer(settings, desktop=desktop, browser=browser)
        self.hooks = hooks or AgentHooks()
        self._clock = clock
        self._wire_model_recording()

    # --- public -----------------------------------------------------------
    async def run(
        self,
        session_id: str,
        user_input: str,
        *,
        task_id: str | None = None,
    ) -> TaskResult:
        task = user_input.strip()
        if not task:
            raise ValueError("user input must not be empty")
        task_id = task_id or uuid.uuid4().hex[:12]
        self._record_user(session_id, task)
        await self._maybe_summarize(session_id)

        started = self._clock()
        deadline = started + self.settings.agent_max_task_seconds
        working: list[ModelMessage] = []
        result = TaskResult(task_id=task_id)
        last_text = ""
        iterations = 0
        actions = 0
        recovery = 0

        initial = await self._initial_message(task)
        if initial is not None:
            working.append(initial)
            self.hooks.status("Initial state captured")

        while True:
            stop = self._stopped(deadline, iterations, actions)
            if stop is not None:
                result.stop_reason = stop
                result.summary = self._stop_summary(stop)
                break

            iterations += 1
            self._trim_working(working, self._working_budget())
            messages, system = self._compose(session_id, task, working, first=iterations == 1)
            request = ModelRequest(
                task_type=TaskType.VISION
                if self._has_images(messages)
                else TaskType.ACTION_SELECTION,
                system=system,
                messages=messages,
                tools=self.registry.schemas(),
                temperature=self.settings.model_temperature,
                timeout_s=self.settings.model_request_timeout_s,
            )

            self.hooks.status(f"Thinking (turn {iterations})")
            text, calls, error, cancelled = await self._stream(request, session_id, task_id)
            if cancelled:
                result.stop_reason = "cancelled"
                result.summary = "Cancelled by the user."
                break

            if error is not None:
                message = _error_text(error)
                if text.strip():
                    # Do not re-run the turn: the user already saw partial text.
                    result.error = message
                    result.stop_reason = "error"
                    result.summary = f"Model stream failed after partial output: {message}"
                    break
                recovery += 1
                if recovery > self.settings.agent_max_recovery_attempts:
                    result.error = message
                    result.stop_reason = "error"
                    result.summary = f"Model calls kept failing: {message}"
                    break
                self.hooks.status(
                    f"Model error ({message[:100]}); retrying "
                    f"{recovery}/{self.settings.agent_max_recovery_attempts}"
                )
                working.append(
                    ModelMessage.simple(
                        "user",
                        f"[system note] The previous model call failed: {message}. "
                        "Take a different approach and do not repeat the failed call.",
                    )
                )
                await self._sleep(min(2.0 ** (recovery - 1), 8.0), deadline)
                continue

            text = text.strip()
            if not calls:
                if text:
                    last_text = text
                    result.stop_reason = "answer"
                    result.summary = text[:600]
                    result.success = True
                    break
                recovery += 1
                if recovery > self.settings.agent_max_recovery_attempts:
                    result.stop_reason = "error"
                    result.error = "the model returned neither text nor tool calls"
                    result.summary = "The model repeatedly returned an empty response."
                    break
                working.append(
                    ModelMessage.simple(
                        "user",
                        "[system note] Return a final answer or call a tool; "
                        "the previous response was empty.",
                    )
                )
                await self._sleep(1.0, deadline)
                continue

            recovery = 0
            working.append(
                ModelMessage(
                    role="assistant",
                    parts=[TextPart(text=text)] if text else [],
                    tool_calls=calls,
                )
            )

            accepted = calls[: self.settings.agent_max_batch_actions]
            rejected = calls[self.settings.agent_max_batch_actions :]
            pending: list[tuple[str, ScreenCapture]] = []
            terminal: ToolResult | None = None

            for call in accepted:
                stop = self._stopped(deadline, iterations, actions)
                if stop is not None:
                    result.stop_reason = stop
                    result.summary = self._stop_summary(stop)
                    break
                outcome = await self._execute(call, session_id, task_id, pending)
                actions += 1
                working.append(self._tool_message(call, outcome))
                if outcome.terminal:
                    terminal = outcome
                    break

            for call in rejected:
                outcome = ToolResult(
                    tool=call.name,
                    tool_call_id=call.id,
                    ok=False,
                    error=ToolErrorInfo(
                        kind=ToolErrorKind.DENIED,
                        message=(
                            f"batch limit is {self.settings.agent_max_batch_actions} "
                            "tool calls per turn; this call was not executed"
                        ),
                    ),
                )
                self.hooks.tool_result(outcome)
                working.append(self._tool_message(call, outcome))

            if terminal is not None:
                data = terminal.data
                last_text = text or str(data.get("summary", ""))
                result.success = bool(data.get("success", True))
                result.summary = str(data.get("summary", ""))[:1000]
                result.stop_reason = "complete"
                break

            if result.stop_reason in {"timeout", "cancelled", "max_actions"}:
                break

            capture = await self._capture_after(
                [call.name for call in accepted],
                pending,
            )
            if capture is not None:
                working.append(self._capture_message(capture, accepted[-1].name))

        result.iterations = iterations
        result.actions = actions
        result.text = last_text
        if not result.summary:
            result.summary = self._stop_summary(result.stop_reason)
        await self._persist_assistant(session_id, task_id, result)
        self.hooks.status(
            f"Finished ({result.stop_reason}) in {iterations} turn(s), {actions} action(s)"
        )
        return result

    # --- model calls ------------------------------------------------------
    async def _stream(
        self,
        request: ModelRequest,
        session_id: str,
        task_id: str,
    ) -> tuple[str, list[ToolCall], ProviderErrorInfo | None, bool]:
        text: list[str] = []
        calls: list[ToolCall] = []
        error: ProviderErrorInfo | None = None
        cancelled = False
        stream = self.router.stream(request, session_id=session_id, task_id=task_id)
        try:
            async for event in stream:
                if self.hooks.cancelled():
                    cancelled = True
                    break
                if event.type == "text" and event.text:
                    text.append(event.text)
                    self.hooks.text(event.text)
                elif event.type == "tool_call":
                    calls.extend(event.tool_calls)
                elif event.type == "error":
                    error = event.error
                    break
        except AllProvidersFailed as exc:
            error = exc.error_info
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    log.debug("closing model stream failed", exc_info=True)
        return "".join(text), calls, error, cancelled

    # --- tools ------------------------------------------------------------
    async def _execute(
        self,
        call: ToolCall,
        session_id: str,
        task_id: str,
        pending: list[tuple[str, ScreenCapture]],
    ) -> ToolResult:
        risk = self.registry.risk_of(call.name)
        self.hooks.tool_call(call, risk)

        def _collect(capture: ScreenCapture) -> None:
            pending.append((call.name, capture))
            if self.hooks.on_screenshot is not None:
                try:
                    self.hooks.on_screenshot(capture)
                except Exception:
                    log.debug("screenshot hook failed", exc_info=True)

        ctx = ToolContext(
            session_id=session_id,
            task_id=task_id,
            settings=self.settings,
            desktop=self.desktop,
            browser=self.browser,
            recorder=self.messages,
            confirm=self.hooks.confirm,
            is_cancelled=self.hooks.is_cancelled,
            on_screenshot=_collect,
        )
        return await self.registry.execute(
            tool_call_id=call.id,
            name=call.name,
            arguments=call.arguments,
            ctx=ctx,
        )

    @staticmethod
    def _tool_message(call: ToolCall, outcome: ToolResult) -> ModelMessage:
        return ModelMessage(
            role="tool",
            tool_result=ToolResultMessage(
                tool_call_id=call.id or outcome.tool_call_id,
                name=call.name,
                content=outcome.observation(max_chars=_TOOL_OBSERVATION_CHARS),
                is_error=not outcome.ok,
            ),
        )

    async def _capture_after(
        self,
        tool_names: list[str],
        pending: list[tuple[str, ScreenCapture]],
    ) -> ScreenCapture | None:
        policy = self.observer.policy
        if pending:
            _, capture = pending[-1]
            return capture if policy.attach_explicit() else None
        if not policy.auto_capture or not tool_names:
            return None
        if not any(self.registry.risk_of(name) is not RiskLevel.SAFE for name in tool_names):
            return None
        try:
            if any(name.startswith("browser") for name in tool_names):
                return await self.browser.screenshot() if self.browser else None
            return await self.desktop.capture_screen() if self.desktop else None
        except Exception as exc:
            log.debug("post-action screenshot failed: %s", exc)
            return None

    @staticmethod
    def _capture_message(capture: ScreenCapture, source_tool: str) -> ModelMessage:
        parts: list[TextPart | ImagePart] = [
            TextPart(text=f"Screenshot after {source_tool}.\n{screenshot_hint(capture)}")
        ]
        if capture.base64_jpeg:
            with contextlib.suppress(ValueError, TypeError):
                parts.append(
                    ImagePart(
                        data=base64.b64decode(capture.base64_jpeg),
                        mime_type="image/jpeg",
                        detail="low",
                        ref=str(capture.path) if capture.path else None,
                    )
                )
        return ModelMessage(role="user", parts=parts)

    # --- context ----------------------------------------------------------
    def _compose(
        self,
        session_id: str,
        task: str,
        working: list[ModelMessage],
        *,
        first: bool,
    ) -> tuple[list[ModelMessage], str]:
        fixed = self._estimate_messages(working)
        selected = self.context.select(
            session_id,
            fixed_tokens=fixed,
            retrieval_query=task if first else None,
            retrieve=first,
        )
        # The current task is persisted as the newest user message. Keep earlier
        # turns out of the live message stream: replayed as raw user/assistant
        # messages they can hijack a new task (for example finishing an old
        # cancelled Classroom request when the user now asks for YouTube).
        earlier: list[Any] = list(selected.recent) + list(selected.retrieved)
        current_ids: set[int] = set()
        for message in reversed(earlier):
            if message.role == "user" and message.content.strip() == task.strip():
                current_ids.add(message.message_id)
                break
        seen_ids = set(current_ids)
        transcript_lines: list[str] = []
        for message in sorted(earlier, key=lambda item: item.message_id):
            if message.message_id in seen_ids:
                continue
            seen_ids.add(message.message_id)
            if message.role not in {"user", "assistant"} or not message.content.strip():
                continue
            label = "User" if message.role == "user" else "Assistant"
            content = message.content.strip()
            if len(content) > 2_000:
                content = content[:1_999] + "…"
            transcript_lines.append(f"{label}: {content}")
        messages: list[ModelMessage] = [ModelMessage.simple("user", task), *working]
        system = build_system_prompt(self.settings) + build_session_context(
            selected.summary,
            "\n".join(transcript_lines),
        )
        return messages, system

    def _working_budget(self) -> int:
        return max(1_500, int(self.settings.context_budget_tokens * _MAX_WORKING_RATIO))

    def _trim_working(self, working: list[ModelMessage], budget: int) -> None:
        omitted = 0
        for _ in range(100):
            if self._estimate_messages(working) <= budget:
                break
            index = next(
                (
                    position
                    for position, message in enumerate(working)
                    if message.role == "assistant" and message.tool_calls
                ),
                None,
            )
            if index is not None:
                del working[index]
                while index < len(working) and working[index].role == "tool":
                    del working[index]
                omitted += 1
                continue
            if len(working) <= 2:
                break
            working.pop(0)
            omitted += 1
        if omitted:
            note = (
                f"[{omitted} earlier step(s) were omitted from context to stay within "
                "budget. Rely on the session summary and re-observe if unsure.]"
            )
            if not any("earlier step(s) were omitted" in message.text for message in working):
                working.insert(0, ModelMessage.simple("user", note))

    @staticmethod
    def _estimate_messages(messages: list[ModelMessage]) -> int:
        total = 0
        for message in messages:
            total += estimate_text_tokens(message.text) + TOKENS_PER_MESSAGE_OVERHEAD
            total += TOKENS_PER_IMAGE * len(message.images)
            if message.tool_calls:
                payload = json.dumps(
                    [
                        {"name": call.name, "arguments": call.arguments}
                        for call in message.tool_calls
                    ],
                    default=str,
                )
                total += estimate_text_tokens(payload)
        return total

    @staticmethod
    def _has_images(messages: list[ModelMessage]) -> bool:
        return any(message.images for message in messages)

    # --- initial observation ---------------------------------------------
    def _browser_initial(self) -> ModelMessage | None:
        """Start with profile setup instead of silently connecting a profile."""
        browser = self.observer.browser
        if browser is not None and not bool(getattr(browser, "ready", True)):
            return ModelMessage.simple("user", self.observer.browser_setup())
        return None

    async def _initial_message(self, task: str) -> ModelMessage | None:
        wants_browser = bool(_WEB_TASK_RE.search(task))
        browser = self.observer.browser if wants_browser else None
        try:
            if browser is not None:
                setup = self._browser_initial()
                if setup is not None:
                    return setup
                return (await self.observer.observe_browser()).to_message()
            if self.observer.desktop is not None:
                return (await self.observer.observe_desktop()).to_message()
            if self.observer.browser is not None:
                setup = self._browser_initial()
                if setup is not None:
                    return setup
                return (await self.observer.observe_browser()).to_message()
        except Exception as exc:
            log.warning("initial observation failed: %s", exc)
            return ModelMessage.simple(
                "user",
                f"Initial observation was unavailable: {exc}. "
                "Use the tools to inspect the state before acting.",
            )
        return None

    # --- bookkeeping ------------------------------------------------------
    def _record_user(self, session_id: str, task: str) -> None:
        session = self.sessions.get(session_id)
        if session.title == DEFAULT_SESSION_TITLE and self.messages.count(session_id) == 0:
            title = task.splitlines()[0].strip()[:60] or DEFAULT_SESSION_TITLE
            try:
                self.sessions.rename(session_id, title)
            except Exception:
                log.debug("could not auto-title session", exc_info=True)
        self.messages.add(session_id, "user", task)

    async def _maybe_summarize(self, session_id: str) -> None:
        if self.summarizer is None:
            return
        try:
            if not self.context.needs_summarization(session_id):
                return
            await self.summarizer.maybe_summarize(session_id)
            self.hooks.status("Earlier conversation summarised")
        except Exception:
            log.warning("summarisation failed; continuing with recent context", exc_info=True)

    async def _persist_assistant(self, session_id: str, task_id: str, result: TaskResult) -> None:
        content = (result.text or result.summary).strip()
        if not content:
            return
        try:
            self.messages.add(
                session_id,
                "assistant",
                content[:12_000],
                task_id=task_id,
                metadata={
                    "stop_reason": result.stop_reason,
                    "success": result.success,
                    "actions": result.actions,
                    "iterations": result.iterations,
                },
            )
        except Exception:
            log.exception("could not persist the assistant message")

    def _wire_model_recording(self) -> None:
        setter = getattr(self.router, "set_recorder", None)
        if not callable(setter):
            return
        setter(lambda record: self.messages.record_model_call(**record.model_dump()))

    def _stopped(self, deadline: float, iterations: int, actions: int) -> str | None:
        if self.hooks.cancelled():
            return "cancelled"
        if self._clock() >= deadline:
            return "timeout"
        if actions >= self.settings.agent_max_actions:
            return "max_actions"
        if iterations >= self.settings.agent_max_iterations:
            return "max_iterations"
        return None

    def _stop_summary(self, reason: str) -> str:
        if reason == "max_iterations":
            return (
                f"Stopped after {self.settings.agent_max_iterations} model turns "
                "without task_complete."
            )
        if reason == "max_actions":
            return f"Stopped after {self.settings.agent_max_actions} actions without task_complete."
        if reason == "timeout":
            return (
                "Stopped after the "
                f"{self.settings.agent_max_task_seconds / 60:.0f}-minute task budget."
            )
        if reason == "cancelled":
            return "Cancelled by the user."
        if reason == "complete":
            return ""
        return ""

    async def _sleep(self, seconds: float, deadline: float) -> None:
        end = min(self._clock() + max(0.0, seconds), deadline)
        while self._clock() < end:
            if self.hooks.cancelled():
                return
            await asyncio.sleep(min(0.2, max(0.0, end - self._clock())))


__all__ = ["AgentOrchestrator"]
