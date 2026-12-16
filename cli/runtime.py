"""Composition root for the CLI: one place that wires every runtime object."""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from agent.hooks import AgentHooks, TaskResult
from agent.orchestrator import AgentOrchestrator
from config.settings import Settings
from memory.context_manager import ContextManager
from memory.database import Database
from memory.message_store import MessageStore
from memory.models import Session
from memory.session_manager import SessionManager
from memory.summarizer import Summarizer
from models.factory import build_router
from models.router import ModelRouter
from models.schemas import ModelMessage, ModelRequest, TaskType
from tools.agent_tools import build_default_registry
from tools.registry import ToolRegistry

log = logging.getLogger("agent.cli.runtime")

_SUMMARY_SYSTEM = (
    "You compress conversation history for a computer-use agent. Preserve user "
    "instructions, decisions, URLs, paths, application names, evidence and "
    "unfinished work. Never invent facts. Reply with the summary only."
)


@dataclass(slots=True)
class Runtime:
    settings: Settings
    db: Database
    sessions: SessionManager
    messages: MessageStore
    context: ContextManager
    router: ModelRouter
    registry: ToolRegistry
    orchestrator: AgentOrchestrator
    desktop: Any = None
    browser: Any = None

    async def run(
        self,
        text: str,
        hooks: AgentHooks | None = None,
        *,
        session_id: str | None = None,
    ) -> TaskResult:
        target = session_id or self.sessions.get_active().session_id
        if hooks is not None:
            # The orchestrator runs one task at a time by design; swapping hooks
            # here keeps routing, registry and session state shared.
            self.orchestrator.hooks = hooks
        return await self.orchestrator.run(target, text)

    def active_session(self) -> Session:
        return self.sessions.get_active()

    async def aclose(self) -> None:
        for closer in (self.browser, self.desktop, self.router):
            if closer is None:
                continue
            with suppress(Exception):
                await closer.aclose()
        with suppress(Exception):
            self.db.close()


def _build_desktop(settings: Settings) -> Any:
    if sys.platform != "win32":
        return None
    from computer.desktop.controller import DesktopController

    return DesktopController(settings)


def _build_browser(settings: Settings, desktop: Any) -> Any:
    from computer.browser.controller import BrowserController
    from computer.chrome_detect import running_profile_directories

    async def place_windows() -> int:
        """Bring the real Chrome window onto the desktop the user is looking at."""
        mover = getattr(desktop, "bring_windows_to_current_desktop", None)
        if mover is None:
            return 0
        return int(await mover())

    async def prepare_profile(profile: str) -> str:
        """Open this Chrome profile through Windows before Playwright attaches.

        Chrome forwards a second launch to the already-running browser and opens
        a window in the requested profile. Doing that here means the connect tab
        Playwright opens lands on the user's desktop instead of another one.
        """
        already_running = profile in running_profile_directories()
        if not already_running:
            opener = getattr(desktop, "open_application", None)
            if opener is not None:
                await opener(app="chrome", profile=profile)
                # A forwarded launch is executed by the existing Chrome process,
                # whose command line does not change. Poll briefly as a fast path
                # for a cold start, then continue either way.
                for _ in range(8):
                    if profile in running_profile_directories():
                        break
                    await asyncio.sleep(0.25)
        moved = await place_windows()
        if moved:
            log.info("moved %d Chrome window(s) to the active virtual desktop", moved)
        if already_running:
            return f"Chrome profile '{profile}' was already running via Windows"
        return f"opened Chrome profile '{profile}' through Windows"

    async def after_connect(_mode: Any) -> None:
        moved = await place_windows()
        if moved:
            log.info("moved %d Chrome window(s) to the active virtual desktop", moved)

    return BrowserController(
        settings,
        on_connected=after_connect,
        profile_launcher=prepare_profile,
    )


def _build_summarizer(
    settings: Settings,
    messages: MessageStore,
    sessions: SessionManager,
    router: ModelRouter,
) -> Summarizer:
    async def summarize(prompt: str) -> str:
        request = ModelRequest(
            task_type=TaskType.SUMMARIZATION,
            system=_SUMMARY_SYSTEM,
            messages=[ModelMessage.simple("user", prompt)],
            temperature=0.1,
            timeout_s=settings.model_request_timeout_s,
        )
        response = await router.generate(request)
        return response.text.strip()

    return Summarizer(messages, sessions, summarize)


def build_runtime(settings: Settings) -> Runtime:
    """Construct every component without touching Chrome or the desktop."""
    settings.prepare_directories()
    database = Database(settings.db_path)
    database.connect()
    try:
        sessions = SessionManager(database)
        messages = MessageStore(database)
        context = ContextManager(sessions, messages, settings)
        router = build_router(settings)
        summarizer = _build_summarizer(settings, messages, sessions, router)
        registry = build_default_registry(settings)
        desktop = _build_desktop(settings)
        browser = _build_browser(settings, desktop)
        orchestrator = AgentOrchestrator(
            settings,
            router=router,
            registry=registry,
            sessions=sessions,
            messages=messages,
            context=context,
            summarizer=summarizer,
            desktop=desktop,
            browser=browser,
        )
    except Exception:
        database.close()
        raise

    log.debug(
        "runtime ready: %d tools, session %s",
        len(registry),
        sessions.get_active().session_id,
    )
    return Runtime(
        settings=settings,
        db=database,
        sessions=sessions,
        messages=messages,
        context=context,
        router=router,
        registry=registry,
        orchestrator=orchestrator,
        desktop=desktop,
        browser=browser,
    )


__all__ = ["Runtime", "build_runtime"]
