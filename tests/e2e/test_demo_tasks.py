"""Opt-in end-to-end demos that drive the real agent loop."""

from __future__ import annotations

import pytest

from agent.hooks import AgentHooks
from cli.runtime import build_runtime
from config.settings import ConfigError, Settings, load_settings

pytestmark = pytest.mark.e2e


def _live_settings() -> Settings:
    try:
        return load_settings()
    except ConfigError as exc:
        pytest.skip(f"e2e demos need a valid .env: {exc}")


async def _auto_confirm(_: str) -> bool:
    return True


async def test_question_only_task_uses_the_real_providers(tmp_path):
    """No desktop or browser tools are touched: router + orchestrator + SQLite."""
    from agent.orchestrator import AgentOrchestrator
    from memory.context_manager import ContextManager
    from memory.database import Database
    from memory.message_store import MessageStore
    from memory.session_manager import SessionManager
    from memory.summarizer import Summarizer
    from models.factory import build_router
    from models.schemas import ModelMessage, ModelRequest, TaskType
    from tools.agent_tools import build_default_registry

    settings = _live_settings()
    settings.db_path = tmp_path / "e2e.db"
    database = Database(settings.db_path)
    database.connect()
    try:
        sessions = SessionManager(database)
        messages = MessageStore(database)
        context = ContextManager(sessions, messages, settings)
        router = build_router(settings)

        async def summarize(prompt: str) -> str:
            response = await router.generate(
                ModelRequest(
                    task_type=TaskType.SUMMARIZATION,
                    messages=[ModelMessage.simple("user", prompt)],
                )
            )
            return response.text

        orchestrator = AgentOrchestrator(
            settings,
            router=router,
            registry=build_default_registry(settings),
            sessions=sessions,
            messages=messages,
            context=context,
            summarizer=Summarizer(messages, sessions, summarize),
            desktop=None,
            browser=None,
            hooks=AgentHooks(confirm=_auto_confirm),
        )
        session = sessions.create("e2e question")
        result = await orchestrator.run(session.session_id, "Reply with exactly: pong")
        assert result.stop_reason == "answer"
        assert result.text
        assert messages.count(session.session_id) == 2
    finally:
        await router.aclose()
        database.close()


async def test_browser_demo_reads_a_real_page():
    """Requires the Playwright Extension (or a CDP endpoint) and real API keys."""
    settings = _live_settings()
    runtime = build_runtime(settings)
    hooks = AgentHooks(confirm=_auto_confirm)
    try:
        result = await runtime.run(
            "Open https://example.com in Chrome and tell me the main heading.", hooks
        )
    finally:
        await runtime.aclose()

    assert result.stop_reason in {"complete", "answer"}
    assert result.error is None
    assert result.actions >= 1
