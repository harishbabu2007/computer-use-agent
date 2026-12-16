"""Session, message, context and summarisation persistence."""

from __future__ import annotations

import asyncio

import pytest

from memory.context_manager import ContextManager
from memory.session_manager import SessionError, SessionNotFound
from memory.summarizer import Summarizer
from tests.conftest import make_settings


def test_session_create_list_rename_delete(sessions):
    first = sessions.create("First")
    second = sessions.create()
    assert second.title == "New conversation"
    listed = {s.session_id: s for s in sessions.list()}
    assert set(listed) == {first.session_id, second.session_id}

    renamed = sessions.rename(first.session_id, "Renamed")
    assert renamed.title == "Renamed"

    assert sessions.delete(first.session_id) is True
    with pytest.raises(SessionNotFound):
        sessions.get(first.session_id)


def test_active_session_persists_across_manager_instances(db, sessions):
    session = sessions.create("Persisted")
    sessions.set_active(session.session_id)

    from memory.session_manager import SessionManager

    fresh = SessionManager(db)
    assert fresh.get_active().session_id == session.session_id


def test_active_session_recovers_when_deleted(db, sessions):
    session = sessions.create("Doomed")
    sessions.set_active(session.session_id)
    sessions.delete(session.session_id)
    recovered = sessions.get_active()
    assert recovered.session_id != session.session_id


def test_invalid_session_id_rejected(sessions):
    with pytest.raises(SessionError):
        sessions.get("../../etc/passwd")


def test_messages_are_isolated_per_session(store, sessions):
    a = sessions.create("A")
    b = sessions.create("B")
    store.add(a.session_id, "user", "alpha secret about kubernetes")
    store.add(b.session_id, "user", "beta note about gardening")

    assert [m.content for m in store.recent(a.session_id, 10)] == ["alpha secret about kubernetes"]
    assert [m.content for m in store.recent(b.session_id, 10)] == ["beta note about gardening"]
    assert store.search(b.session_id, "kubernetes") == []


def test_message_tokens_and_search(store, sessions):
    session = sessions.create()
    store.add(session.session_id, "user", "Please open Chrome and search for computer use agents")
    store.add(session.session_id, "assistant", "Opened Chrome and searched.")

    hits = store.search(session.session_id, "computer use agents")
    assert hits and "Chrome" in hits[0].content

    stats = sessions.stats(session.session_id)
    assert stats.messages == 2
    assert stats.user_messages == 1
    assert stats.tokens_estimate > 0


def test_tool_execution_dedupe(store, sessions):
    session = sessions.create()
    kwargs = dict(
        session_id=session.session_id,
        task_id="task1",
        tool_call_id="call-1",
        tool_name="desktop_click",
        arguments={"x": 10},
        result={"ok": True},
        status="ok",
    )
    assert store.record_tool_execution(**kwargs) is True
    assert store.record_tool_execution(**kwargs) is False
    assert store.was_tool_executed(session.session_id, "task1", "call-1") is True


def test_clear_messages_keeps_session(sessions, store):
    session = sessions.create("Clear me")
    store.add(session.session_id, "user", "hello")
    assert sessions.clear_messages(session.session_id) == 1
    assert store.count(session.session_id) == 0
    assert sessions.get(session.session_id).summary is None


def test_context_selects_recent_within_budget(tmp_path, sessions, store):
    settings = make_settings(tmp_path, context_budget_tokens=2_000, context_keep_recent_messages=4)
    manager = ContextManager(sessions, store, settings)
    session = sessions.create()
    for i in range(20):
        store.add(session.session_id, "user", f"message {i} " + "x" * 200)

    slice_ = manager.select(session.session_id, fixed_tokens=500)
    assert len(slice_.recent) <= 4
    assert slice_.omitted_messages >= 16
    assert slice_.recent[-1].content.startswith("message 19")


def test_context_includes_summary_and_retrieval(tmp_path, sessions, store):
    settings = make_settings(tmp_path, context_budget_tokens=4_000, context_keep_recent_messages=2)
    manager = ContextManager(sessions, store, settings)
    session = sessions.create()
    store.add(session.session_id, "user", "Remember the API token expires in March")
    for i in range(6):
        store.add(session.session_id, "user", f"filler {i}")
    sessions.update_summary(session.session_id, "User cares about the March API deadline.")

    slice_ = manager.select(session.session_id, retrieval_query="api deadline")
    assert slice_.summary is not None
    assert all(m.content != "Remember the API token expires in March" for m in slice_.recent)


def test_summarizer_fail_open(db, sessions, store):
    async def broken(_: str) -> str:
        raise RuntimeError("provider down")

    summarizer = Summarizer(
        store,
        sessions,
        broken,
        keep_recent=2,
        min_chunk_messages=3,
        max_chunk_messages=10,
    )
    session = sessions.create()
    for i in range(8):
        store.add(session.session_id, "user", f"turn {i} about project alpha")

    changed = asyncio.run(summarizer.maybe_summarize(session.session_id))
    assert changed is True
    updated = sessions.get(session.session_id)
    assert updated.summary and "project alpha" in updated.summary
    assert len(store.unsummarized(session.session_id)) == 2


def test_summarizer_uses_model_output(db, sessions, store):
    async def fake(prompt: str) -> str:
        return "Condensed: user asked to open Chrome."

    summarizer = Summarizer(store, sessions, fake, keep_recent=2, min_chunk_messages=2)
    session = sessions.create()
    for i in range(6):
        store.add(session.session_id, "user", f"turn {i}")

    assert asyncio.run(summarizer.maybe_summarize(session.session_id)) is True
    assert "Condensed" in (sessions.get(session.session_id).summary or "")
    assert len(store.summaries(session.session_id, level=1)) == 1
