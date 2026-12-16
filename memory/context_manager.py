"""Context window budgeting: recent tail + session summary + optional retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field

from config.settings import Settings
from memory.message_store import MessageStore
from memory.models import Message, Session
from memory.session_manager import SessionManager
from memory.tokens import estimate_text_tokens

SUMMARY_RESERVE_RATIO = 0.25
RETRIEVAL_MIN_BUDGET_RATIO = 0.15


@dataclass(slots=True)
class ContextSlice:
    session: Session
    summary: str | None
    recent: list[Message] = field(default_factory=list)
    retrieved: list[Message] = field(default_factory=list)
    omitted_messages: int = 0
    token_estimate: int = 0

    @property
    def message_ids(self) -> list[int]:
        return [m.message_id for m in self.recent] + [m.message_id for m in self.retrieved]


class ContextManager:
    def __init__(
        self,
        sessions: SessionManager,
        messages: MessageStore,
        settings: Settings,
    ) -> None:
        self.sessions = sessions
        self.messages = messages
        self.settings = settings

    def budget_for(self, fixed_tokens: int = 0) -> int:
        return max(2_000, self.settings.context_budget_tokens - max(0, fixed_tokens))

    def needs_summarization(self, session_id: str, fixed_tokens: int = 0) -> bool:
        pending = self.messages.unsummarized(session_id)
        if len(pending) > self.settings.context_keep_recent_messages * 2:
            return True
        pending_tokens = sum(m.token_estimate for m in pending)
        return pending_tokens > int(self.budget_for(fixed_tokens) * 0.75)

    def select(
        self,
        session_id: str,
        *,
        fixed_tokens: int = 0,
        retrieval_query: str | None = None,
        retrieve: bool = True,
    ) -> ContextSlice:
        session = self.sessions.get(session_id)
        budget = self.budget_for(fixed_tokens)

        summary = session.summary
        summary_tokens = estimate_text_tokens(summary) if summary else 0
        summary_reserve = min(summary_tokens, int(budget * SUMMARY_RESERVE_RATIO))
        remaining = max(500, budget - summary_reserve)

        candidates = self.messages.recent(session_id, self.settings.context_keep_recent_messages)
        selected: list[Message] = []
        used = 0
        for message in reversed(candidates):
            cost = message.token_estimate or 1
            if selected and used + cost > remaining:
                break
            selected.append(message)
            used += cost
        selected.reverse()

        retrieved: list[Message] = []
        total = self.messages.count(session_id)
        omitted = max(0, total - len(selected))

        if (
            retrieve
            and retrieval_query
            and omitted > 0
            and remaining - used > int(budget * RETRIEVAL_MIN_BUDGET_RATIO)
        ):
            seen = {m.message_id for m in selected}
            for message in self.messages.search(session_id, retrieval_query, limit=3):
                if message.message_id in seen:
                    continue
                if used + message.token_estimate > remaining:
                    break
                retrieved.append(message)
                used += message.token_estimate

        return ContextSlice(
            session=session,
            summary=summary,
            recent=selected,
            retrieved=retrieved,
            omitted_messages=omitted,
            token_estimate=used + summary_tokens,
        )

    def record_user_message(self, session_id: str, content: str) -> Message:
        return self.messages.add(session_id, "user", content)


__all__ = ["ContextManager", "ContextSlice"]
