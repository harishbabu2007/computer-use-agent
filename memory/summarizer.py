"""Hierarchical session summarisation.

Design goals:
  * never block a task on summarisation (fail-open to deterministic truncation)
  * preserve user instructions, decisions, unfinished work, URLs and paths
  * keep recent turns verbatim (handled by ContextManager, not here)
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from memory.message_store import MessageStore
from memory.models import Message
from memory.session_manager import SessionManager
from memory.tokens import estimate_text_tokens

SummarizeFn = Callable[[str], Awaitable[str]]

log = logging.getLogger("agent.summarizer")

_CHUNK_PROMPT = """Summarise this portion of a computer-use agent conversation.

Keep, verbatim where possible:
- the user's instructions, constraints and preferences
- decisions made and why
- concrete state: URLs, file paths, application names, window titles
- completed steps and their verification evidence
- failures, error messages and what was tried
- unfinished work and the next intended step

Drop: chit-chat, repeated observations, raw UI dumps.

Conversation portion:
{transcript}
"""

_MERGE_PROMPT = """Merge the previous session summary with a new portion summary.

Keep it under 400 words. Preserve open tasks, user constraints, concrete
state (URLs, paths, app names) and decisions. Do not invent facts.

Previous summary:
{previous}

New portion summary:
{chunk}
"""


class Summarizer:
    def __init__(
        self,
        store: MessageStore,
        sessions: SessionManager,
        summarize_fn: SummarizeFn,
        *,
        keep_recent: int = 12,
        min_chunk_messages: int = 8,
        max_chunk_messages: int = 30,
        max_transcript_chars: int = 12_000,
    ) -> None:
        self.store = store
        self.sessions = sessions
        self.summarize_fn = summarize_fn
        self.keep_recent = keep_recent
        self.min_chunk_messages = min_chunk_messages
        self.max_chunk_messages = max_chunk_messages
        self.max_transcript_chars = max_transcript_chars

    async def maybe_summarize(self, session_id: str) -> bool:
        pending = self.store.unsummarized(session_id)
        if len(pending) <= self.keep_recent + self.min_chunk_messages:
            return False

        chunk = pending[: -self.keep_recent][: self.max_chunk_messages]
        if len(chunk) < self.min_chunk_messages:
            return False

        transcript = self._transcript(chunk)
        chunk_summary = await self._safe_call(
            _CHUNK_PROMPT.format(transcript=transcript), fallback=self._fallback(chunk)
        )

        session = self.sessions.get(session_id)
        previous = session.summary
        if previous:
            merged = await self._safe_call(
                _MERGE_PROMPT.format(previous=previous, chunk=chunk_summary),
                fallback=self._concat(previous, chunk_summary),
            )
        else:
            merged = chunk_summary

        self.store.add_summary_record(
            session_id,
            chunk_summary,
            level=1,
            covers_from=chunk[0].message_id,
            covers_to=chunk[-1].message_id,
            token_estimate=estimate_text_tokens(chunk_summary),
        )
        self.sessions.update_summary(session_id, merged)
        self.store.mark_summarized([m.message_id for m in chunk])
        log.info(
            "summarised %d messages for session %s (summary ~%d tokens)",
            len(chunk),
            session_id,
            estimate_text_tokens(merged),
        )
        return True

    # --- internals --------------------------------------------------------
    def _transcript(self, messages: list[Message]) -> str:
        lines: list[str] = []
        used = 0
        for message in messages:
            body = message.content.strip().replace("\n", " ")
            if len(body) > 700:
                body = body[:700] + "…"
            line = f"{message.role}: {body}"
            if used + len(line) > self.max_transcript_chars:
                break
            lines.append(line)
            used += len(line)
        return "\n".join(lines)

    async def _safe_call(self, prompt: str, *, fallback: str) -> str:
        try:
            result = (await self.summarize_fn(prompt)).strip()
        except Exception as exc:
            log.warning("summarisation call failed (%s); using fallback", exc)
            return fallback
        if not result:
            return fallback
        return result[:6_000]

    @staticmethod
    def _fallback(messages: list[Message]) -> str:
        parts: list[str] = []
        for message in messages[:10]:
            body = message.content.strip().replace("\n", " ")
            if len(body) > 180:
                body = body[:180] + "…"
            parts.append(f"- ({message.role}) {body}")
        return "Earlier conversation (auto-truncated):\n" + "\n".join(parts)

    @staticmethod
    def _concat(previous: str, chunk: str) -> str:
        combined = f"{previous.strip()}\n\n{chunk.strip()}".strip()
        return combined[-6_000:]
