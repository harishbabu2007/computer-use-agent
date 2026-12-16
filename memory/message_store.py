"""Messages, tool executions, model calls, attachments and full-text search."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from memory.database import Database, from_json, to_json, utcnow_iso
from memory.models import Message, ToolExecutionRecord
from memory.tokens import estimate_parts_tokens

_ROLE_ALLOWED = frozenset({"system", "user", "assistant", "tool"})


class MessageStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    # --- messages ---------------------------------------------------------
    def add(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        parts: dict[str, Any] | None = None,
        task_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        token_estimate: int | None = None,
        is_summarized: bool = False,
    ) -> Message:
        if role not in _ROLE_ALLOWED:
            raise ValueError(f"Unsupported message role: {role}")
        if token_estimate is None:
            token_estimate = estimate_parts_tokens(parts, content)
        now = utcnow_iso()
        with self.db.transaction():
            cursor = self.db.execute(
                "INSERT INTO messages (session_id, task_id, role, content, parts_json, "
                "token_estimate, is_summarized, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    task_id,
                    role,
                    content,
                    to_json(parts) if parts else None,
                    token_estimate,
                    1 if is_summarized else 0,
                    to_json(metadata) if metadata else None,
                    now,
                ),
            )
            message_id = int(cursor.lastrowid or 0)
            self.db.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id)
            )
        return self.get(message_id)

    def get(self, message_id: int) -> Message:
        row = self.db.query_one("SELECT * FROM messages WHERE message_id = ?", (message_id,))
        if row is None:
            raise KeyError(f"Message {message_id} does not exist")
        return Message.from_row(row)

    def recent(self, session_id: str, limit: int) -> list[Message]:
        rows = self.db.query_all(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY message_id DESC LIMIT ?",
            (session_id, limit),
        )
        return [Message.from_row(row) for row in reversed(rows)]

    def all_for_session(self, session_id: str) -> list[Message]:
        rows = self.db.query_all(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY message_id ASC", (session_id,)
        )
        return [Message.from_row(row) for row in rows]

    def unsummarized(self, session_id: str) -> list[Message]:
        rows = self.db.query_all(
            "SELECT * FROM messages WHERE session_id = ? AND is_summarized = 0 "
            "ORDER BY message_id ASC",
            (session_id,),
        )
        return [Message.from_row(row) for row in rows]

    def count(self, session_id: str) -> int:
        return int(
            self.db.scalar("SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)) or 0
        )

    def mark_summarized(self, message_ids: Sequence[int]) -> None:
        if not message_ids:
            return
        placeholders = ",".join("?" for _ in message_ids)
        self.db.execute(
            f"UPDATE messages SET is_summarized = 1 WHERE message_id IN ({placeholders})",
            tuple(message_ids),
        )

    # --- search -----------------------------------------------------------
    def search(self, session_id: str, query: str, limit: int = 3) -> list[Message]:
        terms = [t for t in "".join(c if c.isalnum() else " " for c in query).split() if len(t) > 2]
        if not terms:
            return []
        fts_query = " OR ".join(f'"{term}"' for term in terms[:8])
        try:
            rows = self.db.query_all(
                "SELECT m.* FROM messages_fts f "
                "JOIN messages m ON m.message_id = f.rowid "
                "WHERE f.content MATCH ? AND m.session_id = ? "
                "ORDER BY rank LIMIT ?",
                (fts_query, session_id, limit),
            )
        except Exception:  # malformed query → no retrieval rather than a crash
            return []
        return [Message.from_row(row) for row in rows]

    # --- tool executions --------------------------------------------------
    def record_tool_execution(
        self,
        *,
        session_id: str,
        task_id: str,
        tool_call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        result: dict[str, Any] | None,
        status: str,
        error_kind: str | None = None,
        risk: str | None = None,
        duration_ms: int | None = None,
    ) -> bool:
        """Insert once per (session, task, tool_call_id). Returns False on replay."""
        try:
            self.db.execute(
                "INSERT INTO tool_executions (session_id, task_id, tool_call_id, tool_name, "
                "arguments_json, result_json, status, error_kind, risk, duration_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    task_id,
                    tool_call_id,
                    tool_name,
                    to_json(arguments),
                    to_json(result) if result is not None else None,
                    status,
                    error_kind,
                    risk,
                    duration_ms,
                    utcnow_iso(),
                ),
            )
            return True
        except Exception as exc:
            if "UNIQUE" in str(exc).upper():
                return False
            raise

    def was_tool_executed(self, session_id: str, task_id: str, tool_call_id: str) -> bool:
        return bool(
            self.db.query_one(
                "SELECT 1 FROM tool_executions WHERE session_id = ? AND task_id = ? "
                "AND tool_call_id = ?",
                (session_id, task_id, tool_call_id),
            )
        )

    def recent_tool_executions(self, session_id: str, limit: int = 20) -> list[ToolExecutionRecord]:
        rows = self.db.query_all(
            "SELECT * FROM tool_executions WHERE session_id = ? ORDER BY execution_id DESC LIMIT ?",
            (session_id, limit),
        )
        return [
            ToolExecutionRecord(
                tool_call_id=row["tool_call_id"],
                tool_name=row["tool_name"],
                arguments=from_json(row["arguments_json"], {}) or {},
                result=from_json(row["result_json"], None),
                status=row["status"],
                error_kind=row["error_kind"],
                risk=row["risk"],
                duration_ms=row["duration_ms"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    # --- model calls ------------------------------------------------------
    def record_model_call(
        self,
        *,
        session_id: str | None,
        task_id: str | None,
        task_type: str,
        provider: str,
        model: str | None,
        routed_via: str | None,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: int | None,
        status: str,
        error_kind: str | None = None,
    ) -> None:
        self.db.execute(
            "INSERT INTO model_calls (session_id, task_id, task_type, provider, model, routed_via, "
            "prompt_tokens, completion_tokens, latency_ms, status, error_kind, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                task_id,
                task_type,
                provider,
                model,
                routed_via,
                prompt_tokens,
                completion_tokens,
                latency_ms,
                status,
                error_kind,
                utcnow_iso(),
            ),
        )

    model_call = record_model_call

    # --- sessions summary rows -------------------------------------------
    def add_summary_record(
        self,
        session_id: str,
        content: str,
        *,
        level: int = 1,
        covers_from: int | None = None,
        covers_to: int | None = None,
        token_estimate: int | None = None,
    ) -> int:
        cursor = self.db.execute(
            "INSERT INTO session_summaries (session_id, level, content, covers_from, covers_to, "
            "token_estimate, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (session_id, level, content, covers_from, covers_to, token_estimate, utcnow_iso()),
        )
        return int(cursor.lastrowid or 0)

    def summaries(self, session_id: str, level: int = 1) -> list[str]:
        rows = self.db.query_all(
            "SELECT content FROM session_summaries WHERE session_id = ? AND level = ? "
            "ORDER BY summary_id ASC",
            (session_id, level),
        )
        return [row["content"] for row in rows]

    # --- attachments ------------------------------------------------------
    def add_attachment(
        self,
        session_id: str,
        *,
        kind: str,
        path: Path,
        width: int | None = None,
        height: int | None = None,
        retention_hours: float = 24.0,
    ) -> str:
        data = path.read_bytes()
        attachment_id = hashlib.sha256(data).hexdigest()[:16]
        now = datetime.now(UTC)
        expires = now + timedelta(hours=retention_hours) if retention_hours > 0 else None
        self.db.execute(
            "INSERT OR REPLACE INTO attachments (attachment_id, session_id, kind, path, sha256, "
            "bytes, width, height, created_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                attachment_id,
                session_id,
                kind,
                str(path),
                hashlib.sha256(data).hexdigest(),
                len(data),
                width,
                height,
                now.isoformat(timespec="seconds"),
                expires.isoformat(timespec="seconds") if expires else None,
            ),
        )
        return attachment_id

    def purge_expired_attachments(self) -> int:
        now = utcnow_iso()
        rows = self.db.query_all(
            "SELECT attachment_id, path FROM attachments "
            "WHERE expires_at IS NOT NULL AND expires_at < ?",
            (now,),
        )
        removed = 0
        for row in rows:
            with suppress(OSError):
                Path(row["path"]).unlink(missing_ok=True)
            self.db.execute(
                "DELETE FROM attachments WHERE attachment_id = ?", (row["attachment_id"],)
            )
            removed += 1
        return removed

    def attachment_bytes(self, session_id: str) -> int:
        return int(
            self.db.scalar(
                "SELECT COALESCE(SUM(bytes), 0) FROM attachments WHERE session_id = ?",
                (session_id,),
            )
            or 0
        )

    # --- misc -------------------------------------------------------------
    def task_message_ids(self, session_id: str, task_id: str) -> Iterable[int]:
        rows = self.db.query_all(
            "SELECT message_id FROM messages WHERE session_id = ? AND task_id = ? "
            "ORDER BY message_id ASC",
            (session_id, task_id),
        )
        return [row["message_id"] for row in rows]
