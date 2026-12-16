"""Session lifecycle: create, switch, rename, delete, persist the active session."""

from __future__ import annotations

import re
import secrets
from datetime import datetime, timedelta

from config.defaults import DEFAULT_SESSION_TITLE, MAX_SESSIONS_LISTED
from memory.database import Database, utcnow_iso
from memory.models import Session, SessionStats

ACTIVE_SESSION_KEY = "active_session_id"
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,32}$")


class SessionError(RuntimeError):
    pass


class SessionNotFound(SessionError):
    pass


def validate_session_id(session_id: str) -> str:
    candidate = (session_id or "").strip()
    if not _ID_RE.match(candidate):
        raise SessionError(
            f"Invalid session id '{session_id}'. Use 4-32 characters: letters, digits, '-' or '_'."
        )
    return candidate


class SessionManager:
    def __init__(self, db: Database) -> None:
        self.db = db

    # --- create / read ----------------------------------------------------
    def create(self, title: str | None = None) -> Session:
        title = (title or DEFAULT_SESSION_TITLE).strip() or DEFAULT_SESSION_TITLE
        now = utcnow_iso()
        for _ in range(10):
            session_id = secrets.token_hex(4)
            if not self.db.query_one("SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)):
                self.db.execute(
                    "INSERT INTO sessions (session_id, title, status, created_at, updated_at) "
                    "VALUES (?, ?, 'active', ?, ?)",
                    (session_id, title, now, now),
                )
                return self.get(session_id)
        raise SessionError("Could not allocate a unique session id")

    def get(self, session_id: str) -> Session:
        session_id = validate_session_id(session_id)
        row = self.db.query_one("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
        if row is None:
            raise SessionNotFound(f"Session '{session_id}' does not exist")
        return Session.from_row(row)

    def list(
        self, include_archived: bool = False, limit: int = MAX_SESSIONS_LISTED
    ) -> list[Session]:
        sql = "SELECT * FROM sessions"
        params: list[object] = []
        if not include_archived:
            sql += " WHERE status = 'active'"
        sql += " ORDER BY updated_at DESC, session_id DESC LIMIT ?"
        params.append(limit)
        return [Session.from_row(row) for row in self.db.query_all(sql, params)]

    # --- mutate -----------------------------------------------------------
    def rename(self, session_id: str, title: str) -> Session:
        session_id = validate_session_id(session_id)
        clean = title.strip()
        if not clean:
            raise SessionError("Session title must not be empty")
        if len(clean) > 200:
            clean = clean[:200]
        updated = self.db.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
            (clean, utcnow_iso(), session_id),
        ).rowcount
        if not updated:
            raise SessionNotFound(f"Session '{session_id}' does not exist")
        return self.get(session_id)

    def touch(self, session_id: str) -> None:
        self.db.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (utcnow_iso(), validate_session_id(session_id)),
        )

    def delete(self, session_id: str) -> bool:
        session_id = validate_session_id(session_id)
        with self.db.transaction():
            deleted = self.db.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            ).rowcount
        if deleted and self.db.get_state(ACTIVE_SESSION_KEY) == session_id:
            self.db.set_state(ACTIVE_SESSION_KEY, "")
        return bool(deleted)

    def clear_messages(self, session_id: str) -> int:
        session_id = validate_session_id(session_id)
        with self.db.transaction():
            removed = self.db.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            ).rowcount
            self.db.execute("DELETE FROM session_summaries WHERE session_id = ?", (session_id,))
            self.db.execute(
                "UPDATE sessions SET summary = NULL, summary_updated_at = NULL, "
                "token_estimate = 0, updated_at = ? WHERE session_id = ?",
                (utcnow_iso(), session_id),
            )
        return int(removed or 0)

    def update_summary(self, session_id: str, summary: str) -> None:
        self.db.execute(
            "UPDATE sessions SET summary = ?, summary_updated_at = ? WHERE session_id = ?",
            (summary, utcnow_iso(), validate_session_id(session_id)),
        )

    # --- active session ---------------------------------------------------
    def set_active(self, session_id: str) -> Session:
        session = self.get(session_id)
        self.db.set_state(ACTIVE_SESSION_KEY, session.session_id)
        return session

    def get_active(self) -> Session:
        active_id = self.db.get_state(ACTIVE_SESSION_KEY)
        if active_id:
            try:
                return self.get(active_id)
            except (SessionNotFound, SessionError):
                self.db.set_state(ACTIVE_SESSION_KEY, "")
        existing = self.list(limit=1)
        session = existing[0] if existing else self.create()
        self.db.set_state(ACTIVE_SESSION_KEY, session.session_id)
        return session

    # --- stats ------------------------------------------------------------
    def stats(self, session_id: str) -> SessionStats:
        session_id = validate_session_id(session_id)
        stats = SessionStats()
        row = self.db.query_one(
            "SELECT COUNT(*) AS total, "
            "SUM(CASE WHEN role='user' THEN 1 ELSE 0 END) AS users, "
            "SUM(CASE WHEN role='assistant' THEN 1 ELSE 0 END) AS assistants, "
            "COALESCE(SUM(token_estimate), 0) AS tokens "
            "FROM messages WHERE session_id = ?",
            (session_id,),
        )
        if row:
            stats.messages = int(row["total"] or 0)
            stats.user_messages = int(row["users"] or 0)
            stats.assistant_messages = int(row["assistants"] or 0)
            stats.tokens_estimate = int(row["tokens"] or 0)
        stats.tool_executions = int(
            self.db.scalar(
                "SELECT COUNT(*) FROM tool_executions WHERE session_id = ?", (session_id,)
            )
            or 0
        )
        stats.model_calls = int(
            self.db.scalar("SELECT COUNT(*) FROM model_calls WHERE session_id = ?", (session_id,))
            or 0
        )
        return stats

    # --- helpers ----------------------------------------------------------
    @staticmethod
    def relative_age(timestamp: str) -> str:
        try:
            moment = datetime.fromisoformat(timestamp)
        except ValueError:
            return timestamp
        delta = datetime.now(moment.tzinfo) - moment
        if delta < timedelta(minutes=1):
            return "just now"
        if delta < timedelta(hours=1):
            return f"{int(delta.total_seconds() // 60)}m ago"
        if delta < timedelta(days=1):
            return f"{int(delta.total_seconds() // 3600)}h ago"
        return f"{delta.days}d ago"
