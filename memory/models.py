"""Typed row models for the SQLite store."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any

from memory.database import from_json


@dataclass(slots=True)
class Session:
    session_id: str
    title: str
    status: str
    summary: str | None
    summary_updated_at: str | None
    token_estimate: int
    created_at: str
    updated_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Session:
        return cls(
            session_id=row["session_id"],
            title=row["title"],
            status=row["status"],
            summary=row["summary"],
            summary_updated_at=row["summary_updated_at"],
            token_estimate=row["token_estimate"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


@dataclass(slots=True)
class Message:
    message_id: int
    session_id: str
    role: str
    content: str
    parts: dict[str, Any] = field(default_factory=dict)
    token_estimate: int = 0
    is_summarized: bool = False
    task_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Message:
        return cls(
            message_id=row["message_id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            parts=from_json(row["parts_json"], {}) or {},
            token_estimate=row["token_estimate"],
            is_summarized=bool(row["is_summarized"]),
            task_id=row["task_id"],
            metadata=from_json(row["metadata_json"], {}) or {},
            created_at=row["created_at"],
        )


@dataclass(slots=True)
class ToolExecutionRecord:
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any] | None
    status: str
    error_kind: str | None
    risk: str | None
    duration_ms: int | None
    created_at: str


@dataclass(slots=True)
class SummaryRecord:
    summary_id: int
    session_id: str
    level: int
    content: str
    covers_from: int | None
    covers_to: int | None
    token_estimate: int | None
    created_at: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> SummaryRecord:
        return cls(
            summary_id=row["summary_id"],
            session_id=row["session_id"],
            level=row["level"],
            content=row["content"],
            covers_from=row["covers_from"],
            covers_to=row["covers_to"],
            token_estimate=row["token_estimate"],
            created_at=row["created_at"],
        )


@dataclass(slots=True)
class SessionStats:
    messages: int = 0
    user_messages: int = 0
    assistant_messages: int = 0
    tool_executions: int = 0
    model_calls: int = 0
    tokens_estimate: int = 0
