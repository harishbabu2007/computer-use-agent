"""Logging: Rich console output + rotating JSONL file, both redacted."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from rich.logging import RichHandler

from config.settings import Settings
from logsetup.redaction import RedactionFilter, redact

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    """One JSON object per line, suitable for post-mortem analysis."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key in ("session_id", "task_id", "tool", "provider", "duration_ms", "status"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(settings: Settings, *, console: bool = True) -> logging.Logger:
    """Configure root logging exactly once. Safe to call repeatedly in tests."""
    global _CONFIGURED
    root = logging.getLogger()
    if _CONFIGURED:
        return logging.getLogger("agent")

    root.setLevel(logging.DEBUG)
    redaction = RedactionFilter(settings.secret_values())

    if console:
        rich_handler = RichHandler(
            level=getattr(logging, settings.log_level),
            show_path=False,
            show_time=True,
            rich_tracebacks=True,
            markup=False,
        )
        rich_handler.addFilter(redaction)
        root.addHandler(rich_handler)

    settings.log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        settings.log_dir / "agent.jsonl",
        maxBytes=8 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JsonFormatter())
    file_handler.addFilter(redaction)
    root.addHandler(file_handler)

    # Third-party noise: keep warnings, drop request chatter and headers.
    for noisy in ("httpx", "httpcore", "openai", "openai._base_client", "urllib3", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("google_genai").setLevel(logging.WARNING)

    _CONFIGURED = True
    logging.getLogger("agent").debug("logging initialised (level=%s)", settings.log_level)
    return logging.getLogger("agent")


def reset_logging_for_tests() -> None:
    """Remove handlers so tests can re-initialise with different settings."""
    global _CONFIGURED
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    _CONFIGURED = False


__all__ = ["JsonFormatter", "Path", "redact", "reset_logging_for_tests", "setup_logging"]
