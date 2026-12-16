from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import Settings


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    """Build a fully-populated Settings object without touching the real .env."""
    values: dict[str, object] = {
        "freellmapi_base_url": "http://localhost:3001/v1",
        "freellmapi_api_key": "freellmapi-test-key-000000",
        "gemini_api_key": "AIzaTestKey000000000000000000000000000",
        "db_path": tmp_path / "agent.db",
        "log_dir": tmp_path / "logs",
        "screenshot_retention_hours": 0,
        "freellmapi_first_event_timeout_s": 0.5,
        "chrome_window_timeout_s": 0.5,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture()
def db(settings: Settings):
    from memory.database import Database

    database = Database(settings.db_path)
    database.connect()
    yield database
    database.close()


@pytest.fixture()
def sessions(db):
    from memory.session_manager import SessionManager

    return SessionManager(db)


@pytest.fixture()
def store(db):
    from memory.message_store import MessageStore

    return MessageStore(db)


@pytest.fixture()
def session(sessions):
    return sessions.create("Test session")
