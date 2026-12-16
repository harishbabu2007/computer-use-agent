"""Configuration loading and validation."""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from config.routing import RoutingError, RoutingPolicy, parse_overrides
from config.settings import ConfigError, SafetyMode, load_settings
from tests.conftest import make_settings


def test_settings_accepts_valid_values(tmp_path):
    settings = make_settings(tmp_path)
    assert settings.freellmapi_model == "auto"
    assert settings.gemini_model == "gemini-3.8-flash"
    assert settings.safety_mode is SafetyMode.RISKY_ONLY
    assert settings.db_path == tmp_path / "agent.db"


def test_secrets_are_masked_and_never_in_public_view(tmp_path):
    settings = make_settings(tmp_path)
    assert isinstance(settings.freellmapi_api_key, SecretStr)
    assert "freellmapi-test" not in repr(settings)
    view = str(settings.public_view())
    assert "freellmapi-test" not in view
    assert "AIzaTest" not in view


def test_base_url_is_normalised(tmp_path):
    settings = make_settings(tmp_path, freellmapi_base_url="http://localhost:3001/v1/")
    assert settings.freellmapi_base_url == "http://localhost:3001/v1"


def test_base_url_rejects_non_http(tmp_path):
    with pytest.raises(Exception, match="http"):
        make_settings(tmp_path, freellmapi_base_url="localhost:3001")


def test_blank_optional_paths_become_none(tmp_path):
    settings = make_settings(tmp_path, chrome_executable_path="  ", playwright_extension_token="")
    assert settings.chrome_executable_path is None
    assert settings.extension_token is None


def test_missing_variables_are_listed_together(tmp_path, monkeypatch):
    for key in ("FREELLMAPI_BASE_URL", "FREELLMAPI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    with pytest.raises(ConfigError) as excinfo:
        load_settings(env_file=tmp_path / ".env")
    message = str(excinfo.value)
    assert "FREELLMAPI_BASE_URL" in message
    assert "FREELLMAPI_API_KEY" in message
    assert "GEMINI_API_KEY" in message
    assert "copy .env.example .env" in message.lower()


def test_load_settings_reads_env_file(tmp_path, monkeypatch):
    for key in ("FREELLMAPI_BASE_URL", "FREELLMAPI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "FREELLMAPI_BASE_URL=http://localhost:3001/v1\n"
        "FREELLMAPI_API_KEY=freellmapi-from-file\n"
        "GEMINI_API_KEY=AIzaFromFile\n"
        "LOG_LEVEL=debug\n",
        encoding="utf-8",
    )
    settings = load_settings(env_file=env)
    assert settings.freellmapi_api_key.get_secret_value() == "freellmapi-from-file"
    assert settings.log_level == "DEBUG"


def test_invalid_log_level_is_reported(tmp_path):
    with pytest.raises(Exception, match="LOG_LEVEL"):
        make_settings(tmp_path, log_level="LOUD")


def test_routing_defaults_and_overrides():
    policy = RoutingPolicy()
    assert policy.candidates("vision")[0] == "gemini"
    assert policy.candidates("planning")[0] == "freellmapi"

    overrides = parse_overrides('{"vision": ["freellmapi", "gemini"]}')
    assert RoutingPolicy(overrides).candidates("vision")[0] == "freellmapi"


def test_routing_rejects_bad_overrides():
    with pytest.raises(RoutingError):
        parse_overrides("not json")
    with pytest.raises(RoutingError):
        parse_overrides('{"teleport": ["gemini"]}')
    with pytest.raises(RoutingError):
        parse_overrides('{"chat": ["openai"]}')
