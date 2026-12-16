"""Opt-in integration tests for both configured model providers.

Run with: ``uv run pytest -m integration``. Requires a valid ``.env`` and spends
a small amount of quota.
"""

from __future__ import annotations

import pytest

from config.settings import ConfigError, Settings, load_settings
from models.factory import build_providers
from models.schemas import ModelMessage, ModelRequest, TaskType

pytestmark = pytest.mark.integration


def _live_settings() -> Settings:
    try:
        return load_settings()
    except ConfigError as exc:
        pytest.skip(f"live provider tests need a valid .env: {exc}")


async def test_each_provider_answers_a_tiny_prompt():
    settings = _live_settings()
    providers = build_providers(settings)
    request = ModelRequest(
        task_type=TaskType.CHAT,
        messages=[ModelMessage.simple("user", "Reply with the single word: pong")],
        temperature=0.0,
        timeout_s=45.0,
    )
    try:
        for name, provider in providers.items():
            response = await provider.generate(request)
            assert response.text.strip(), f"{name} returned an empty answer"
            assert response.provider == name
    finally:
        for provider in providers.values():
            await provider.aclose()
