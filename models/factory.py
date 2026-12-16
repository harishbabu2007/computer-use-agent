"""Provider construction — the only place that knows which SDKs exist."""

from __future__ import annotations

from config.settings import Settings
from models.base import BaseModelProvider
from models.freellmapi import FreeLLMAPIProvider
from models.gemini import GeminiProvider
from models.router import CallRecorder, ModelRouter


def build_providers(settings: Settings) -> dict[str, BaseModelProvider]:
    """Instantiate both configured providers. Missing keys fail at Settings load."""
    return {
        "freellmapi": FreeLLMAPIProvider(settings),
        "gemini": GeminiProvider(settings),
    }


def build_router(
    settings: Settings,
    *,
    recorder: CallRecorder | None = None,
    providers: dict[str, BaseModelProvider] | None = None,
) -> ModelRouter:
    return ModelRouter(
        providers if providers is not None else build_providers(settings),
        settings=settings,
        recorder=recorder,
    )


__all__ = ["CallRecorder", "build_providers", "build_router"]
