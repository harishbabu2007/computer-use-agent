"""Declarative, override-friendly task -> provider routing policy.

Keys are plain strings (not the TaskType enum) so that config never imports the
model layer. The router is the only consumer.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping

PROVIDER_FREELLMAPI = "freellmapi"
PROVIDER_GEMINI = "gemini"
KNOWN_PROVIDERS = frozenset({PROVIDER_FREELLMAPI, PROVIDER_GEMINI})

# Ordered preferences per task type. The router walks the list and skips
# providers that lack a required capability or are currently cooling down.
ROUTING_TABLE: Mapping[str, tuple[str, ...]] = {
    "chat": (PROVIDER_FREELLMAPI, PROVIDER_GEMINI),
    "planning": (PROVIDER_FREELLMAPI, PROVIDER_GEMINI),
    "action_selection": (PROVIDER_FREELLMAPI, PROVIDER_GEMINI),
    "ui_reasoning": (PROVIDER_FREELLMAPI, PROVIDER_GEMINI),
    "vision": (PROVIDER_GEMINI, PROVIDER_FREELLMAPI),
    "recovery": (PROVIDER_FREELLMAPI, PROVIDER_GEMINI),
    "verification": (PROVIDER_FREELLMAPI, PROVIDER_GEMINI),
    "summarization": (PROVIDER_FREELLMAPI,),
}

# Task types that always need image input when the request carries images.
VISION_FIRST_TASKS = frozenset({"vision"})


class RoutingError(ValueError):
    """Raised for an invalid ROUTING_POLICY override."""


def parse_overrides(raw: str | None) -> dict[str, tuple[str, ...]]:
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RoutingError(f"ROUTING_POLICY is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise RoutingError("ROUTING_POLICY must be a JSON object of task -> [providers]")
    overrides: dict[str, tuple[str, ...]] = {}
    for task, providers in payload.items():
        key = str(task).strip().lower()
        if key not in ROUTING_TABLE:
            raise RoutingError(
                f"ROUTING_POLICY has unknown task type '{task}'. "
                f"Known types: {', '.join(sorted(ROUTING_TABLE))}"
            )
        if not isinstance(providers, Iterable) or isinstance(providers, str):
            raise RoutingError(f"ROUTING_POLICY['{task}'] must be a list of providers")
        names = tuple(str(p).strip().lower() for p in providers)
        unknown = [n for n in names if n not in KNOWN_PROVIDERS]
        if unknown:
            raise RoutingError(
                f"ROUTING_POLICY['{task}'] names unknown providers: {unknown}. "
                f"Known: {sorted(KNOWN_PROVIDERS)}"
            )
        if not names:
            raise RoutingError(f"ROUTING_POLICY['{task}'] must not be empty")
        overrides[key] = names
    return overrides


class RoutingPolicy:
    """Effective routing table: defaults merged with validated overrides."""

    def __init__(self, overrides: Mapping[str, tuple[str, ...]] | None = None) -> None:
        merged = dict(ROUTING_TABLE)
        if overrides:
            merged.update(overrides)
        self._table = merged

    @classmethod
    def from_raw(cls, raw: str | None) -> RoutingPolicy:
        return cls(parse_overrides(raw))

    def candidates(self, task_type: str) -> tuple[str, ...]:
        return self._table.get(task_type, (PROVIDER_FREELLMAPI, PROVIDER_GEMINI))

    def requires_vision(self, task_type: str) -> bool:
        return task_type in VISION_FIRST_TASKS

    def as_dict(self) -> dict[str, list[str]]:
        return {task: list(providers) for task, providers in sorted(self._table.items())}
