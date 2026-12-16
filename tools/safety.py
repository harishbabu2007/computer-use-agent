"""Risk gating and interactive confirmation prompts.

Policy:
  * SAFE tools always run (screenshots, reading windows, scrolling).
  * In ``risky_only`` (default), CAUTION tools (clicks, typing, dragging) and
    DESTRUCTIVE tools (closing a window, discarding unsaved work) need
    confirmation.
  * In ``destructive_only``, CAUTION tools run automatically and only
    DESTRUCTIVE tools need confirmation.
  * In ``always`` every tool needs confirmation; in ``never`` risky tools are
    refused because there is no confirmation channel.
  * DRY_RUN=true blocks every non-read action regardless of mode.
  * With no interactive confirmation channel, gated actions are denied rather
    than executed silently.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from config.settings import SafetyMode
from logsetup.redaction import redact
from tools.schemas import ConfirmationFn, RiskLevel

log = logging.getLogger("agent.safety")

_SECRET_ARG_KEYS = frozenset(
    {"password", "passwd", "secret", "token", "api_key", "apikey", "otp", "pin", "cookie"}
)


@dataclass(slots=True)
class SafetyDecision:
    allowed: bool
    reason: str = ""

    @property
    def denied(self) -> bool:
        return not self.allowed


def summarize_arguments(arguments: dict[str, Any], max_chars: int = 240) -> str:
    """One-line, redacted preview of tool arguments for confirmation prompts."""
    safe: dict[str, Any] = {}
    for key, value in arguments.items():
        if key.lower() in _SECRET_ARG_KEYS:
            safe[key] = "***"
        else:
            safe[key] = value
    try:
        text = json.dumps(safe, ensure_ascii=False, default=str)
    except TypeError:
        text = str(safe)
    text = redact(text)
    if len(text) > max_chars:
        text = text[: max_chars - 1] + "…"
    return text


class SafetyGate:
    def __init__(
        self,
        mode: SafetyMode,
        *,
        dry_run: bool = False,
        confirm: ConfirmationFn | None = None,
    ) -> None:
        self.mode = mode
        self.dry_run = dry_run
        self.confirm = confirm

    def prompt_for(
        self,
        *,
        tool_name: str,
        risk: RiskLevel,
        description: str,
        arguments: dict[str, Any],
    ) -> str:
        label = {
            RiskLevel.CAUTION: "reversible but real action",
            RiskLevel.DESTRUCTIVE: "destructive / hard to undo",
        }.get(risk, "action")
        return (
            f"Allow {tool_name} ({risk.value} — {label})?\n"
            f"  {description}\n"
            f"  arguments: {summarize_arguments(arguments)}"
        )

    async def check(
        self,
        *,
        tool_name: str,
        risk: RiskLevel,
        description: str,
        arguments: dict[str, Any],
    ) -> SafetyDecision:
        if risk is RiskLevel.SAFE and self.mode is not SafetyMode.ALWAYS:
            return SafetyDecision(True)

        if self.dry_run:
            return SafetyDecision(
                False,
                f"DRY_RUN is enabled: '{tool_name}' ({risk.value}) was not executed. "
                "Disable DRY_RUN in .env to allow real actions.",
            )

        if self.mode is SafetyMode.DESTRUCTIVE_ONLY and risk is RiskLevel.CAUTION:
            return SafetyDecision(True)

        if self.mode is SafetyMode.NEVER:
            return SafetyDecision(
                False,
                f"SAFETY_MODE=never blocks '{tool_name}' ({risk.value}); "
                "risky actions are only allowed when confirmations are enabled.",
            )

        if self.confirm is None:
            return SafetyDecision(
                False,
                f"'{tool_name}' ({risk.value}) needs confirmation, but no interactive "
                "confirmation channel is available.",
            )

        prompt = self.prompt_for(
            tool_name=tool_name, risk=risk, description=description, arguments=arguments
        )
        log.debug("requesting confirmation for %s", tool_name)
        try:
            approved = await self.confirm(prompt)
        except Exception as exc:
            log.warning("confirmation prompt failed (%s); denying %s", exc, tool_name)
            return SafetyDecision(False, f"confirmation failed: {exc}")
        if not approved:
            return SafetyDecision(False, f"user declined '{tool_name}'")
        return SafetyDecision(True)


__all__ = ["SafetyDecision", "SafetyGate", "summarize_arguments"]
