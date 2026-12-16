"""Keyboard input: ASCII typing, Unicode-safe clipboard paste, key chords."""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Any

import pyperclip

from computer.types import ActionOutcome, BackendError, BackendErrorKind

log = logging.getLogger("agent.desktop.keyboard")

_KEY_ALIASES = {
    "control": "ctrl",
    "cmd": "win",
    "command": "win",
    "super": "win",
    "option": "alt",
    "return": "enter",
    "escape": "esc",
    "del": "delete",
    "ins": "insert",
    "page_down": "pagedown",
    "page_up": "pageup",
    "windows": "win",
}


@lru_cache(maxsize=1)
def _gui() -> Any:
    import pyautogui

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.03
    return pyautogui


def _normalise(keys: list[str]) -> list[str]:
    cleaned: list[str] = []
    for key in keys:
        value = key.strip().lower()
        if not value:
            continue
        cleaned.append(_KEY_ALIASES.get(value, value))
    if not cleaned:
        raise BackendError(BackendErrorKind.INVALID_STATE, "no keys were provided")
    return cleaned


def type_text(text: str, *, submit: bool = False, interval_s: float = 0.0) -> ActionOutcome:
    if not text:
        raise BackendError(BackendErrorKind.INVALID_STATE, "text to type must not be empty")
    gui = _gui()
    if text.isascii() and not any(char in text for char in "\r\n\t"):
        gui.write(text, interval=interval_s)
        mode = "typed"
    else:
        _paste(text)
        mode = "pasted"
    if submit:
        gui.press("enter")
    return ActionOutcome(
        detail=f"{mode} {len(text)} characters" + (" and pressed Enter" if submit else ""),
        data={"chars": len(text), "submit": submit, "mode": mode},
    )


def _paste(text: str) -> None:
    previous: str | None = None
    try:
        previous = pyperclip.paste()
    except Exception:
        previous = None
    try:
        pyperclip.copy(text)
    except Exception as exc:
        raise BackendError(
            BackendErrorKind.FAILED, f"cannot write to the clipboard: {exc}"
        ) from exc
    time.sleep(0.05)
    _gui().hotkey("ctrl", "v")
    time.sleep(0.15)
    if previous is not None:
        try:
            pyperclip.copy(previous)
        except Exception:
            log.debug("could not restore the previous clipboard contents")


def press_keys(keys: list[str]) -> ActionOutcome:
    mapped = _normalise(keys)
    gui = _gui()
    if len(mapped) == 1:
        gui.press(mapped[0])
        detail = f"pressed {mapped[0]}"
    else:
        gui.hotkey(*mapped)
        detail = "pressed " + "+".join(mapped)
    return ActionOutcome(detail=detail, data={"keys": mapped})


__all__ = ["press_keys", "type_text"]
