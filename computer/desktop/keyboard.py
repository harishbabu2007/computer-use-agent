"""Keyboard input: paced typing, Unicode-safe clipboard paste, deliberate key chords."""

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

# Text longer than this is pasted instead of typed so long essays do not take
# half a minute and risk the tool timeout.
_PASTE_THRESHOLD_CHARS = 160


@lru_cache(maxsize=1)
def _gui() -> Any:
    import pyautogui

    pyautogui.FAILSAFE = True
    # Baseline pause between every low-level pyautogui call. Individual actions
    # add their own longer, human-like delays on top of this.
    pyautogui.PAUSE = 0.08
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


def _chord(gui: Any, keys: list[str], key_delay_s: float, *, hold_s: float = 0.06) -> None:
    """Press a key or chord with real delays between modifier down/up events.

    pyautogui.hotkey is nearly instantaneous; applications (Electron, Win32
    file dialogs, UWP apps) can drop modifier state when events arrive back to
    back, turning Ctrl+S into a plain 's'.
    """
    modifiers = keys[:-1]
    key = keys[-1]
    for modifier in modifiers:
        gui.keyDown(modifier)
        time.sleep(key_delay_s)
    gui.keyDown(key)
    time.sleep(hold_s)
    gui.keyUp(key)
    for modifier in reversed(modifiers):
        time.sleep(key_delay_s)
        gui.keyUp(modifier)


def type_text(
    text: str,
    *,
    submit: bool = False,
    interval_s: float = 0.05,
    key_delay_s: float = 0.08,
    settle_s: float = 0.25,
    replace: bool = False,
) -> ActionOutcome:
    if not text:
        raise BackendError(BackendErrorKind.INVALID_STATE, "text to type must not be empty")
    gui = _gui()
    if replace:
        _chord(gui, ["ctrl", "a"], key_delay_s)
        time.sleep(max(0.1, settle_s * 0.5))

    needs_paste = (
        not text.isascii()
        or any(char in text for char in "\r\n\t")
        or len(text) > _PASTE_THRESHOLD_CHARS
    )
    if needs_paste:
        _paste(text, key_delay_s=key_delay_s, settle_s=settle_s)
        mode = "pasted"
    else:
        gui.write(text, interval=max(0.0, interval_s))
        time.sleep(max(0.15, settle_s))
        mode = "typed"

    if submit:
        # Let the final character commit before sending Enter so dialogs do not
        # submit a truncated name.
        time.sleep(max(0.25, settle_s))
        _chord(gui, ["enter"], key_delay_s)
        time.sleep(settle_s)

    detail = f"{mode} {len(text)} characters"
    if replace:
        detail = "replaced selection and " + detail
    if submit:
        detail += " and pressed Enter"
    return ActionOutcome(
        detail=detail,
        data={
            "chars": len(text),
            "submit": submit,
            "mode": mode,
            "replaced": replace,
        },
    )


def _paste(text: str, *, key_delay_s: float = 0.08, settle_s: float = 0.25) -> None:
    try:
        pyperclip.copy(text)
    except Exception as exc:
        raise BackendError(
            BackendErrorKind.FAILED, f"cannot write to the clipboard: {exc}"
        ) from exc
    # Give Windows time to publish the clipboard before the paste shortcut and
    # confirm the write actually landed.
    time.sleep(max(0.15, settle_s * 0.7))
    try:
        if pyperclip.paste() != text:
            pyperclip.copy(text)
            time.sleep(max(0.15, settle_s * 0.7))
    except Exception:
        log.debug("could not verify clipboard contents", exc_info=True)
    _chord(_gui(), ["ctrl", "v"], key_delay_s)
    # Deliberately leave the text on the clipboard. Restoring the previous
    # clipboard here raced with apps/dialogs that read Ctrl+V asynchronously
    # and pasted the old clipboard contents instead of the requested text.
    time.sleep(max(0.4, settle_s + 0.15))


def press_keys(
    keys: list[str],
    *,
    key_delay_s: float = 0.08,
    settle_s: float = 0.25,
) -> ActionOutcome:
    mapped = _normalise(keys)
    gui = _gui()
    _chord(gui, mapped, key_delay_s)
    time.sleep(max(0.1, settle_s))
    detail = f"pressed {mapped[0]}" if len(mapped) == 1 else "pressed " + "+".join(mapped)
    return ActionOutcome(detail=detail, data={"keys": mapped})


__all__ = ["press_keys", "type_text"]
