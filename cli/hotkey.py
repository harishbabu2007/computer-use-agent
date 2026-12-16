"""Global emergency-stop hotkey.

The default combination (``ctrl+alt+shift+q``) sets a ``threading.Event`` from a
dedicated Win32 message-loop thread. The agent checks that event between every
step, so the same switch also covers cancellation requested with Ctrl+C.

Registration is best effort: if another application already owns the combination
the shell keeps working and Ctrl+C remains available.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from ctypes import wintypes
from dataclasses import dataclass

log = logging.getLogger("agent.cli.hotkey")

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_MODIFIERS = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "super": MOD_WIN,
}

_KEYS = {
    "space": 0x20,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "backspace": 0x08,
    "delete": 0x2E,
    "insert": 0x2D,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
}


@dataclass(frozen=True, slots=True)
class HotkeySpec:
    modifiers: int
    vk: int
    combination: str

    def describe(self) -> str:
        return self.combination


def parse_hotkey(combination: str) -> HotkeySpec:
    """Parse ``ctrl+alt+shift+q`` into Win32 modifier flags and a virtual key."""
    raw = (combination or "").strip().lower()
    if not raw:
        raise ValueError("hotkey must not be empty")
    parts = [part.strip() for part in raw.split("+") if part.strip()]
    if not parts:
        raise ValueError(f"invalid hotkey '{combination}'")

    modifiers = 0
    key: str | None = None
    for part in parts:
        if part in _MODIFIERS:
            modifiers |= _MODIFIERS[part]
            continue
        if key is not None:
            raise ValueError(f"hotkey '{combination}' names more than one key")
        key = part

    if key is None:
        raise ValueError(f"hotkey '{combination}' has no non-modifier key")
    if modifiers == 0:
        raise ValueError("hotkey needs at least one modifier (ctrl, alt, shift or win)")

    if key.startswith("f") and key[1:].isdigit() and 1 <= int(key[1:]) <= 24:
        vk = 0x70 + int(key[1:]) - 1
    elif len(key) == 1 and (key.isalpha() or key.isdigit()):
        vk = ord(key.upper())
    elif key in _KEYS:
        vk = _KEYS[key]
    else:
        raise ValueError(f"unsupported hotkey key '{key}'")
    return HotkeySpec(modifiers=modifiers, vk=vk, combination=raw)


class EmergencyHotkey:
    """Owns one global hotkey for the lifetime of the shell."""

    def __init__(self, event: threading.Event, combination: str = "ctrl+alt+shift+q") -> None:
        self.event = event
        self.spec = parse_hotkey(combination)
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._active = False

    def start(self) -> bool:
        if sys.platform != "win32":
            log.debug("emergency hotkey is only available on Windows")
            return False
        if self._thread is not None:
            return self._active
        self._thread = threading.Thread(target=self._run, name="agent-hotkey", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)
        return self._active

    def stop(self) -> None:
        if self._thread is None:
            return
        if sys.platform == "win32" and self._thread_id is not None:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                log.debug("could not post WM_QUIT to the hotkey thread", exc_info=True)
        self._thread.join(timeout=2.0)
        self._thread = None
        self._active = False

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        registered = bool(user32.RegisterHotKey(None, 1, self.spec.modifiers, self.spec.vk))
        self._active = registered
        self._ready.set()
        if not registered:
            log.warning(
                "could not register the emergency hotkey %s; Ctrl+C still cancels",
                self.spec.combination,
            )
            return
        try:
            message = wintypes.MSG()
            while user32.GetMessageW(ctypes.byref(message), None, 0, 0) != 0:
                if message.message == WM_HOTKEY and message.wParam == 1:
                    log.warning("emergency stop requested via %s", self.spec.combination)
                    self.event.set()
        finally:
            user32.UnregisterHotKey(None, 1)
            self._active = False


__all__ = [
    "MOD_ALT",
    "MOD_CONTROL",
    "MOD_SHIFT",
    "MOD_WIN",
    "EmergencyHotkey",
    "HotkeySpec",
    "parse_hotkey",
]
