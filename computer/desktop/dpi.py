"""DPI awareness must be set before any UIA, screenshot or input call."""

from __future__ import annotations

import ctypes
import logging

log = logging.getLogger("agent.desktop.dpi")

_SET = False
_MODE = "unknown"


def enable_dpi_awareness() -> str:
    """Opt this process into per-monitor-v2 DPI awareness (idempotent).

    Returns the mode that was actually applied. Called once per worker thread
    before pywinauto/pyautogui/mss load, so coordinates are physical pixels.
    """
    global _SET, _MODE
    if _SET:
        return _MODE
    try:
        user32 = ctypes.windll.user32
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):  # PER_MONITOR_AWARE_V2
            _MODE = "per-monitor-v2"
            _SET = True
            return _MODE
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        _MODE = "per-monitor"
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
            _MODE = "system"
        except (AttributeError, OSError):
            _MODE = "none"
    _SET = True
    log.debug("DPI awareness mode: %s", _MODE)
    return _MODE


def window_scale(hwnd: int | None) -> float:
    """Current DPI scale for a window (1.0 at 100%)."""
    if not hwnd:
        return 1.0
    try:
        dpi = ctypes.windll.user32.GetDpiForWindow(ctypes.c_void_p(hwnd))
    except (AttributeError, OSError):
        return 1.0
    return (dpi or 96) / 96.0


__all__ = ["enable_dpi_awareness", "window_scale"]
