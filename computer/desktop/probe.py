"""Fast, non-destructive environment probe used by `doctor` and startup."""

from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(slots=True)
class ProbeResult:
    ok: bool
    detail: str


def probe_desktop() -> ProbeResult:
    problems: list[str] = []
    notes: list[str] = []

    try:
        import comtypes

        comtypes.CoInitialize()
    except Exception as exc:
        problems.append(f"COM init failed: {exc}")

    try:
        from computer.desktop.dpi import enable_dpi_awareness

        notes.append(f"dpi={enable_dpi_awareness()}")
    except Exception as exc:
        problems.append(f"DPI awareness failed: {exc}")

    try:
        import pywinauto
        from pywinauto import Desktop

        version = getattr(pywinauto, "__version__", "?")
        started = time.perf_counter()
        window_count = len(Desktop(backend="uia").windows())
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        notes.append(f"UIA={version} windows={window_count} ({elapsed_ms}ms)")
        if window_count == 0:
            problems.append("UI Automation returned no windows")
    except Exception as exc:
        problems.append(f"UI Automation failed: {exc}")

    try:
        import mss

        started = time.perf_counter()
        with mss.MSS() as grabber:
            monitor = grabber.monitors[1] if len(grabber.monitors) > 1 else grabber.monitors[0]
            grabber.grab(monitor)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        notes.append(f"screen={monitor['width']}x{monitor['height']} ({elapsed_ms}ms)")
    except Exception as exc:
        problems.append(f"screen capture failed: {exc}")

    try:
        import pyautogui

        size = pyautogui.size()
        notes.append(f"input={size.width}x{size.height}")
    except Exception as exc:
        problems.append(f"pyautogui unavailable: {exc}")

    try:
        from pyvda import get_virtual_desktops

        notes.append(f"virtual_desktops={len(get_virtual_desktops())}")
    except Exception as exc:
        problems.append(f"virtual desktops unavailable: {exc}")

    try:
        import win32gui  # noqa: F401

        notes.append("pywin32=ok")
    except Exception as exc:
        problems.append(f"pywin32 unavailable: {exc}")

    detail = "; ".join(notes)
    if problems:
        detail += " | problems: " + "; ".join(problems)
    return ProbeResult(ok=not problems, detail=detail)


__all__ = ["ProbeResult", "probe_desktop"]
