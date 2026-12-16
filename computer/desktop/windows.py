"""Top-level window discovery, geometry and activation via Win32 + DWM."""

from __future__ import annotations

import ctypes
import logging
import time
from contextlib import suppress
from ctypes import wintypes

import psutil
import win32con
import win32gui
import win32process

from computer.types import BackendError, BackendErrorKind, Rect, WindowInfo

log = logging.getLogger("agent.desktop.windows")

_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_DWMWA_CLOAKED = 14

_SKIP_CLASSES = frozenset(
    {
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "Progman",
        "WorkerW",
        "Windows.UI.Core.CoreWindow",
        "ApplicationFrameWindow_Hidden",
    }
)
_SKIP_TITLES = frozenset({"", "Program Manager", "Taskbar", "Windows Input Experience"})

_process_names: dict[int, str] = {}


def _process_name(pid: int) -> str | None:
    cached = _process_names.get(pid)
    if cached is not None:
        return cached or None
    try:
        name = psutil.Process(pid).name()
    except (psutil.Error, OSError):
        name = ""
    _process_names[pid] = name
    if len(_process_names) > 512:
        _process_names.clear()
        _process_names[pid] = name
    return name or None


def _dwm_rect(hwnd: int) -> Rect | None:
    try:
        rect = wintypes.RECT()
        result = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            _DWMWA_EXTENDED_FRAME_BOUNDS,
            ctypes.byref(rect),
            ctypes.sizeof(rect),
        )
        if result == 0 and rect.right > rect.left and rect.bottom > rect.top:
            return Rect(left=rect.left, top=rect.top, right=rect.right, bottom=rect.bottom)
    except (AttributeError, OSError):
        pass
    return None


def _is_cloaked(hwnd: int) -> bool:
    try:
        cloaked = wintypes.DWORD(0)
        result = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            _DWMWA_CLOAKED,
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return result == 0 and cloaked.value != 0
    except (AttributeError, OSError):
        return False


def _window_rect(hwnd: int) -> Rect | None:
    rect = _dwm_rect(hwnd)
    if rect is not None:
        return rect
    try:
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    except win32gui.error:
        return None
    if right <= left or bottom <= top:
        return None
    return Rect(left=left, top=top, right=right, bottom=bottom)


def describe_window(hwnd: int, *, foreground: int | None = None) -> WindowInfo:
    title = win32gui.GetWindowText(hwnd) or ""
    try:
        _, pid = win32process_pid(hwnd)
    except Exception:
        pid = None
    try:
        is_minimized = bool(win32gui.IsIconic(hwnd))
    except win32gui.error:
        is_minimized = False
    active = foreground if foreground is not None else win32gui.GetForegroundWindow()
    return WindowInfo(
        handle=hwnd,
        title=title,
        process=_process_name(pid) if pid else None,
        pid=pid,
        rect=_window_rect(hwnd),
        is_foreground=active == hwnd,
        is_minimized=is_minimized,
    )


def win32process_pid(hwnd: int) -> tuple[int | None, int | None]:
    """(thread_id, pid) for a window."""
    try:
        thread_id, pid = win32process.GetWindowThreadProcessId(hwnd)
    except win32gui.error as exc:
        raise BackendError(BackendErrorKind.FAILED, f"cannot read window owner: {exc}") from exc
    return thread_id, pid


def list_windows(*, include_minimized: bool = True) -> list[WindowInfo]:
    """Visible, titled application windows, most recently active first."""
    foreground = win32gui.GetForegroundWindow()
    found: list[WindowInfo] = []

    def _collect(hwnd: int, _: object) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd) or _is_cloaked(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd) or ""
            if title.strip() in _SKIP_TITLES:
                return True
            class_name = win32gui.GetClassName(hwnd)
            if class_name in _SKIP_CLASSES:
                return True
            minimized = bool(win32gui.IsIconic(hwnd))
            if minimized and not include_minimized:
                return True
            info = describe_window(hwnd, foreground=foreground)
            if info.rect is None:
                return True
            found.append(info)
        except (win32gui.error, OSError):
            pass
        return True

    win32gui.EnumWindows(_collect, None)
    found.sort(key=lambda info: (not info.is_foreground, info.is_minimized, info.title.casefold()))
    return found


def find_window(*, title: str | None = None, handle: int | None = None) -> int:
    if handle is not None:
        if not win32gui.IsWindow(handle):
            raise BackendError(
                BackendErrorKind.NOT_FOUND, f"window handle {handle} no longer exists"
            )
        if title and title.casefold() not in (win32gui.GetWindowText(handle) or "").casefold():
            actual = win32gui.GetWindowText(handle) or ""
            raise BackendError(
                BackendErrorKind.NOT_FOUND,
                f"window {handle} is '{actual}', which does not match '{title}'",
            )
        return handle

    needle = (title or "").strip().casefold()
    if not needle:
        raise BackendError(BackendErrorKind.INVALID_STATE, "a window title or handle is required")

    windows = list_windows()
    matches = [info for info in windows if needle in info.title.casefold()]
    if not matches:
        available = "; ".join(f"'{info.title}'" for info in windows[:8]) or "(none)"
        raise BackendError(
            BackendErrorKind.NOT_FOUND,
            f"no window title contains '{title}'. Open windows: {available}",
        )
    preferred = next((info for info in matches if info.is_foreground), matches[0])
    if preferred.handle is None:  # pragma: no cover - defensive
        raise BackendError(BackendErrorKind.FAILED, "window has no handle")
    return preferred.handle


def focus_window(hwnd: int) -> None:
    """Restore and activate a window, working around foreground-lock rules."""
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.15)
    if win32gui.GetForegroundWindow() == hwnd:
        return
    with suppress(win32gui.error):
        win32gui.SetForegroundWindow(hwnd)
    if win32gui.GetForegroundWindow() == hwnd:
        return

    # Foreground lock workaround: a synthetic ALT tap releases the lock.
    user32 = ctypes.windll.user32
    user32.keybd_event(win32con.VK_MENU, 0, 0, 0)
    user32.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
    try:
        win32gui.BringWindowToTop(hwnd)
        win32gui.SetForegroundWindow(hwnd)
    except win32gui.error as exc:
        raise BackendError(
            BackendErrorKind.PERMISSION,
            f"Windows refused to activate the window ({exc})",
        ) from exc
    time.sleep(0.2)
    if win32gui.GetForegroundWindow() != hwnd:
        raise BackendError(
            BackendErrorKind.PERMISSION,
            "the window could not be brought to the foreground",
        )


def request_close(hwnd: int, *, wait_s: float = 2.0) -> None:
    try:
        win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
    except win32gui.error as exc:
        raise BackendError(
            BackendErrorKind.PERMISSION, f"cannot close window {hwnd}: {exc}"
        ) from exc
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if not win32gui.IsWindow(hwnd):
            return
        time.sleep(0.1)


__all__ = [
    "describe_window",
    "find_window",
    "focus_window",
    "list_windows",
    "request_close",
    "win32process_pid",
]
