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
        time.sleep(0.1)
        return
    with suppress(win32gui.error):
        win32gui.SetForegroundWindow(hwnd)
    if win32gui.GetForegroundWindow() == hwnd:
        time.sleep(0.18)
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
    time.sleep(0.25)
    if win32gui.GetForegroundWindow() != hwnd:
        raise BackendError(
            BackendErrorKind.PERMISSION,
            "the window could not be brought to the foreground",
        )


def _monitor_work_area(hwnd: int) -> tuple[int, int, int, int]:
    """Usable work area (excluding the taskbar) of the monitor holding hwnd."""
    try:
        user32 = ctypes.windll.user32

        class _MonitorInfo(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
            ]

        # MONITOR_DEFAULTTONEAREST = 2
        hmon = user32.MonitorFromWindow(wintypes.HWND(hwnd), 2)
        info = _MonitorInfo()
        info.cbSize = ctypes.sizeof(_MonitorInfo)
        if hmon and user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            work = info.rcWork
            if work.right > work.left and work.bottom > work.top:
                return (int(work.left), int(work.top), int(work.right), int(work.bottom))
    except Exception:
        log.debug("GetMonitorInfoW failed; falling back to primary work area", exc_info=True)
    try:
        rect = wintypes.RECT()
        # SPI_GETWORKAREA = 0x0030
        ok = ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)
        if ok and rect.right > rect.left and rect.bottom > rect.top:
            return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    except Exception:
        log.debug("SystemParametersInfoW failed; using screen metrics", exc_info=True)
    width = int(ctypes.windll.user32.GetSystemMetrics(0)) or 1920
    height = int(ctypes.windll.user32.GetSystemMetrics(1)) or 1080
    return (0, 0, width, height)


def _is_zoomed(hwnd: int) -> bool:
    """True when the window is maximized.

    ``win32gui`` does not expose ``IsZoomed``, so call user32 directly.
    """
    try:
        return bool(ctypes.windll.user32.IsZoomed(wintypes.HWND(hwnd)))
    except (AttributeError, OSError):
        return False


def _tile_rects(
    work: tuple[int, int, int, int], layout: str, gap: int = 0
) -> list[tuple[int, int, int, int]]:
    """Split a work area into two exact non-overlapping rectangles."""
    left, top, right, bottom = work
    width = max(1, right - left)
    height = max(1, bottom - top)
    gap = max(0, min(gap, min(width, height) // 10))
    if layout == "stacked":
        half = (height - gap) // 2
        return [(left, top, right, top + half), (left, top + half + gap, right, bottom)]
    half = (width - gap) // 2
    return [(left, top, left + half, bottom), (left + half + gap, top, right, bottom)]


def _place_window(hwnd: int, target: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = target
    try:
        if win32gui.IsIconic(hwnd) or _is_zoomed(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            time.sleep(0.1)
        outer = win32gui.GetWindowRect(hwnd)
        visible = _dwm_rect(hwnd)
        if visible is not None:
            # Compensate for DWM's invisible resize borders so the visible
            # content edge lines up with the requested rectangle.
            dl = visible.left - outer[0]
            dt = visible.top - outer[1]
            dr = outer[2] - visible.right
            db = outer[3] - visible.bottom
        else:
            dl = dt = dr = db = 0
        flags = (
            getattr(win32con, "SWP_NOZORDER", 0x0004)
            | getattr(win32con, "SWP_NOACTIVATE", 0x0010)
            | getattr(win32con, "SWP_SHOWWINDOW", 0x0040)
        )
        win32gui.SetWindowPos(
            hwnd,
            0,
            x1 - dl,
            y1 - dt,
            (x2 - x1) + dl + dr,
            (y2 - y1) + dt + db,
            flags,
        )
    except win32gui.error as exc:
        raise BackendError(
            BackendErrorKind.FAILED, f"could not reposition window {hwnd}: {exc}"
        ) from exc


def tile_windows(
    left_hwnd: int, right_hwnd: int, *, layout: str = "side_by_side", gap: int = 0
) -> list[WindowInfo]:
    """Place two distinct windows side by side (or stacked) on one monitor.

    Uses SetWindowPos directly instead of Windows Snap keyboard shortcuts so it
    works regardless of which window currently has focus and cannot accidentally
    move the same window twice. Returns the resulting window descriptions.
    """
    if layout not in {"side_by_side", "stacked"}:
        raise BackendError(
            BackendErrorKind.INVALID_STATE, "layout must be 'side_by_side' or 'stacked'"
        )
    if left_hwnd == right_hwnd:
        raise BackendError(
            BackendErrorKind.INVALID_STATE,
            "the two windows resolve to the same window; choose two different windows",
        )
    for hwnd in (left_hwnd, right_hwnd):
        if not win32gui.IsWindow(hwnd):
            raise BackendError(BackendErrorKind.NOT_FOUND, f"window handle {hwnd} no longer exists")
    work = _monitor_work_area(left_hwnd)
    rects = _tile_rects(work, layout, gap)
    _place_window(left_hwnd, rects[0])
    _place_window(right_hwnd, rects[1])
    time.sleep(0.1)
    return [describe_window(left_hwnd), describe_window(right_hwnd)]


SNAP_POSITIONS = frozenset(
    {
        "left",
        "right",
        "top",
        "bottom",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
        "center",
        "maximize",
        "minimize",
        "restore",
    }
)


def _snap_rect(work: tuple[int, int, int, int], position: str) -> tuple[int, int, int, int]:
    left, top, right, bottom = work
    half_w = (right - left) // 2
    half_h = (bottom - top) // 2
    mid_x = left + half_w
    mid_y = top + half_h
    rects = {
        "left": (left, top, mid_x, bottom),
        "right": (mid_x, top, right, bottom),
        "top": (left, top, right, mid_y),
        "bottom": (left, mid_y, right, bottom),
        "top_left": (left, top, mid_x, mid_y),
        "top_right": (mid_x, top, right, mid_y),
        "bottom_left": (left, mid_y, mid_x, bottom),
        "bottom_right": (mid_x, mid_y, right, bottom),
    }
    return rects[position]


def move_window(hwnd: int, *, x: int, y: int, width: int, height: int) -> WindowInfo:
    """Move and resize a window to an exact rectangle (restoring if needed)."""
    if not win32gui.IsWindow(hwnd):
        raise BackendError(BackendErrorKind.NOT_FOUND, f"window handle {hwnd} no longer exists")
    if width < 100 or height < 100:
        raise BackendError(
            BackendErrorKind.INVALID_STATE, "window width and height must be at least 100 pixels"
        )
    _place_window(hwnd, (x, y, x + width, y + height))
    time.sleep(0.08)
    return describe_window(hwnd)


def snap_window(hwnd: int, *, position: str) -> WindowInfo:
    """Snap one window to a half/quadrant, center it, or maximize/minimize/restore."""
    if position not in SNAP_POSITIONS:
        raise BackendError(
            BackendErrorKind.INVALID_STATE,
            "position must be one of: " + ", ".join(sorted(SNAP_POSITIONS)),
        )
    if not win32gui.IsWindow(hwnd):
        raise BackendError(BackendErrorKind.NOT_FOUND, f"window handle {hwnd} no longer exists")
    if position == "restore":
        if win32gui.IsIconic(hwnd) or _is_zoomed(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.1)
        return describe_window(hwnd)
    if position == "minimize":
        win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
        time.sleep(0.1)
        return describe_window(hwnd)
    if position == "maximize":
        win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
        time.sleep(0.1)
        return describe_window(hwnd)

    work = _monitor_work_area(hwnd)
    if position == "center":
        if win32gui.IsIconic(hwnd) or _is_zoomed(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            time.sleep(0.1)
        left, top, right, bottom = work
        outer = win32gui.GetWindowRect(hwnd)
        current_w = max(100, outer[2] - outer[0])
        current_h = max(100, outer[3] - outer[1])
        width = min(current_w, right - left)
        height = min(current_h, bottom - top)
        x = left + (right - left - width) // 2
        y = top + (bottom - top - height) // 2
        _place_window(hwnd, (x, y, x + width, y + height))
    else:
        _place_window(hwnd, _snap_rect(work, position))
    time.sleep(0.08)
    return describe_window(hwnd)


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
    "SNAP_POSITIONS",
    "describe_window",
    "find_window",
    "focus_window",
    "list_windows",
    "move_window",
    "request_close",
    "snap_window",
    "tile_windows",
    "win32process_pid",
]
