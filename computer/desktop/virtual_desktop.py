"""Virtual desktop switching via pyvda, with keyboard fallback for direction."""

from __future__ import annotations

import logging
import time

from computer.types import BackendError, BackendErrorKind, VirtualDesktopInfo

log = logging.getLogger("agent.desktop.virtual_desktop")


def _desktops() -> list[object]:
    from pyvda import get_virtual_desktops

    return list(get_virtual_desktops())


def _names() -> list[str]:
    names: list[str] = []
    for desktop in _desktops():
        try:
            names.append(getattr(desktop, "name", "") or "")
        except Exception:
            names.append("")
    return names


def list_desktops() -> VirtualDesktopInfo:
    from pyvda import VirtualDesktop

    try:
        desktops = _desktops()
        current = VirtualDesktop.current().number - 1
    except Exception as exc:
        raise BackendError(
            BackendErrorKind.UNAVAILABLE, f"virtual desktop API unavailable: {exc}"
        ) from exc
    return VirtualDesktopInfo(count=len(desktops), current=max(0, current), names=_names())


def switch(index: int | None = None, direction: str | None = None) -> VirtualDesktopInfo:
    from pyvda import VirtualDesktop

    try:
        count = len(_desktops())
        if index is not None:
            if index < 0 or index >= count:
                raise BackendError(
                    BackendErrorKind.NOT_FOUND,
                    f"virtual desktop {index} does not exist ({count} available, 0-based)",
                )
            VirtualDesktop(number=index + 1).go()
        elif direction in {"next", "previous"}:
            import pyautogui

            key = "right" if direction == "next" else "left"
            pyautogui.hotkey("win", "ctrl", key)
            time.sleep(0.6)
        else:
            raise BackendError(
                BackendErrorKind.INVALID_STATE, "provide either an index or a direction"
            )
        current = VirtualDesktop.current().number - 1
    except BackendError:
        raise
    except Exception as exc:
        raise BackendError(
            BackendErrorKind.FAILED, f"could not switch virtual desktop: {exc}"
        ) from exc
    return VirtualDesktopInfo(count=len(_desktops()), current=max(0, current), names=_names())


def _window_process(hwnd: int) -> str | None:
    try:
        import psutil
        import win32process

        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        return psutil.Process(pid).name()
    except Exception:
        return None


def chrome_window_handles() -> list[int]:
    """Handles of all Chrome windows across every virtual desktop, front first.

    Uses the virtual-desktop view collection rather than ``EnumWindows`` so a
    window created on another desktop is still discoverable. Never moves or
    otherwise touches existing windows.
    """
    from pyvda import get_apps_by_z_order

    try:
        views = get_apps_by_z_order(switcher_windows=True, current_desktop=False)
    except Exception as exc:
        raise BackendError(
            BackendErrorKind.UNAVAILABLE, f"virtual desktop API unavailable: {exc}"
        ) from exc

    handles: list[int] = []
    seen: set[int] = set()
    for view in views:
        try:
            hwnd = int(view.hwnd)
        except Exception:
            continue
        if hwnd in seen:
            continue
        name = _window_process(hwnd)
        if name is None or name.casefold() != "chrome.exe":
            continue
        seen.add(hwnd)
        handles.append(hwnd)
    return handles


def move_window_to_current_desktop(hwnd: int) -> bool:
    """Move exactly one window to the active virtual desktop.

    Returns ``True`` when the window was moved and ``False`` when it was
    already on the current desktop. Only the supplied handle is ever touched.
    """
    from pyvda import AppView, VirtualDesktop

    try:
        current = VirtualDesktop.current()
        view = AppView(hwnd=hwnd)
        if view.is_on_current_desktop():
            return False
        view.move(current)
    except Exception as exc:
        raise BackendError(
            BackendErrorKind.FAILED,
            f"could not move window {hwnd} to the current virtual desktop: {exc}",
        ) from exc
    log.info("moved window %s to the current virtual desktop", hwnd)
    return True


__all__ = [
    "chrome_window_handles",
    "list_desktops",
    "move_window_to_current_desktop",
    "switch",
]
