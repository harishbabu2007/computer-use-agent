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


def bring_windows_to_current_desktop(*, processes: tuple[str, ...] = ("chrome.exe",)) -> int:
    """Move windows owned by ``processes`` onto the active virtual desktop.

    Returns how many windows were moved. Used after connecting to Chrome so the
    browser the agent drives is on the desktop the user is actually looking at.
    """
    from pyvda import VirtualDesktop, get_apps_by_z_order

    try:
        current = VirtualDesktop.current()
    except Exception as exc:
        raise BackendError(
            BackendErrorKind.UNAVAILABLE, f"virtual desktop API unavailable: {exc}"
        ) from exc

    wanted = {name.casefold() for name in processes}
    moved = 0
    for view in get_apps_by_z_order(switcher_windows=True, current_desktop=False):
        try:
            if view.is_on_current_desktop():
                continue
            name = _window_process(view.hwnd)
            if name is None or name.casefold() not in wanted:
                continue
            view.move(current)
            moved += 1
        except Exception:
            log.debug("could not move a window to the current desktop", exc_info=True)
    if moved:
        log.info("moved %d window(s) to the current virtual desktop", moved)
    return moved


__all__ = ["bring_windows_to_current_desktop", "list_desktops", "switch"]
