"""Concrete desktop backend: all native work happens on one COM worker thread."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from computer.base import DesktopBackend
from computer.desktop import apps, keyboard, mouse, screenshot, virtual_desktop, windows
from computer.desktop.accessibility import UiTreeReader
from computer.desktop.dpi import enable_dpi_awareness
from computer.desktop.worker import ComWorker
from computer.types import (
    ActionOutcome,
    BackendError,
    BackendErrorKind,
    Direction,
    LaunchedApplication,
    MouseButton,
    Rect,
    ScreenCapture,
    UiNode,
    VirtualDesktopInfo,
    WindowInfo,
)
from config.settings import Settings

log = logging.getLogger("agent.desktop.controller")

# Process names / title hints used to identify the window of a launched app.
_APP_WINDOW_HINTS: dict[str, tuple[frozenset[str], tuple[str, ...]]] = {
    "notepad": (frozenset({"notepad.exe"}), ("notepad",)),
    "explorer": (frozenset({"explorer.exe"}), ("file explorer",)),
    "calculator": (
        frozenset({"calculatorapp.exe", "calculator.exe", "applicationframehost.exe", "calc.exe"}),
        ("calculator",),
    ),
    "paint": (frozenset({"mspaint.exe", "paintapp.exe"}), ("paint",)),
    "vscode": (frozenset({"code.exe"}), ("visual studio code",)),
}


class DesktopController(DesktopBackend):
    """Async facade over Win32/UIA/pyautogui. Safe to construct before COM setup."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._worker = ComWorker("desktop")
        self._reader: UiTreeReader | None = None
        self.ready = True

    # --- async interface --------------------------------------------------
    async def capture_screen(self, *, region: Rect | None = None) -> ScreenCapture:
        return await self._worker.run(self._capture, region)

    async def list_windows(self, *, include_minimized: bool = True) -> list[WindowInfo]:
        return await self._worker.run(windows.list_windows, include_minimized=include_minimized)

    async def focus_window(
        self, *, title: str | None = None, handle: int | None = None
    ) -> WindowInfo:
        return await self._worker.run(self._focus, title, handle)

    async def tile_windows(
        self,
        *,
        left_title: str | None = None,
        left_handle: int | None = None,
        right_title: str | None = None,
        right_handle: int | None = None,
        layout: str = "side_by_side",
        gap: int = 0,
    ) -> list[WindowInfo]:
        return await self._worker.run(
            self._tile_windows,
            left_title,
            left_handle,
            right_title,
            right_handle,
            layout,
            gap,
        )

    async def move_window(
        self,
        *,
        title: str | None = None,
        handle: int | None = None,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> WindowInfo:
        return await self._worker.run(self._move_window, title, handle, x, y, width, height)

    async def snap_window(
        self, *, title: str | None = None, handle: int | None = None, position: str
    ) -> WindowInfo:
        return await self._worker.run(self._snap_window, title, handle, position)

    async def close_window(
        self, *, title: str | None = None, handle: int | None = None
    ) -> ActionOutcome:
        return await self._worker.run(self._close, title, handle)

    async def ui_tree(
        self,
        *,
        title: str | None = None,
        handle: int | None = None,
        max_nodes: int = 400,
        max_depth: int = 12,
        name_max_chars: int = 80,
    ) -> list[UiNode]:
        return await self._worker.run(
            self._ui_tree, title, handle, max_nodes, max_depth, name_max_chars
        )

    async def click(
        self,
        *,
        x: int | None = None,
        y: int | None = None,
        element_id: str | None = None,
        button: MouseButton = "left",
        clicks: int = 1,
    ) -> ActionOutcome:
        return await self._worker.run(self._click, x, y, element_id, button, clicks)

    async def type_text(
        self,
        *,
        text: str,
        submit: bool = False,
        interval_s: float | None = None,
        replace: bool = False,
    ) -> ActionOutcome:
        interval = self.settings.desktop_type_interval_s if interval_s is None else interval_s
        return await self._worker.run(
            keyboard.type_text,
            text,
            submit=submit,
            interval_s=interval,
            key_delay_s=self.settings.desktop_key_delay_s,
            settle_s=self.settings.desktop_action_settle_s,
            replace=replace,
        )

    async def press_keys(self, *, keys: list[str]) -> ActionOutcome:
        return await self._worker.run(
            keyboard.press_keys,
            keys,
            key_delay_s=self.settings.desktop_key_delay_s,
            settle_s=self.settings.desktop_action_settle_s,
        )

    async def scroll(
        self,
        *,
        direction: Direction = "down",
        amount: int = 3,
        x: int | None = None,
        y: int | None = None,
    ) -> ActionOutcome:
        return await self._worker.run(
            mouse.scroll_at,
            direction,
            amount,
            x=x,
            y=y,
            move_duration_s=self.settings.desktop_mouse_move_s,
            settle_s=self.settings.desktop_action_settle_s,
        )

    async def drag(
        self,
        *,
        from_x: int,
        from_y: int,
        to_x: int,
        to_y: int,
        duration_s: float = 0.4,
    ) -> ActionOutcome:
        return await self._worker.run(
            mouse.drag,
            from_x,
            from_y,
            to_x,
            to_y,
            duration_s=duration_s,
            move_duration_s=self.settings.desktop_mouse_move_s,
            settle_s=self.settings.desktop_action_settle_s,
        )

    async def wait(self, seconds: float) -> None:
        await self._worker.run(time.sleep, max(0.0, seconds))

    async def switch_virtual_desktop(
        self, *, index: int | None = None, direction: str | None = None
    ) -> VirtualDesktopInfo:
        return await self._worker.run(virtual_desktop.switch, index, direction)

    async def open_application(
        self,
        *,
        app: str,
        profile: str | None = None,
        url: str | None = None,
    ) -> LaunchedApplication:
        return await self._worker.run(self._open_application, app, profile, url)

    async def aclose(self) -> None:
        self._worker.shutdown()

    # --- worker-thread implementations -----------------------------------
    def _open_application(
        self, app: str, profile: str | None, url: str | None
    ) -> LaunchedApplication:
        is_chrome = apps.is_chrome_application(app)
        before: set[int] | None = None
        before_app_handles: set[int] | None = None
        if is_chrome:
            try:
                before = set(virtual_desktop.chrome_window_handles())
            except BackendError:
                # Without a reliable "before" snapshot we cannot tell which
                # window is new. Never guess: moving an existing window is worse
                # than leaving placement to Chrome.
                log.warning(
                    "could not enumerate existing Chrome windows; skipping window placement",
                    exc_info=True,
                )
        else:
            try:
                before_app_handles = {
                    info.handle
                    for info in windows.list_windows(include_minimized=True)
                    if info.handle is not None
                }
            except Exception:
                log.warning(
                    "could not snapshot existing windows; skipping new-window tracking",
                    exc_info=True,
                )
        try:
            launched = apps.launch(
                app,
                profile=profile,
                url=url,
                chrome_executable=self.settings.chrome_executable_path,
            )
        except FileNotFoundError as exc:
            raise BackendError(BackendErrorKind.UNAVAILABLE, str(exc)) from exc
        except ValueError as exc:
            raise BackendError(BackendErrorKind.INVALID_STATE, str(exc)) from exc
        except OSError as exc:
            raise BackendError(BackendErrorKind.FAILED, str(exc)) from exc

        if is_chrome:
            if before is None:
                return launched
            return self._place_new_chrome_window(launched, before)
        if before_app_handles is None:
            return launched
        return self._place_new_app_window(launched, before_app_handles)

    @staticmethod
    def _pick_app_window(
        candidates: list[WindowInfo], launched: LaunchedApplication
    ) -> WindowInfo | None:
        for info in candidates:
            if launched.pid is not None and info.pid == launched.pid:
                return info
        processes, title_hints = _APP_WINDOW_HINTS.get(launched.app.casefold(), (frozenset(), ()))
        process_names = {name.casefold() for name in processes}
        executable_name = Path(launched.executable).name.casefold()
        if executable_name:
            process_names.add(executable_name)
        hints = [hint.casefold() for hint in title_hints]
        if len(launched.app.strip()) >= 3:
            hints.append(launched.app.strip().casefold())
        for info in candidates:
            if info.process and info.process.casefold() in process_names:
                return info
        for info in candidates:
            title = info.title.casefold()
            if any(hint in title for hint in hints):
                return info
        return None

    def _wait_for_new_app_window(
        self, launched: LaunchedApplication, before: set[int]
    ) -> tuple[WindowInfo | None, bool]:
        deadline = time.monotonic() + self.settings.app_window_timeout_s
        while True:
            try:
                current = windows.list_windows(include_minimized=True)
            except Exception:
                log.debug("could not list windows while waiting", exc_info=True)
                current = []
            new = [
                info for info in current if info.handle is not None and info.handle not in before
            ]
            if new:
                match = self._pick_app_window(new, launched)
                if match is not None:
                    return match, True
            if time.monotonic() >= deadline:
                break
            time.sleep(0.1)
        try:
            current = windows.list_windows(include_minimized=True)
        except Exception:
            current = []
        new_final = [
            info for info in current if info.handle is not None and info.handle not in before
        ]
        match = self._pick_app_window(new_final, launched)
        if match is not None:
            return match, True
        if len(new_final) == 1:
            return new_final[0], True
        return self._pick_app_window(current, launched), False

    def _place_new_app_window(
        self, launched: LaunchedApplication, before: set[int]
    ) -> LaunchedApplication:
        info, is_new = self._wait_for_new_app_window(launched, before)
        if info is None or info.handle is None:
            log.warning(
                "%s started but no matching window appeared within %.1fs",
                launched.app,
                self.settings.app_window_timeout_s,
            )
            return launched
        hwnd = info.handle
        try:
            windows.focus_window(hwnd)
        except BackendError:
            log.warning("could not focus new window %s for %s", hwnd, launched.app, exc_info=True)
        if is_new:
            detail = launched.detail + f"; new window {hwnd}"
        else:
            log.warning(
                "no new top-level window for %s; using existing window %s", launched.app, hwnd
            )
            detail = (
                launched.detail + f"; existing window {hwnd} (no new top-level window appeared)"
            )
        return launched.model_copy(update={"window_handle": hwnd, "detail": detail})

    def _wait_for_new_chrome_window(self, before: set[int]) -> int | None:
        deadline = time.monotonic() + self.settings.chrome_window_timeout_s
        while True:
            try:
                current = virtual_desktop.chrome_window_handles()
            except BackendError:
                log.debug("could not list Chrome windows while waiting", exc_info=True)
                current = []
            for hwnd in current:
                if hwnd not in before:
                    return hwnd
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.1)

    def _place_new_chrome_window(
        self, launched: LaunchedApplication, before: set[int]
    ) -> LaunchedApplication:
        hwnd = self._wait_for_new_chrome_window(before)
        if hwnd is None:
            log.warning("Chrome started but no new top-level window appeared in time")
            return launched
        on_current = False
        try:
            moved = virtual_desktop.move_window_to_current_desktop(hwnd)
            on_current = True
            if moved:
                log.info("moved new Chrome window %s to the active virtual desktop", hwnd)
        except BackendError:
            log.warning(
                "could not move new Chrome window %s to the active virtual desktop",
                hwnd,
                exc_info=True,
            )
        try:
            windows.focus_window(hwnd)
        except BackendError:
            log.warning("could not focus new Chrome window %s", hwnd, exc_info=True)
        detail = launched.detail + (f"; new window {hwnd}")
        if on_current:
            detail += " on the current virtual desktop"
        return launched.model_copy(update={"window_handle": hwnd, "detail": detail})

    # --- worker-thread implementations -----------------------------------
    def _capture(self, region: Rect | None) -> ScreenCapture:
        enable_dpi_awareness()
        return screenshot.grab_screen(self.settings, region=region)

    def _reader_for(self) -> UiTreeReader:
        if self._reader is None:
            self._reader = UiTreeReader()
        return self._reader

    def _resolve_target(self, title: str | None, handle: int | None) -> int:
        if title is None and handle is None:
            import win32gui

            hwnd = win32gui.GetForegroundWindow()
            if not hwnd:
                raise BackendError(
                    BackendErrorKind.NOT_FOUND, "there is no foreground window to act on"
                )
            return hwnd
        return windows.find_window(title=title, handle=handle)

    def _focus(self, title: str | None, handle: int | None) -> WindowInfo:
        hwnd = windows.find_window(title=title, handle=handle)
        windows.focus_window(hwnd)
        return windows.describe_window(hwnd, foreground=hwnd)

    def _tile_windows(
        self,
        left_title: str | None,
        left_handle: int | None,
        right_title: str | None,
        right_handle: int | None,
        layout: str,
        gap: int,
    ) -> list[WindowInfo]:
        left = windows.find_window(title=left_title, handle=left_handle)
        right = windows.find_window(title=right_title, handle=right_handle)
        if left == right:
            raise BackendError(
                BackendErrorKind.INVALID_STATE,
                "left and right resolve to the same window; choose two different windows",
            )
        return windows.tile_windows(left, right, layout=layout, gap=gap)

    def _move_window(
        self,
        title: str | None,
        handle: int | None,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> WindowInfo:
        hwnd = windows.find_window(title=title, handle=handle)
        return windows.move_window(hwnd, x=x, y=y, width=width, height=height)

    def _snap_window(self, title: str | None, handle: int | None, position: str) -> WindowInfo:
        hwnd = windows.find_window(title=title, handle=handle)
        return windows.snap_window(hwnd, position=position)

    def _close(self, title: str | None, handle: int | None) -> ActionOutcome:
        hwnd = windows.find_window(title=title, handle=handle)
        title_text = windows.describe_window(hwnd).title
        windows.request_close(hwnd)
        return ActionOutcome(detail=f"sent close to '{title_text}'", data={"handle": hwnd})

    def _ui_tree(
        self,
        title: str | None,
        handle: int | None,
        max_nodes: int,
        max_depth: int,
        name_max_chars: int,
    ) -> list[UiNode]:
        hwnd = self._resolve_target(title, handle)
        reader = self._reader_for()
        return reader.read(
            hwnd,
            max_nodes=max_nodes,
            max_depth=max_depth,
            name_max_chars=name_max_chars,
        )

    def _click(
        self,
        x: int | None,
        y: int | None,
        element_id: str | None,
        button: str,
        clicks: int,
    ) -> ActionOutcome:
        if element_id:
            reader = self._reader_for()
            element = reader.resolve(element_id)
            hwnd = reader.element_window(element_id)
            if hwnd:
                windows.focus_window(hwnd)
            outcome = mouse.click_element(
                element,
                button=button,
                clicks=clicks,
                move_duration_s=self.settings.desktop_mouse_move_s,
                settle_s=self.settings.desktop_action_settle_s,
            )
            outcome.data.setdefault("element_id", element_id)
            return outcome
        if x is None or y is None:
            raise BackendError(
                BackendErrorKind.INVALID_STATE, "provide an element id or both x and y"
            )
        return mouse.click_at(
            x,
            y,
            button=button,
            clicks=clicks,
            move_duration_s=self.settings.desktop_mouse_move_s,
            settle_s=self.settings.desktop_action_settle_s,
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"DesktopController(ready={self.ready})"


__all__ = ["DesktopController"]
