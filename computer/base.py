"""Backend protocols implemented by the desktop and browser controllers.

The tool layer programs against these protocols only, which keeps it testable
with fakes and keeps Windows/Playwright imports out of the agent core.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from computer.types import (
    ActionOutcome,
    BrowserPageInfo,
    BrowserTabInfo,
    Direction,
    LaunchedApplication,
    MouseButton,
    Rect,
    ScreenCapture,
    UiNode,
    VirtualDesktopInfo,
    WindowInfo,
)


@runtime_checkable
class DesktopBackend(Protocol):
    ready: bool

    async def capture_screen(self, *, region: Rect | None = None) -> ScreenCapture: ...

    async def list_windows(self, *, include_minimized: bool = True) -> list[WindowInfo]: ...

    async def focus_window(
        self, *, title: str | None = None, handle: int | None = None
    ) -> WindowInfo: ...

    async def tile_windows(
        self,
        *,
        left_title: str | None = None,
        left_handle: int | None = None,
        right_title: str | None = None,
        right_handle: int | None = None,
        layout: str = "side_by_side",
        gap: int = 0,
    ) -> list[WindowInfo]: ...

    async def move_window(
        self,
        *,
        title: str | None = None,
        handle: int | None = None,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> WindowInfo: ...

    async def snap_window(
        self, *, title: str | None = None, handle: int | None = None, position: str
    ) -> WindowInfo: ...

    async def close_window(
        self, *, title: str | None = None, handle: int | None = None
    ) -> ActionOutcome: ...

    async def ui_tree(
        self,
        *,
        title: str | None = None,
        handle: int | None = None,
        max_nodes: int = 400,
        max_depth: int = 12,
        name_max_chars: int = 80,
    ) -> list[UiNode]: ...

    async def click(
        self,
        *,
        x: int | None = None,
        y: int | None = None,
        element_id: str | None = None,
        button: MouseButton = "left",
        clicks: int = 1,
    ) -> ActionOutcome: ...

    async def type_text(
        self,
        *,
        text: str,
        submit: bool = False,
        interval_s: float | None = None,
        replace: bool = False,
    ) -> ActionOutcome: ...

    async def press_keys(self, *, keys: list[str]) -> ActionOutcome: ...

    async def scroll(
        self,
        *,
        direction: Direction = "down",
        amount: int = 3,
        x: int | None = None,
        y: int | None = None,
    ) -> ActionOutcome: ...

    async def drag(
        self,
        *,
        from_x: int,
        from_y: int,
        to_x: int,
        to_y: int,
        duration_s: float = 0.4,
    ) -> ActionOutcome: ...

    async def wait(self, seconds: float) -> None: ...

    async def switch_virtual_desktop(
        self, *, index: int | None = None, direction: str | None = None
    ) -> VirtualDesktopInfo: ...

    async def open_application(
        self,
        *,
        app: str,
        profile: str | None = None,
        url: str | None = None,
    ) -> LaunchedApplication: ...


@runtime_checkable
class BrowserBackend(Protocol):
    ready: bool

    @property
    def active_profile(self) -> str: ...

    def profiles(self) -> list[Any]: ...

    async def use_profile(self, profile: str) -> str: ...

    async def list_tabs(self) -> list[BrowserTabInfo]: ...

    async def open(self, url: str, *, new_tab: bool = False) -> BrowserPageInfo: ...

    async def snapshot(self, *, max_chars: int = 20_000) -> BrowserPageInfo: ...

    async def navigate(self, action: str, *, hard: bool = False) -> BrowserPageInfo: ...

    async def click(
        self, *, target: str, target_kind: str = "text", button: MouseButton = "left"
    ) -> ActionOutcome: ...

    async def type_text(
        self, *, text: str, target: str | None = None, submit: bool = False
    ) -> ActionOutcome: ...

    async def press_key(self, *, key: str) -> ActionOutcome: ...

    async def scroll(self, *, direction: Direction = "down", amount: int = 3) -> ActionOutcome: ...

    async def screenshot(self) -> ScreenCapture: ...

    async def switch_tab(
        self,
        *,
        index: int | None = None,
        title_contains: str | None = None,
        url_contains: str | None = None,
    ) -> BrowserPageInfo: ...

    async def close_tab(self, *, index: int | None = None) -> list[BrowserTabInfo]: ...

    async def eval_js(self, script: str) -> Any: ...
