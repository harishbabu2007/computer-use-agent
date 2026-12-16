"""The v1 tool catalogue: real desktop control, real Chrome, task completion.

Every tool validates its arguments with Pydantic, declares a risk level and
talks only to the backend protocols in `computer.base`.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from computer.types import (
    ActionOutcome,
    BrowserPageInfo,
    BrowserTargetKind,
    Direction,
    MouseButton,
    Rect,
    ScreenCapture,
    UiNode,
    WindowInfo,
)
from config.settings import Settings
from tools.registry import Tool, ToolRegistry
from tools.schemas import RiskLevel, ToolContext, ToolError, ToolErrorKind

log = logging.getLogger("agent.tools.actions")

_ARIA_PREVIEW_CHARS = 20_000
_URL_RE = re.compile(r"^(https?://|file://|about:)[^\s]+$", re.IGNORECASE)
_APP_URL_RE = re.compile(r"^(https?://|about:)[^\s]+$", re.IGNORECASE)


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Desktop argument models
# ---------------------------------------------------------------------------


class ScreenshotArgs(_Args):
    region: Rect | None = Field(
        default=None, description="Optional screen region to capture; omit for the full screen."
    )


class ListWindowsArgs(_Args):
    include_minimized: bool = Field(
        default=True, description="Include minimized windows in the listing."
    )


class WindowSelector(_Args):
    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="Case-insensitive substring of the window title.",
    )
    handle: int | None = Field(default=None, description="Exact window handle, if known.")

    @model_validator(mode="after")
    def _one_selector(self) -> Self:
        if self.title is None and self.handle is None:
            raise ValueError("provide either 'title' or 'handle'")
        return self


class WindowRef(_Args):
    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="Case-insensitive substring of the window title.",
    )
    handle: int | None = Field(default=None, description="Exact window handle, if known.")

    @model_validator(mode="after")
    def _one_selector(self) -> Self:
        if self.title is None and self.handle is None:
            raise ValueError("provide either 'title' or 'handle'")
        return self


class TileWindowsArgs(_Args):
    left: WindowRef = Field(
        description="First window: left half for side_by_side, or top half for stacked."
    )
    right: WindowRef = Field(
        description="Second window: right half for side_by_side, or bottom half for stacked."
    )
    layout: Literal["side_by_side", "stacked"] = Field(
        default="side_by_side",
        description="side_by_side puts them left/right; stacked puts them top/bottom.",
    )
    gap: int = Field(default=0, ge=0, le=64, description="Pixels between the two windows.")


class MoveWindowArgs(WindowSelector):
    x: int = Field(ge=-10000, le=10000, description="Left edge of the window in screen pixels.")
    y: int = Field(ge=-10000, le=10000, description="Top edge of the window in screen pixels.")
    width: int = Field(ge=100, le=10000, description="Window width in pixels.")
    height: int = Field(ge=100, le=10000, description="Window height in pixels.")


SnapPosition = Literal[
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
]


class SnapWindowArgs(WindowSelector):
    position: SnapPosition = Field(
        description=(
            "Where to place the window: left/right/top/bottom half, one of the four "
            "quadrants, center, maximize, minimize or restore."
        )
    )


class UiTreeArgs(_Args):
    title: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="Window title substring; omit to use the foreground window.",
    )
    handle: int | None = Field(default=None, description="Exact window handle, if known.")
    max_nodes: int = Field(default=400, ge=20, le=2000)
    max_depth: int = Field(default=12, ge=1, le=40)


class ClickArgs(_Args):
    x: int | None = Field(default=None, description="Screen x coordinate.")
    y: int | None = Field(default=None, description="Screen y coordinate.")
    element_id: str | None = Field(
        default=None, description="Element id from desktop_ui_tree; preferred over coordinates."
    )
    button: MouseButton = Field(default="left")
    clicks: int = Field(default=1, ge=1, le=3)

    @model_validator(mode="after")
    def _target_present(self) -> Self:
        if self.element_id is None and (self.x is None or self.y is None):
            raise ValueError("provide 'element_id' or both 'x' and 'y'")
        return self


class TypeTextArgs(_Args):
    text: str = Field(
        min_length=1, max_length=4000, description="Text to type into the focused control."
    )
    submit: bool = Field(default=False, description="Press Enter after typing.")
    replace: bool = Field(
        default=False,
        description=(
            "Select all existing content (Ctrl+A) before typing. Use this in File name / "
            "search boxes so the new text replaces old content instead of appending to it."
        ),
    )


class PressKeysArgs(_Args):
    keys: list[str] = Field(
        min_length=1,
        max_length=6,
        description="Key combination, e.g. ['ctrl','l'] or ['enter'].",
    )


class ScrollArgs(_Args):
    direction: Direction = Field(default="down")
    amount: int = Field(default=3, ge=1, le=30, description="Wheel notches.")
    x: int | None = Field(default=None, description="Point to scroll at; defaults to the cursor.")
    y: int | None = None


class DragArgs(_Args):
    from_x: int
    from_y: int
    to_x: int
    to_y: int
    duration_s: float = Field(default=0.4, ge=0.1, le=5.0)


class WaitArgs(_Args):
    seconds: float = Field(default=1.0, ge=0.1, le=30.0)


class VirtualDesktopArgs(_Args):
    index: int | None = Field(default=None, ge=0, le=16, description="Zero-based desktop index.")
    direction: Literal["next", "previous"] | None = Field(
        default=None, description="Move one desktop left or right."
    )

    @model_validator(mode="after")
    def _one(self) -> Self:
        if (self.index is None) == (self.direction is None):
            raise ValueError("provide exactly one of 'index' or 'direction'")
        return self


class OpenApplicationArgs(_Args):
    app: str = Field(
        min_length=1,
        max_length=260,
        description=(
            "Application to start: a friendly/Start Menu name (for example 'Word', "
            "'Excel', 'Spotify', 'Notepad', 'Visual Studio Code'), an executable on PATH "
            "(for example 'winword.exe'), or a full path to an .exe file. Friendly "
            "aliases chrome, notepad, explorer, calculator, paint and vscode also work."
        ),
    )
    profile: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description=(
            "Chrome only: profile directory to open, for example 'Default' or "
            "'Profile 3'. Use the directory from browser_list_profiles."
        ),
    )
    url: str | None = Field(
        default=None,
        max_length=2048,
        description="Chrome only: page to open in the new window (http, https or about).",
    )

    @model_validator(mode="after")
    def _chrome_only(self) -> Self:
        if self.app.strip().casefold() not in {"chrome", "google chrome"} and (
            self.profile or self.url
        ):
            raise ValueError("'profile' and 'url' only apply to Chrome")
        if self.profile and not re.fullmatch(r"[A-Za-z0-9 ._-]{1,64}", self.profile):
            raise ValueError(
                "profile must be a Chrome profile directory such as 'Default' or 'Profile 3'"
            )
        if self.url and not _APP_URL_RE.match(self.url):
            raise ValueError("url must start with http://, https:// or about:")
        return self


# ---------------------------------------------------------------------------
# Browser argument models
# ---------------------------------------------------------------------------


class BrowserOpenArgs(_Args):
    url: str = Field(description="Absolute URL to open, e.g. https://example.com.")
    new_tab: bool = Field(
        default=False, description="Open in a new tab instead of the current one."
    )

    @model_validator(mode="after")
    def _valid_url(self) -> Self:
        if not _URL_RE.match(self.url):
            raise ValueError("url must start with http://, https://, file:// or about:")
        return self


class BrowserConnectProfileArgs(_Args):
    profile: str = Field(
        min_length=1,
        max_length=120,
        description=(
            "Chrome profile to use: its directory (for example 'Profile 3') or the "
            "display name Chrome shows (for example 'iitj.ac.in' or 'work')."
        ),
    )


class BrowserSnapshotArgs(_Args):
    max_chars: int = Field(default=20_000, ge=1_000, le=40_000)


class BrowserClickArgs(_Args):
    target: str = Field(
        min_length=1,
        max_length=300,
        description=(
            "Element to act on: visible text, 'role:name' (for example 'button:Sign in'), "
            "label, placeholder, CSS selector, or a ref such as 'e12' from browser_snapshot."
        ),
    )
    target_kind: BrowserTargetKind = Field(
        default=BrowserTargetKind.TEXT,
        description=(
            "How to interpret 'target'. Prefer 'ref' (from the latest browser_snapshot) "
            "or 'text'; 'role' expects 'role:name'."
        ),
    )
    button: MouseButton = Field(default="left")


class BrowserTypeArgs(_Args):
    text: str = Field(min_length=1, max_length=4000)
    target: str | None = Field(
        default=None,
        max_length=300,
        description="Element to fill first; omit to type into the focused element.",
    )
    submit: bool = Field(default=False, description="Press Enter after typing.")


class BrowserPressKeyArgs(_Args):
    key: str = Field(min_length=1, max_length=40, description="e.g. Enter, Escape, Tab, Control+L.")


class BrowserScrollArgs(_Args):
    direction: Direction = Field(default="down")
    amount: int = Field(default=3, ge=1, le=30)


class BrowserNavigateArgs(_Args):
    action: Literal["back", "forward", "reload"] = Field(default="back")
    hard: bool = Field(default=False, description="For reload: bypass the cache.")


class SwitchTabArgs(_Args):
    index: int | None = Field(default=None, ge=0, le=200)
    title_contains: str | None = Field(default=None, max_length=200)
    url_contains: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _one(self) -> Self:
        chosen = [self.index, self.title_contains, self.url_contains]
        if sum(value is not None for value in chosen) != 1:
            raise ValueError("provide exactly one of 'index', 'title_contains', 'url_contains'")
        return self


class CloseTabArgs(_Args):
    index: int | None = Field(default=None, ge=0, le=200)


class EvalJsArgs(_Args):
    script: str = Field(
        min_length=1, max_length=4000, description="JavaScript expression evaluated in the page."
    )


class TaskCompleteArgs(_Args):
    summary: str = Field(
        min_length=3,
        max_length=2000,
        description="What was achieved, with concrete evidence (URLs, window titles, values).",
    )
    success: bool = Field(default=True, description="False if the objective could not be achieved.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _desktop(ctx: ToolContext) -> Any:
    if ctx.desktop is None:
        raise ToolError(
            ToolErrorKind.UNAVAILABLE, "desktop control is not available in this session"
        )
    return ctx.desktop


def _browser(ctx: ToolContext) -> Any:
    if ctx.browser is None:
        raise ToolError(
            ToolErrorKind.UNAVAILABLE,
            "Chrome control is not available in this session (check CHROME_CONNECTION_MODE)",
        )
    return ctx.browser


def _emit_screenshot(ctx: ToolContext, capture: ScreenCapture) -> None:
    if ctx.on_screenshot is None:
        return
    try:
        ctx.on_screenshot(capture)
    except Exception:
        log.warning("screenshot callback failed", exc_info=True)


def _render_nodes(nodes: list[UiNode], name_max: int) -> str:
    lines = [node.line(name_max) for node in nodes]
    text = "\n".join(lines)
    if len(text) > _ARIA_PREVIEW_CHARS:
        text = text[:_ARIA_PREVIEW_CHARS] + "\n… (truncated)"
    return text


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


# ---------------------------------------------------------------------------
# Desktop handlers
# ---------------------------------------------------------------------------


async def _screenshot(args: ScreenshotArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    capture: ScreenCapture = await desktop.capture_screen(region=args.region)
    _emit_screenshot(ctx, capture)
    payload = capture.public_dict()
    payload["attached"] = ctx.on_screenshot is not None
    return payload


async def _list_windows(args: ListWindowsArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    windows: list[WindowInfo] = await desktop.list_windows(include_minimized=args.include_minimized)
    return {
        "count": len(windows),
        "windows": [
            {
                "handle": window.handle,
                "title": window.title,
                "process": window.process,
                "foreground": window.is_foreground,
                "minimized": window.is_minimized,
                "rect": window.rect.as_dict() if window.rect else None,
            }
            for window in windows
        ],
    }


async def _focus_window(args: WindowSelector, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    info: WindowInfo = await desktop.focus_window(title=args.title, handle=args.handle)
    return {
        "title": info.title,
        "handle": info.handle,
        "rect": info.rect.as_dict() if info.rect else None,
    }


async def _tile_windows(args: TileWindowsArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    infos: list[WindowInfo] = await desktop.tile_windows(
        left_title=args.left.title,
        left_handle=args.left.handle,
        right_title=args.right.title,
        right_handle=args.right.handle,
        layout=args.layout,
        gap=args.gap,
    )
    windows = [
        {
            "handle": info.handle,
            "title": info.title,
            "process": info.process,
            "foreground": info.is_foreground,
            "rect": info.rect.as_dict() if info.rect else None,
        }
        for info in infos
    ]
    return {
        "layout": args.layout,
        "verified": _tiled_verified(windows, args.layout),
        "windows": windows,
    }


def _tiled_verified(windows: list[dict[str, Any]], layout: str) -> bool:
    if len(windows) != 2:
        return False
    first = windows[0].get("rect")
    second = windows[1].get("rect")
    if not first or not second:
        return False
    if layout == "stacked":
        return bool(
            first["bottom"] <= second["top"] + 8 and min(first["width"], second["width"]) > 50
        )
    return bool(
        first["right"] <= second["left"] + 8 and min(first["height"], second["height"]) > 50
    )


async def _move_window(args: MoveWindowArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    info: WindowInfo = await desktop.move_window(
        title=args.title,
        handle=args.handle,
        x=args.x,
        y=args.y,
        width=args.width,
        height=args.height,
    )
    return {
        "title": info.title,
        "handle": info.handle,
        "rect": info.rect.as_dict() if info.rect else None,
        "foreground": info.is_foreground,
        "minimized": info.is_minimized,
    }


async def _snap_window(args: SnapWindowArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    info: WindowInfo = await desktop.snap_window(
        title=args.title, handle=args.handle, position=args.position
    )
    return {
        "title": info.title,
        "handle": info.handle,
        "position": args.position,
        "rect": info.rect.as_dict() if info.rect else None,
        "foreground": info.is_foreground,
        "minimized": info.is_minimized,
    }


async def _close_window(args: WindowSelector, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    outcome: ActionOutcome = await desktop.close_window(title=args.title, handle=args.handle)
    return outcome.model_dump(mode="json")


async def _ui_tree(args: UiTreeArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    nodes: list[UiNode] = await desktop.ui_tree(
        title=args.title,
        handle=args.handle,
        max_nodes=args.max_nodes,
        max_depth=args.max_depth,
        name_max_chars=ctx.settings.ui_name_max_chars,
    )
    return {
        "count": len(nodes),
        "rendered": _render_nodes(nodes, ctx.settings.ui_name_max_chars),
        "elements": [node.model_dump(mode="json", exclude_none=True) for node in nodes],
    }


async def _click(args: ClickArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    outcome: ActionOutcome = await desktop.click(
        x=args.x,
        y=args.y,
        element_id=args.element_id,
        button=args.button,
        clicks=args.clicks,
    )
    return outcome.model_dump(mode="json")


async def _type_text(args: TypeTextArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    outcome: ActionOutcome = await desktop.type_text(
        text=args.text, submit=args.submit, replace=args.replace
    )
    result = outcome.model_dump(mode="json")
    # Never echo typed text back into the transcript wholesale.
    result["chars_typed"] = len(args.text)
    return result


async def _press_keys(args: PressKeysArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    outcome: ActionOutcome = await desktop.press_keys(keys=args.keys)
    return outcome.model_dump(mode="json")


async def _scroll(args: ScrollArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    outcome: ActionOutcome = await desktop.scroll(
        direction=args.direction, amount=args.amount, x=args.x, y=args.y
    )
    return outcome.model_dump(mode="json")


async def _drag(args: DragArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    outcome: ActionOutcome = await desktop.drag(
        from_x=args.from_x,
        from_y=args.from_y,
        to_x=args.to_x,
        to_y=args.to_y,
        duration_s=args.duration_s,
    )
    return outcome.model_dump(mode="json")


async def _wait(args: WaitArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    await desktop.wait(args.seconds)
    return {"waited_s": args.seconds}


async def _virtual_desktop(args: VirtualDesktopArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    info = await desktop.switch_virtual_desktop(index=args.index, direction=args.direction)
    return info.model_dump(mode="json")


async def _open_application(args: OpenApplicationArgs, ctx: ToolContext) -> dict[str, Any]:
    desktop = _desktop(ctx)
    opener = getattr(desktop, "open_application", None)
    if not callable(opener):
        raise ToolError(
            ToolErrorKind.UNAVAILABLE,
            "this desktop backend cannot start applications",
        )
    launched = await opener(app=args.app, profile=args.profile, url=args.url)
    return launched.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Browser handlers
# ---------------------------------------------------------------------------


def _page_payload(page: BrowserPageInfo, *, include_aria: bool = True) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "url": page.url,
        "title": page.title,
        "tab_index": page.tab_index,
        "truncated": page.truncated,
        "element_count": page.element_count,
        "profile": page.profile,
        "profile_name": page.profile_name,
    }
    if include_aria:
        payload["aria"] = page.aria
    return payload


async def _browser_list_profiles(_: _Args, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    lister = getattr(browser, "profiles", None)
    entries = list(lister()) if callable(lister) else []
    active = getattr(browser, "active_profile", "")
    return {
        "active": active,
        "count": len(entries),
        "profiles": [
            {
                "directory": entry.directory,
                "name": entry.name,
                "label": entry.label,
                "extension_state": entry.extension_state,
                "active": entry.directory == active,
            }
            for entry in entries
        ],
    }


async def _browser_connect_profile(
    args: BrowserConnectProfileArgs, ctx: ToolContext
) -> dict[str, Any]:
    browser = _browser(ctx)
    connect = getattr(browser, "use_profile", None)
    if not callable(connect):
        raise ToolError(
            ToolErrorKind.UNAVAILABLE,
            "this Chrome connection cannot switch profiles (only extension mode can)",
        )
    directory: str = await connect(args.profile)
    page: BrowserPageInfo = await browser.snapshot(max_chars=20_000)
    payload = _page_payload(page)
    payload["switched_to"] = directory
    return payload


async def _browser_open(args: BrowserOpenArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    page: BrowserPageInfo = await browser.open(args.url, new_tab=args.new_tab)
    return _page_payload(page)


async def _browser_snapshot(args: BrowserSnapshotArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    page: BrowserPageInfo = await browser.snapshot(max_chars=args.max_chars)
    return _page_payload(page)


async def _browser_click(args: BrowserClickArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    outcome: ActionOutcome = await browser.click(
        target=args.target, target_kind=args.target_kind.value, button=args.button
    )
    return outcome.model_dump(mode="json")


async def _browser_type(args: BrowserTypeArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    outcome: ActionOutcome = await browser.type_text(
        text=args.text, target=args.target, submit=args.submit
    )
    result = outcome.model_dump(mode="json")
    result["chars_typed"] = len(args.text)
    return result


async def _browser_press_key(args: BrowserPressKeyArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    outcome: ActionOutcome = await browser.press_key(key=args.key)
    return outcome.model_dump(mode="json")


async def _browser_scroll(args: BrowserScrollArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    outcome: ActionOutcome = await browser.scroll(direction=args.direction, amount=args.amount)
    return outcome.model_dump(mode="json")


async def _browser_navigate(args: BrowserNavigateArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    page: BrowserPageInfo = await browser.navigate(args.action, hard=args.hard)
    return _page_payload(page)


async def _browser_list_tabs(_: _Args, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    tabs = await browser.list_tabs()
    return {
        "count": len(tabs),
        "tabs": [tab.model_dump(mode="json") for tab in tabs],
    }


async def _browser_switch_tab(args: SwitchTabArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    page: BrowserPageInfo = await browser.switch_tab(
        index=args.index, title_contains=args.title_contains, url_contains=args.url_contains
    )
    return _page_payload(page)


async def _browser_close_tab(args: CloseTabArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    tabs = await browser.close_tab(index=args.index)
    return {"remaining": len(tabs), "tabs": [tab.model_dump(mode="json") for tab in tabs]}


async def _browser_screenshot(_: _Args, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    capture: ScreenCapture = await browser.screenshot()
    _emit_screenshot(ctx, capture)
    payload = capture.public_dict()
    payload["attached"] = ctx.on_screenshot is not None
    return payload


async def _browser_eval_js(args: EvalJsArgs, ctx: ToolContext) -> dict[str, Any]:
    browser = _browser(ctx)
    return {"result": _jsonable(await browser.eval_js(args.script))}


async def _task_complete(args: TaskCompleteArgs, ctx: ToolContext) -> dict[str, Any]:
    return {"summary": args.summary, "success": args.success}


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------


def desktop_tools() -> list[Tool]:
    return [
        Tool(
            name="desktop_screenshot",
            description=(
                "Capture the screen (or a region). Use when text/UI-tree information is "
                "insufficient, e.g. canvas apps, image content or layout problems."
            ),
            args_model=ScreenshotArgs,
            handler=_screenshot,
            risk=RiskLevel.SAFE,
            requires="desktop",
            tags=frozenset({"perception"}),
        ),
        Tool(
            name="desktop_list_windows",
            description="List visible top-level windows with handles, titles and foreground state.",
            args_model=ListWindowsArgs,
            handler=_list_windows,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
        Tool(
            name="desktop_focus_window",
            description="Bring a window to the foreground (acts like clicking its taskbar entry).",
            args_model=WindowSelector,
            handler=_focus_window,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
        Tool(
            name="desktop_move_window",
            description=(
                "Move and resize a window to exact screen coordinates (x, y, width, height) "
                "using Win32. Use for arbitrary placement, custom splits or multi-monitor "
                "layouts. Returns the resulting rectangle."
            ),
            args_model=MoveWindowArgs,
            handler=_move_window,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
        Tool(
            name="desktop_snap_window",
            description=(
                "Snap one window to the left/right/top/bottom half, a quadrant, center, "
                "maximize, minimize or restore it using Win32 window positioning. Works on "
                "the specified window regardless of focus; do not use win+arrow keys for "
                "this. Returns the resulting rectangle and state."
            ),
            args_model=SnapWindowArgs,
            handler=_snap_window,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
        Tool(
            name="desktop_tile_windows",
            description=(
                "Place two distinct windows side by side (left/right) or stacked (top/bottom) "
                "on one monitor using Win32 window positioning. Use this whenever the user asks "
                "to arrange windows, put windows side by side, split the screen, or compare two "
                "windows. Do NOT use desktop_press_keys with win+left/win+right for this: Snap "
                "acts on whichever window is focused and often moves the same window twice. "
                "Returns the resulting rectangles and verified=true when they no longer overlap."
            ),
            args_model=TileWindowsArgs,
            handler=_tile_windows,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
        Tool(
            name="desktop_close_window",
            description=(
                "Close a window. Unsaved changes may be lost; only use when the user asked "
                "to close the application."
            ),
            args_model=WindowSelector,
            handler=_close_window,
            risk=RiskLevel.DESTRUCTIVE,
            requires="desktop",
        ),
        Tool(
            name="desktop_ui_tree",
            description=(
                "Read the accessibility tree of a window (roles, names, values, element ids). "
                "Prefer this over screenshots for native applications; Chrome page content is "
                "not exposed here, use browser_snapshot instead."
            ),
            args_model=UiTreeArgs,
            handler=_ui_tree,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
        Tool(
            name="desktop_click",
            description=(
                "Click a UI element by element_id from desktop_ui_tree, or at screen coordinates."
            ),
            args_model=ClickArgs,
            handler=_click,
            risk=RiskLevel.CAUTION,
            requires="desktop",
        ),
        Tool(
            name="desktop_type_text",
            description=(
                "Type text into the focused control (Unicode safe, paced like a human). "
                "Use replace=true to select-all first, e.g. when filling a dialog's File name "
                "box that already contains text. Optionally press Enter after a short settle."
            ),
            args_model=TypeTextArgs,
            handler=_type_text,
            risk=RiskLevel.CAUTION,
            requires="desktop",
        ),
        Tool(
            name="desktop_press_keys",
            description="Press a key or key combination in the focused window.",
            args_model=PressKeysArgs,
            handler=_press_keys,
            risk=RiskLevel.CAUTION,
            requires="desktop",
        ),
        Tool(
            name="desktop_scroll",
            description="Scroll the focused window at the cursor position.",
            args_model=ScrollArgs,
            handler=_scroll,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
        Tool(
            name="desktop_drag",
            description=(
                "Drag from one screen point to another (sliders, selection, drag and drop)."
            ),
            args_model=DragArgs,
            handler=_drag,
            risk=RiskLevel.CAUTION,
            requires="desktop",
        ),
        Tool(
            name="desktop_wait",
            description="Pause briefly to let the UI settle before the next observation.",
            args_model=WaitArgs,
            handler=_wait,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
        Tool(
            name="desktop_switch_virtual_desktop",
            description="Switch to a virtual desktop by index or move one desktop left/right.",
            args_model=VirtualDesktopArgs,
            handler=_virtual_desktop,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
        Tool(
            name="desktop_open_application",
            description=(
                "Open any installed Windows application by Start Menu name (e.g. 'Word', "
                "'Excel', 'Spotify'), executable on PATH (e.g. 'winword.exe'), full path to "
                "an .exe, or friendly alias (chrome, notepad, explorer, calculator, paint, "
                "vscode). Use this to open apps instead of guessing keyboard shortcuts — "
                "Ctrl+Shift+N does not open VS Code and acts on whatever app happens to be "
                "focused. The result includes window_handle for the new window (when it can "
                "be identified), which can be passed to desktop_tile_windows, "
                "desktop_snap_window or desktop_move_window. For Chrome, pass the profile "
                "directory to open that profile (for example 'Profile 3'); Chrome always "
                "opens a fresh window on the current virtual desktop. Prefer "
                "browser_connect_profile when the task is about web pages: it opens a fresh "
                "Chrome window through Windows first, then attaches Playwright to the same "
                "profile."
            ),
            args_model=OpenApplicationArgs,
            handler=_open_application,
            risk=RiskLevel.SAFE,
            requires="desktop",
        ),
    ]


def browser_tools(*, allow_js: bool = False) -> list[Tool]:
    tools = [
        Tool(
            name="browser_list_profiles",
            description=(
                "List the Chrome profiles on this machine with their display names and "
                "Playwright Extension state. Use this when the task names a profile "
                "(for example 'college' or 'work') instead of assuming 'Default'."
            ),
            args_model=_Args,
            handler=_browser_list_profiles,
            risk=RiskLevel.SAFE,
            requires="browser",
            tags=frozenset({"perception"}),
        ),
        Tool(
            name="browser_connect_profile",
            description=(
                "Open a fresh Chrome window for a profile (directory 'Profile 3' or "
                "display name 'iitj.ac.in') on the user's current virtual desktop and "
                "attach Playwright to it. Existing Chrome windows are left untouched. "
                "The user's real tabs and logins in that profile become available. "
                "Call browser_list_profiles first if unsure."
            ),
            args_model=BrowserConnectProfileArgs,
            handler=_browser_connect_profile,
            risk=RiskLevel.SAFE,
            requires="browser",
        ),
        Tool(
            name="browser_open",
            description="Open a URL in the connected Chrome (current tab, or a new tab).",
            args_model=BrowserOpenArgs,
            handler=_browser_open,
            risk=RiskLevel.SAFE,
            requires="browser",
        ),
        Tool(
            name="browser_snapshot",
            description=(
                "Read the current tab as an accessibility (ARIA) snapshot with URL and title. "
                "Elements carry [ref=eN] markers that browser_click accepts with "
                "target_kind='ref'. Call this after every navigation or click."
            ),
            args_model=BrowserSnapshotArgs,
            handler=_browser_snapshot,
            risk=RiskLevel.SAFE,
            requires="browser",
        ),
        Tool(
            name="browser_click",
            description=(
                "Click an element by ref from browser_snapshot, visible text, 'role:name', "
                "label, placeholder or CSS selector."
            ),
            args_model=BrowserClickArgs,
            handler=_browser_click,
            risk=RiskLevel.CAUTION,
            requires="browser",
        ),
        Tool(
            name="browser_type_text",
            description="Type text into a page element, or into the focused element.",
            args_model=BrowserTypeArgs,
            handler=_browser_type,
            risk=RiskLevel.CAUTION,
            requires="browser",
        ),
        Tool(
            name="browser_press_key",
            description="Press a key inside the page (Enter, Escape, Tab, Control+L, ...).",
            args_model=BrowserPressKeyArgs,
            handler=_browser_press_key,
            risk=RiskLevel.CAUTION,
            requires="browser",
        ),
        Tool(
            name="browser_scroll",
            description="Scroll the page.",
            args_model=BrowserScrollArgs,
            handler=_browser_scroll,
            risk=RiskLevel.SAFE,
            requires="browser",
        ),
        Tool(
            name="browser_navigate",
            description="Go back, forward or reload the current tab.",
            args_model=BrowserNavigateArgs,
            handler=_browser_navigate,
            risk=RiskLevel.SAFE,
            requires="browser",
        ),
        Tool(
            name="browser_list_tabs",
            description="List open Chrome tabs with indexes, titles and URLs.",
            args_model=_Args,
            handler=_browser_list_tabs,
            risk=RiskLevel.SAFE,
            requires="browser",
        ),
        Tool(
            name="browser_switch_tab",
            description="Activate a tab by index, title substring or URL substring.",
            args_model=SwitchTabArgs,
            handler=_browser_switch_tab,
            risk=RiskLevel.SAFE,
            requires="browser",
        ),
        Tool(
            name="browser_close_tab",
            description="Close a tab. Destructive: the page and its unsaved form state are lost.",
            args_model=CloseTabArgs,
            handler=_browser_close_tab,
            risk=RiskLevel.DESTRUCTIVE,
            requires="browser",
        ),
        Tool(
            name="browser_screenshot",
            description=(
                "Screenshot the current tab's viewport (for canvas or visual verification)."
            ),
            args_model=_Args,
            handler=_browser_screenshot,
            risk=RiskLevel.SAFE,
            requires="browser",
        ),
    ]
    if allow_js:
        tools.append(
            Tool(
                name="browser_eval_js",
                description=(
                    "Evaluate JavaScript in the page and return the result. Only available when "
                    "BROWSER_ALLOW_JS_EVAL=true; prefer DOM tools when possible."
                ),
                args_model=EvalJsArgs,
                handler=_browser_eval_js,
                risk=RiskLevel.CAUTION,
                requires="browser",
            )
        )
    return tools


def control_tools() -> list[Tool]:
    return [
        Tool(
            name="task_complete",
            description=(
                "Declare the task finished. Provide a short summary with concrete evidence. "
                "Call this exactly once when the objective is achieved or proven impossible."
            ),
            args_model=TaskCompleteArgs,
            handler=_task_complete,
            risk=RiskLevel.SAFE,
            terminal=True,
        )
    ]


def build_default_registry(settings: Settings) -> ToolRegistry:
    registry = ToolRegistry(default_timeout_s=settings.tool_timeout_s)
    registry.register_all(desktop_tools())
    registry.register_all(browser_tools(allow_js=settings.browser_allow_js_eval))
    registry.register_all(control_tools())
    return registry


__all__ = [
    "ScreenshotArgs",
    "TaskCompleteArgs",
    "browser_tools",
    "build_default_registry",
    "control_tools",
    "desktop_tools",
]
