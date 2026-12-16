"""Turn raw desktop/browser state into compact, model-ready observations.

The observer is deliberately read-only. It never clicks, types or navigates;
the orchestrator decides *when* to look, and the tool layer is the only path
that changes state.
"""

from __future__ import annotations

import base64
import logging
from typing import Any, Literal

from pydantic import BaseModel, Field

from computer.types import BrowserPageInfo, ScreenCapture, UiNode, WindowInfo
from config.settings import Settings, VisionMode
from models.schemas import ImagePart, ModelMessage, TextPart

log = logging.getLogger("agent.perception")

_MAX_VISIBLE_WINDOWS = 10
_MAX_ELEMENT_LINES = 220
_SCREENSHOT_HINT = (
    "Screenshot attached. Prefer element ids or coordinates in ORIGINAL screen pixels: "
    "multiply measured image coordinates by {inverse:.2f} (image scale {scale:.2f})."
)


def screenshot_hint(capture: ScreenCapture) -> str:
    """Explain how image coordinates map back to real screen pixels."""
    return _SCREENSHOT_HINT.format(
        inverse=1 / capture.scale if capture.scale else 1.0,
        scale=capture.scale,
    )


class VisionPolicy:
    """Decides when screenshots are captured and attached to model input."""

    def __init__(self, mode: VisionMode) -> None:
        self.mode = mode

    @property
    def enabled(self) -> bool:
        return self.mode is not VisionMode.OFF

    def should_capture(self, *, explicit: bool | None = None) -> bool:
        """``explicit`` comes from an explicit screenshot request or tool result."""
        if not self.enabled:
            return False
        if explicit is not None:
            return explicit
        return self.mode is VisionMode.EVERY_STEP

    def attach_explicit(self) -> bool:
        """Whether an explicitly requested screenshot may reach the model."""
        return self.enabled

    @property
    def auto_capture(self) -> bool:
        return self.mode is VisionMode.EVERY_STEP


class Observation(BaseModel):
    """One perception pass, rendered as text plus at most one screenshot."""

    kind: Literal["desktop", "browser"]
    text: str
    window: WindowInfo | None = None
    page: BrowserPageInfo | None = None
    elements: list[UiNode] = Field(default_factory=list)
    screenshot: ScreenCapture | None = None
    attached: bool = False

    def image_part(self, *, detail: Literal["low", "high"] = "low") -> ImagePart | None:
        if not self.attached or self.screenshot is None or not self.screenshot.base64_jpeg:
            return None
        try:
            payload = base64.b64decode(self.screenshot.base64_jpeg)
        except (ValueError, TypeError):  # pragma: no cover - controller always encodes
            log.warning("cannot decode screenshot for vision input")
            return None
        return ImagePart(
            data=payload,
            mime_type="image/jpeg",
            detail=detail,
            ref=str(self.screenshot.path) if self.screenshot.path else None,
        )

    def to_message(self) -> ModelMessage:
        parts: list[TextPart | ImagePart] = [TextPart(text=self.text)]
        image = self.image_part()
        if image is not None:
            parts.append(image)
        return ModelMessage(role="user", parts=parts)


class Observer:
    """Reads the desktop or Chrome and formats a bounded observation."""

    def __init__(
        self,
        settings: Settings,
        *,
        desktop: Any = None,
        browser: Any = None,
        policy: VisionPolicy | None = None,
    ) -> None:
        self.settings = settings
        self.desktop = desktop
        self.browser = browser
        self.policy = policy or VisionPolicy(settings.vision_mode)

    # --- desktop ----------------------------------------------------------
    async def observe_desktop(
        self,
        *,
        title: str | None = None,
        handle: int | None = None,
        include_screenshot: bool | None = None,
        max_nodes: int | None = None,
    ) -> Observation:
        if self.desktop is None:
            raise RuntimeError("desktop backend is not available")
        windows = await self.desktop.list_windows(include_minimized=False)
        foreground = next((window for window in windows if window.is_foreground), None)
        target = self._pick_window(windows, foreground, title=title, handle=handle)

        nodes: list[UiNode] = []
        if target is not None:
            nodes = await self.desktop.ui_tree(
                title=None,
                handle=target.handle,
                max_nodes=max_nodes or self.settings.ui_tree_max_nodes,
                max_depth=self.settings.ui_tree_max_depth,
                name_max_chars=self.settings.ui_name_max_chars,
            )

        text = self._format_desktop(windows, target, nodes)
        capture = None
        if self.policy.should_capture(explicit=include_screenshot):
            capture = await self.desktop.capture_screen()
            text += "\n\n" + screenshot_hint(capture)

        return Observation(
            kind="desktop",
            text=text,
            window=target,
            elements=nodes,
            screenshot=capture,
            attached=capture is not None and self.policy.should_capture(explicit=True),
        )

    # --- browser ----------------------------------------------------------
    def browser_setup(self) -> str:
        """Describe Chrome profiles without connecting to one.

        Auto-connecting the configured profile before the model has read the
        task is what made "use my college profile" run in the wrong profile.
        The model now chooses and opens the profile itself.
        """
        browser = self.browser
        configured = ""
        profiles: list[Any] = []
        if browser is not None:
            try:
                configured = str(getattr(browser, "active_profile", "") or "")
            except Exception:
                configured = ""
            try:
                lister = getattr(browser, "profiles", None)
                if callable(lister):
                    profiles = list(lister())
            except Exception:
                log.debug("could not list Chrome profiles during setup", exc_info=True)

        lines = ["Chrome is not connected yet. Choose a profile before touching the web."]
        if profiles:
            lines.append("Profiles found (directory — Chrome name, extension state):")
            for entry in profiles:
                marker = "  <- configured" if entry.directory == configured else ""
                lines.append(f"  - {entry.describe()}{marker}")
        else:
            lines.append(
                "No Chrome profiles could be listed; browser_list_profiles retries the scan."
            )
        lines.append(f"Configured profile: {configured or 'Default'}.")
        lines.append(
            "If the task names a profile (for example 'college', 'work' or a person), "
            "pass it to browser_connect_profile(profile='<directory>'): the agent opens "
            "a fresh window for that profile through Windows on the current virtual "
            "desktop (existing Chrome windows are never moved) and then attaches "
            "Playwright. "
            "Use desktop_open_application(app='chrome', profile=...) when the user asks to "
            "open Chrome or a URL on the desktop. If the task names no profile, connect "
            "the configured one. After connecting, continue with browser_snapshot or "
            "browser_open."
        )
        return "\n".join(lines)

    async def observe_browser(
        self,
        *,
        include_screenshot: bool | None = None,
        max_chars: int = 20_000,
    ) -> Observation:
        if self.browser is None:
            raise RuntimeError("Chrome backend is not available")
        page: BrowserPageInfo = await self.browser.snapshot(max_chars=max_chars)
        tabs = []
        try:
            tabs = await self.browser.list_tabs()
        except Exception:
            log.debug("could not list tabs during observation", exc_info=True)

        text = self._format_browser(page, len(tabs))
        capture = None
        if self.policy.should_capture(explicit=include_screenshot):
            capture = await self.browser.screenshot()
            text += "\n\n" + screenshot_hint(capture)

        return Observation(
            kind="browser",
            text=text,
            page=page,
            screenshot=capture,
            attached=capture is not None and self.policy.should_capture(explicit=True),
        )

    # --- formatting -------------------------------------------------------
    def _format_desktop(
        self,
        windows: list[WindowInfo],
        target: WindowInfo | None,
        nodes: list[UiNode],
    ) -> str:
        lines = ["Desktop state"]
        if target is not None:
            process = f", {target.process}" if target.process else ""
            rect = ""
            if target.rect is not None:
                box = target.rect
                rect = f", {box.width}x{box.height} at ({box.left},{box.top})"
            lines.append(f'Active window: "{target.title}"{process}{rect}')
        else:
            lines.append("Active window: (none found)")

        if windows:
            lines.append(f"Visible windows ({len(windows)}):")
            for window in windows[:_MAX_VISIBLE_WINDOWS]:
                marker = "*" if window.is_foreground else "-"
                process = f" [{window.process}]" if window.process else ""
                lines.append(f"  {marker} {window.title}{process} (handle {window.handle})")

        if nodes:
            lines.append(
                f"Accessibility elements ({len(nodes)}; click by element_id, ids expire "
                "after the next desktop_ui_tree):"
            )
            lines.extend(
                "  " + node.line(self.settings.ui_name_max_chars)
                for node in nodes[:_MAX_ELEMENT_LINES]
            )
            if len(nodes) > _MAX_ELEMENT_LINES:
                lines.append(f"  … {len(nodes) - _MAX_ELEMENT_LINES} more elements omitted")
        else:
            lines.append(
                "Accessibility elements: none exposed. Chrome page content is not visible "
                "to UI Automation; use the browser tools for web pages."
            )
        return "\n".join(lines)

    def _format_browser(self, page: BrowserPageInfo, tab_count: int) -> str:
        lines = ["Chrome state"]
        if page.profile:
            profile = page.profile
            if page.profile_name and page.profile_name != page.profile:
                profile += f" — {page.profile_name}"
            lines.append(f"Chrome profile: {profile}")
        position = ""
        if page.tab_index is not None and tab_count:
            position = f" (tab {page.tab_index + 1}/{tab_count})"
        lines.append(f'Active tab{position}: "{page.title}" — {page.url}')
        if page.aria:
            lines.append(
                "ARIA snapshot (use browser_click with target_kind='ref' and a ref "
                "such as 'e12'; refs are only valid for this snapshot):"
            )
            lines.append(page.aria)
            if page.truncated:
                lines.append("… snapshot truncated; scroll or focus the relevant area.")
        else:
            lines.append("ARIA snapshot: empty (the page may still be loading).")
        return "\n".join(lines)

    @staticmethod
    def _pick_window(
        windows: list[WindowInfo],
        foreground: WindowInfo | None,
        *,
        title: str | None,
        handle: int | None,
    ) -> WindowInfo | None:
        if handle is not None:
            return next((window for window in windows if window.handle == handle), None)
        if title:
            needle = title.casefold()
            return next((window for window in windows if needle in window.title.casefold()), None)
        return foreground


__all__ = ["Observation", "Observer", "VisionPolicy", "screenshot_hint"]
