"""Real Google Chrome control through Playwright.

The controller attaches to the user's own Chrome profile — it never starts
Playwright's bundled Chromium. Connection strategies, in order:

1. ``extension`` — the Playwright Extension inside the daily-driver profile
   (``extension://chrome/<profile>``). This sees the user's real tabs, logins
   and cookies.
2. ``cdp`` — an existing Chrome started with remote debugging enabled.
3. ``launch`` — a separate, dedicated automation profile launched with the real
   Chrome executable. Last resort only; no personal sessions are available.

Disconnecting never closes the user's browser: only Playwright is stopped.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlencode

from computer.base import BrowserBackend
from computer.browser.capture import capture_from_jpeg
from computer.browser.locators import locator_for
from computer.chrome_detect import (
    ChromeInfo,
    ChromeProfile,
    detect_chrome,
    list_profiles,
    resolve_profile,
)
from computer.types import (
    ActionOutcome,
    BackendError,
    BackendErrorKind,
    BrowserPageInfo,
    BrowserTabInfo,
    Direction,
    MouseButton,
    ScreenCapture,
)
from config.defaults import BROWSER_SETTLE_MS, CHROME_EXTENSION_ID
from config.settings import ChromeMode, Settings, VisionMode
from logsetup.redaction import redact

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime Playwright import
    pass

log = logging.getLogger("agent.browser.controller")

PlaywrightFactory = Callable[[], Awaitable[Any]]
ChromeProbe = Callable[..., ChromeInfo]
ConnectedHook = Callable[[ChromeMode], Awaitable[None]]
ProfileLauncher = Callable[[str], Awaitable[str | None]]

_CLIENT_NAME = "personal-agent"
_TAB_GROUP_TITLE = "personal-agent"
_TAB_GROUP_COLOR = "blue"
_REF_PATTERN = re.compile(r"\[ref=[^\]]*\]")
_EXTENSION_SCHEMES = ("chrome-extension://", "extension://", "devtools://")


def _default_playwright_factory() -> Awaitable[Any]:
    async def _start() -> Any:
        from playwright.async_api import async_playwright

        return await async_playwright().start()

    return _start()


def _to_backend(
    kind: BackendErrorKind,
    message: str,
    *,
    retryable: bool = False,
    detail: dict[str, Any] | None = None,
) -> BackendError:
    return BackendError(kind, redact(message)[:800], retryable=retryable, detail=detail)


def _map_exception(exc: Exception) -> BackendError:
    """Map Playwright/async failures onto the shared backend error taxonomy."""
    name = type(exc).__name__
    message = str(exc)
    lowered = message.lower()

    if "timeout" in name.lower() or "timeout" in lowered:
        return _to_backend(BackendErrorKind.TIMEOUT, f"Chrome timed out: {message}", retryable=True)
    if (
        "targetclosed" in name.lower()
        or "target closed" in lowered
        or "has been closed" in lowered
        or "browser closed" in lowered
        or "connection closed" in lowered
    ):
        return _to_backend(
            BackendErrorKind.INVALID_STATE,
            f"the Chrome tab or connection is closed: {message}",
        )
    return _to_backend(BackendErrorKind.FAILED, f"{name}: {message}")


def _mapped_method(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Wrap a public coroutine so every failure is a ``BackendError``."""

    @functools.wraps(func)
    async def wrapper(self: BrowserController, *args: Any, **kwargs: Any) -> Any:
        try:
            return await func(self, *args, **kwargs)
        except BackendError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise _map_exception(exc) from exc

    return wrapper


class BrowserController(BrowserBackend):
    """Async facade over the user's real Chrome. Connects lazily on first use."""

    def __init__(
        self,
        settings: Settings,
        *,
        playwright_factory: PlaywrightFactory | None = None,
        chrome_probe: ChromeProbe | None = None,
        on_connected: ConnectedHook | None = None,
        profile_launcher: ProfileLauncher | None = None,
    ) -> None:
        self.settings = settings
        self.ready = False
        self.mode: ChromeMode | None = None
        self.connection_detail = "not connected"
        self._factory = playwright_factory or _default_playwright_factory
        self._chrome_probe = chrome_probe or detect_chrome
        self._on_connected = on_connected
        self._profile_launcher = profile_launcher
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._profile_override: str | None = None
        self._connected_profile: str | None = None
        self._connected_profile_name: str = ""
        self._start_lock = asyncio.Lock()
        self._closed = False

    # --- lifecycle --------------------------------------------------------
    async def start(self) -> None:
        """Connect using the configured mode, falling back as documented."""
        async with self._start_lock:
            if self.ready:
                return
            if self._closed:
                raise _to_backend(
                    BackendErrorKind.INVALID_STATE, "the browser controller has been closed"
                )
            if self._playwright is None:
                self._playwright = await self._factory()
            failures: list[str] = []
            # An explicit profile selection only makes sense through the
            # extension: CDP spans profiles and launch uses an isolated one.
            modes = [ChromeMode.EXTENSION] if self._profile_override else self._modes()
            for mode in modes:
                try:
                    await self._connect(mode)
                except BackendError as exc:
                    failures.append(f"{mode.value}: {exc}")
                    log.warning("Chrome connection via %s failed: %s", mode.value, exc)
                    continue
                except Exception as exc:
                    failures.append(f"{mode.value}: {type(exc).__name__}: {exc}")
                    log.warning("Chrome connection via %s failed", mode.value, exc_info=True)
                    continue
                self.mode = mode
                self.ready = True
                if self._page is not None:
                    try:
                        self.connection_detail = f"{mode.value}: '{await self._page.title()}'"
                    except Exception:
                        self.connection_detail = mode.value
                else:
                    self.connection_detail = mode.value
                log.info("connected to Chrome via %s", self.connection_detail)
                await self._after_connect(mode)
                return

            await self._stop_playwright()
            raise _to_backend(
                BackendErrorKind.UNAVAILABLE,
                "could not connect to real Google Chrome. " + " | ".join(failures),
                retryable=True,
            )

    async def aclose(self) -> None:
        """Disconnect without closing the user's browser (except an owned launch)."""
        if self._closed:
            return
        self._closed = True
        if self.mode is ChromeMode.LAUNCH and self._context is not None:
            try:
                await self._context.close()
            except Exception:
                log.debug("could not close the automation browser context", exc_info=True)
        await self._stop_playwright()
        self.ready = False
        self._browser = None
        self._context = None
        self._page = None
        self.connection_detail = "closed"

    async def __aenter__(self) -> BrowserController:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    # --- profiles ---------------------------------------------------------
    def profiles(self) -> list[ChromeProfile]:
        """Discovered Chrome profiles: directory, display name, extension state."""
        try:
            return list_profiles(self._chrome_info())
        except Exception:
            log.debug("could not list Chrome profiles", exc_info=True)
            return []

    @property
    def active_profile(self) -> str:
        """Directory name of the profile in use (or about to be used)."""
        if self._connected_profile is not None:
            return self._connected_profile
        return self._configured_profile()

    @property
    def active_profile_name(self) -> str:
        """Chrome's own display name for the active profile, when known."""
        return self._connected_profile_name or ""

    async def use_profile(self, profile: str) -> str:
        """Reconnect Chrome against a different profile (directory or name).

        Returns the profile directory that is now in use. Safe to call before
        the first connection: it only changes what ``start`` will connect to.
        """
        info = self._chrome_info()
        if not info.ok:
            raise _to_backend(
                BackendErrorKind.UNAVAILABLE,
                "real Google Chrome is required but was not found: " + info.detail,
            )
        try:
            directory = resolve_profile(info, profile)
        except LookupError as exc:
            raise _to_backend(BackendErrorKind.NOT_FOUND, str(exc)) from exc
        if self.ready and directory == self.active_profile:
            return directory
        names = {entry.directory: entry.name for entry in list_profiles(info)}
        await self._reset_connection()
        self._profile_override = directory
        self._connected_profile = directory
        self._connected_profile_name = names.get(directory, "")
        log.info("switching Chrome to profile '%s'", directory)
        await self.start()
        return directory

    # --- tabs -------------------------------------------------------------
    @_mapped_method
    async def list_tabs(self) -> list[BrowserTabInfo]:
        await self._ensure_started()
        pages = self._pages()
        if self._page is None and pages:
            self._page = pages[0]
        tabs: list[BrowserTabInfo] = []
        for index, page in enumerate(pages):
            title = ""
            try:
                title = await page.title()
            except Exception:
                title = ""
            tabs.append(
                BrowserTabInfo(
                    index=index,
                    url=page.url or "",
                    title=title,
                    active=page is self._page,
                )
            )
        return tabs

    @_mapped_method
    async def switch_tab(
        self,
        *,
        index: int | None = None,
        title_contains: str | None = None,
        url_contains: str | None = None,
    ) -> BrowserPageInfo:
        await self._ensure_started()
        pages = self._pages()
        if not pages:
            raise _to_backend(BackendErrorKind.NOT_FOUND, "Chrome has no shared tab to switch to")
        page = await self._select_page(pages, index, title_contains, url_contains)
        await page.bring_to_front()
        self._page = page
        await self._settle()
        return await self._page_info(page, max_chars=20_000)

    @_mapped_method
    async def close_tab(self, *, index: int | None = None) -> list[BrowserTabInfo]:
        await self._ensure_started()
        pages = self._pages()
        if len(pages) <= 1:
            raise _to_backend(
                BackendErrorKind.INVALID_STATE,
                "refusing to close the last shared tab; open another tab first",
            )
        if index is None:
            page = await self._current_page()
        else:
            if index < 0 or index >= len(pages):
                raise _to_backend(
                    BackendErrorKind.NOT_FOUND,
                    f"tab index {index} does not exist ({len(pages)} tabs, 0-based)",
                )
            page = pages[index]
        await page.close()
        if self._page is page:
            remaining = self._pages()
            self._page = remaining[0] if remaining else None
        await self._settle()
        return await self.list_tabs()

    # --- navigation -------------------------------------------------------
    @_mapped_method
    async def open(self, url: str, *, new_tab: bool = False) -> BrowserPageInfo:
        await self._ensure_started()
        if new_tab:
            context = self._require_context()
            page = await context.new_page()
            self._page = page
        else:
            page = await self._current_page()
        await page.goto(url, wait_until="domcontentloaded", timeout=self._timeout_ms)
        await self._settle()
        return await self._page_info(page, max_chars=20_000)

    @_mapped_method
    async def navigate(self, action: str, *, hard: bool = False) -> BrowserPageInfo:
        await self._ensure_started()
        page = await self._current_page()
        if action == "back":
            await page.go_back(wait_until="domcontentloaded", timeout=self._timeout_ms)
        elif action == "forward":
            await page.go_forward(wait_until="domcontentloaded", timeout=self._timeout_ms)
        elif action == "reload":
            await page.reload(wait_until="domcontentloaded", timeout=self._timeout_ms)
        else:  # pragma: no cover - the tool schema restricts values
            raise _to_backend(
                BackendErrorKind.INVALID_STATE, f"unknown navigation action '{action}'"
            )
        await self._settle()
        return await self._page_info(page, max_chars=20_000)

    @_mapped_method
    async def snapshot(self, *, max_chars: int = 20_000) -> BrowserPageInfo:
        await self._ensure_started()
        page = await self._current_page()
        return await self._page_info(page, max_chars=max_chars)

    # --- interaction ------------------------------------------------------
    @_mapped_method
    async def click(
        self, *, target: str, target_kind: str = "text", button: MouseButton = "left"
    ) -> ActionOutcome:
        await self._ensure_started()
        page = await self._current_page()
        locator = locator_for(page, target, target_kind).first
        count = await locator.count()
        if count == 0:
            raise _to_backend(
                BackendErrorKind.NOT_FOUND,
                f"no element matched {target_kind}='{target}'; take a fresh snapshot",
                detail={"target": target, "target_kind": target_kind},
            )
        await locator.scroll_into_view_if_needed(timeout=self._timeout_ms)
        await locator.click(button=button, timeout=self._timeout_ms)
        await self._settle()
        return ActionOutcome(
            detail=f"clicked {target_kind}='{target}'",
            data={"target": target, "target_kind": target_kind, "button": button},
        )

    @_mapped_method
    async def type_text(
        self, *, text: str, target: str | None = None, submit: bool = False
    ) -> ActionOutcome:
        await self._ensure_started()
        page = await self._current_page()
        if target:
            locator = locator_for(page, target, "text").first
            if await locator.count() == 0:
                raise _to_backend(
                    BackendErrorKind.NOT_FOUND,
                    f"no element with text '{target}' to type into",
                )
            try:
                await locator.fill(text, timeout=self._timeout_ms)
            except Exception:
                await locator.click(timeout=self._timeout_ms)
                await page.keyboard.type(text)
        else:
            await page.keyboard.type(text)
        if submit:
            await page.keyboard.press("Enter")
        await self._settle()
        return ActionOutcome(
            detail=f"typed {len(text)} characters" + (" and pressed Enter" if submit else ""),
            data={"chars": len(text), "submit": submit, "target": target},
        )

    @_mapped_method
    async def press_key(self, *, key: str) -> ActionOutcome:
        await self._ensure_started()
        page = await self._current_page()
        await page.keyboard.press(key)
        await self._settle()
        return ActionOutcome(detail=f"pressed {key}", data={"key": key})

    @_mapped_method
    async def scroll(self, *, direction: Direction = "down", amount: int = 3) -> ActionOutcome:
        await self._ensure_started()
        page = await self._current_page()
        step = max(1, abs(amount)) * 120
        delta = {
            "down": (0, step),
            "up": (0, -step),
            "right": (step, 0),
            "left": (-step, 0),
        }.get(direction)
        if delta is None:  # pragma: no cover - schema restricts values
            raise _to_backend(
                BackendErrorKind.INVALID_STATE, f"unknown scroll direction '{direction}'"
            )
        await page.mouse.wheel(delta[0], delta[1])
        await self._settle()
        return ActionOutcome(detail=f"scrolled {direction} x{amount}")

    @_mapped_method
    async def screenshot(self) -> ScreenCapture:
        await self._ensure_started()
        page = await self._current_page()
        payload = await page.screenshot(
            type="jpeg", quality=self.settings.screenshot_jpeg_quality, scale="css"
        )
        return capture_from_jpeg(payload, self.settings, prefix="browser")

    @_mapped_method
    async def eval_js(self, script: str) -> Any:
        await self._ensure_started()
        if not self.settings.browser_allow_js_eval:
            raise _to_backend(
                BackendErrorKind.UNSUPPORTED,
                "JavaScript evaluation is disabled; set BROWSER_ALLOW_JS_EVAL=true to allow it",
            )
        page = await self._current_page()
        return await page.evaluate(script)

    # --- connection strategies -------------------------------------------
    def _modes(self) -> list[ChromeMode]:
        canonical = [ChromeMode.EXTENSION, ChromeMode.CDP, ChromeMode.LAUNCH]
        configured = self.settings.chrome_connection_mode
        return [configured] + [mode for mode in canonical if mode is not configured]

    async def _connect(self, mode: ChromeMode) -> None:
        if mode is ChromeMode.EXTENSION:
            await self._connect_extension()
        elif mode is ChromeMode.CDP:
            await self._connect_cdp()
        else:
            await self._launch_chrome()

    def _chrome_info(self) -> ChromeInfo:
        try:
            return self._chrome_probe(
                explicit_path=self.settings.chrome_executable_path,
                user_data_dir=self.settings.chrome_user_data_dir,
            )
        except TypeError:  # pragma: no cover - probes without kwargs
            return self._chrome_probe()

    def _artifacts_dir(self) -> Path:
        path = self.settings.data_dir / "playwright"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _configured_profile(self) -> str:
        configured = self._profile_override or self.settings.chrome_profile_dir
        return (configured or "Default").strip() or "Default"

    def _extension_endpoint(self, info: ChromeInfo, profile: str) -> str:
        endpoint = f"extension://chrome/{quote(profile, safe='')}"
        params: dict[str, str] = {}
        user_data_dir = info.user_data_dir or self.settings.chrome_user_data_dir
        executable = info.executable or self.settings.chrome_executable_path
        if user_data_dir:
            params["userDataDir"] = str(user_data_dir)
            # Playwright resolves the default profile directory from its own
            # channel defaults. When we point it at an explicit user data dir,
            # also pin the executable so both belong to the same installation.
            if executable:
                params["executablePath"] = str(executable)
        if params:
            endpoint += "?" + urlencode(params, quote_via=quote, safe="")
        return endpoint

    @staticmethod
    def _extension_state(info: ChromeInfo, profile: str) -> str:
        probe = getattr(info, "extension_state", None)
        if callable(probe):
            return str(probe(profile))
        installed = getattr(info, "extension_installed", None)
        if callable(installed):
            return "enabled" if installed(profile) else "missing"
        return "unknown"

    @staticmethod
    def _extension_problem(state: str, profile: str, *, available: list[str] | None = None) -> str:
        if state == "disabled":
            return (
                f"the Playwright Extension is installed but disabled in Chrome profile "
                f"'{profile}'. Open chrome://extensions in that profile, enable it, then retry."
            )
        discovered = f" Chrome profiles found: {', '.join(available)}." if available else ""
        return (
            f"the Playwright Extension ({CHROME_EXTENSION_ID}) is not installed in Chrome "
            f"profile '{profile}', so Chrome blocks the connect page. Install it from the Chrome "
            f"Web Store while that profile is active, then retry.{discovered} "
            f"'computer-use-agent doctor' lists profiles and extension status."
        )

    def _extension_headers(self) -> dict[str, str]:
        headers = {
            "x-playwright-extension-client-name": _CLIENT_NAME,
            "x-playwright-extension-tab-group-title": _TAB_GROUP_TITLE,
            "x-playwright-extension-tab-group-color": _TAB_GROUP_COLOR,
            "x-playwright-extension-background": "false",
            # Never take the user's tabs down when the agent disconnects.
            "x-playwright-extension-close-tabs-on-disconnect": "false",
        }
        token = self.settings.extension_token
        if token:
            headers["x-playwright-extension-token"] = token
        return headers

    async def _connect_extension(self) -> None:
        info = self._chrome_info()
        if not info.ok:
            raise _to_backend(
                BackendErrorKind.UNAVAILABLE,
                "real Google Chrome is required but was not found: " + info.detail,
            )
        wanted = self._configured_profile()
        try:
            profile = resolve_profile(info, wanted)
        except LookupError:
            # Probes without a real user-data dir cannot resolve display names;
            # keep the configured directory and let the extension check explain.
            profile = wanted
        names = {entry.directory: entry.name for entry in list_profiles(info)}
        state = self._extension_state(info, profile)
        if state in {"missing", "disabled"}:
            raise _to_backend(
                BackendErrorKind.UNAVAILABLE,
                self._extension_problem(state, profile, available=info.profiles),
                detail={"profile": profile, "extension_state": state},
            )
        if state != "enabled":  # pragma: no cover - probes without the new API
            log.warning("could not verify the Playwright Extension in profile '%s'", profile)
        self._connected_profile = profile
        self._connected_profile_name = names.get(profile, "")
        await self._prepare_profile(profile)
        endpoint = self._extension_endpoint(info, profile)
        log.info("connecting to Chrome profile '%s' via the Playwright Extension", profile)
        browser = await self._playwright.chromium.connect_over_cdp(
            endpoint,
            headers=self._extension_headers(),
            artifacts_dir=str(self._artifacts_dir()),
            is_local=True,
            no_defaults=True,
            timeout=self._connect_timeout_ms,
        )
        self._attach_browser(browser)

    async def _connect_cdp(self) -> None:
        log.info("connecting to Chrome at %s", self.settings.chrome_cdp_url)
        self._connected_profile = "cdp (all profiles)"
        self._connected_profile_name = ""
        browser = await self._playwright.chromium.connect_over_cdp(
            self.settings.chrome_cdp_url,
            artifacts_dir=str(self._artifacts_dir()),
            is_local=True,
            no_defaults=True,
            timeout=self._connect_timeout_ms,
        )
        self._attach_browser(browser)

    async def _launch_chrome(self) -> None:
        info = self._chrome_info()
        if info.executable is None:
            raise _to_backend(
                BackendErrorKind.UNAVAILABLE,
                "cannot launch Chrome: the real chrome.exe was not found. "
                "Set CHROME_EXECUTABLE_PATH.",
            )
        profile_dir = self.settings.chrome_automation_profile_dir
        profile_dir.mkdir(parents=True, exist_ok=True)
        log.warning(
            "launching a dedicated automation Chrome profile at %s (no personal sessions)",
            profile_dir,
        )
        context = await self._playwright.chromium.launch_persistent_context(
            str(profile_dir),
            executable_path=str(info.executable),
            headless=False,
            no_viewport=True,
            artifacts_dir=str(self._artifacts_dir()),
        )
        self._browser = None
        self._context = context
        self._page = None
        self._connected_profile = "automation"
        self._connected_profile_name = str(profile_dir)

    def _attach_browser(self, browser: Any) -> None:
        contexts = list(getattr(browser, "contexts", []) or [])
        if not contexts:
            raise _to_backend(
                BackendErrorKind.UNAVAILABLE,
                "connected to Chrome but no browser context was shared; "
                "pick at least one tab on the extension connect page",
            )
        self._browser = browser
        self._context = contexts[0]
        self._page = None

    # --- runtime helpers --------------------------------------------------
    async def _ensure_started(self) -> None:
        if not self.ready:
            await self.start()

    def _require_context(self) -> Any:
        if self._context is None:
            raise _to_backend(
                BackendErrorKind.UNAVAILABLE, "no Chrome browser context is connected"
            )
        return self._context

    def _pages(self) -> list[Any]:
        pages: list[Any] = []
        seen: set[int] = set()
        contexts: list[Any] = []
        if self._context is not None:
            contexts.append(self._context)
        if self._browser is not None:
            for context in getattr(self._browser, "contexts", []) or []:
                if context is not self._context:
                    contexts.append(context)
        for context in contexts:
            for page in getattr(context, "pages", []) or []:
                if id(page) in seen:
                    continue
                seen.add(id(page))
                if self._is_extension_page(page):
                    continue
                pages.append(page)
        return pages

    @staticmethod
    def _is_extension_page(page: Any) -> bool:
        url = (getattr(page, "url", "") or "").lower()
        return url.startswith(_EXTENSION_SCHEMES)

    async def _current_page(self) -> Any:
        pages = self._pages()
        if self._page is not None and self._page in pages:
            return self._page
        if pages:
            self._page = pages[0]
            return self._page
        context = self._require_context()
        page = await context.new_page()
        self._page = page
        return page

    async def _select_page(
        self,
        pages: list[Any],
        index: int | None,
        title_contains: str | None,
        url_contains: str | None,
    ) -> Any:
        if index is not None:
            if index < 0 or index >= len(pages):
                raise _to_backend(
                    BackendErrorKind.NOT_FOUND,
                    f"tab index {index} does not exist ({len(pages)} tabs, 0-based)",
                )
            return pages[index]
        needle = (title_contains or url_contains or "").strip().casefold()
        if not needle:
            raise _to_backend(
                BackendErrorKind.INVALID_STATE,
                "provide an index, a title substring or a URL substring",
            )
        for page in pages:
            value = page.url or ""
            if title_contains:
                try:
                    value = await page.title()
                except Exception:
                    continue
            if needle in (value or "").casefold():
                return page
        raise _to_backend(
            BackendErrorKind.NOT_FOUND,
            f"no tab matched '{title_contains or url_contains}'",
        )

    async def _page_info(self, page: Any, *, max_chars: int) -> BrowserPageInfo:
        aria = ""
        try:
            snapshot = await page.aria_snapshot(mode="ai")
            aria = snapshot or ""
        except Exception:
            log.debug("aria snapshot failed; falling back to page text", exc_info=True)
            try:
                aria = await page.inner_text("body")
            except Exception:
                aria = ""
        element_count = len(_REF_PATTERN.findall(aria))
        truncated = len(aria) > max_chars
        title = ""
        try:
            title = await page.title()
        except Exception:
            title = ""
        return BrowserPageInfo(
            url=getattr(page, "url", "") or "",
            title=title,
            tab_index=self._index_of(page),
            aria=aria[:max_chars] + ("\n… (truncated)" if truncated else ""),
            truncated=truncated,
            element_count=element_count,
            profile=self.active_profile,
            profile_name=self.active_profile_name,
        )

    def _index_of(self, page: Any) -> int | None:
        pages = self._pages()
        try:
            return pages.index(page)
        except ValueError:
            return None

    async def _settle(self) -> None:
        if BROWSER_SETTLE_MS > 0:
            await asyncio.sleep(BROWSER_SETTLE_MS / 1000)

    async def _after_connect(self, mode: ChromeMode) -> None:
        """Optional housekeeping after a successful connection (e.g. window placement)."""
        if self._on_connected is None:
            return
        try:
            await self._on_connected(mode)
        except Exception:
            log.warning("post-connect window placement failed", exc_info=True)

    async def _prepare_profile(self, profile: str) -> None:
        """Open a Chrome window for this profile through Windows before Playwright.

        The launcher is supplied by the runtime and starts the real chrome.exe
        with ``--profile-directory`` (and brings the window to the active
        virtual desktop). It is best-effort: if it fails, Playwright may still
        be able to reach the profile, so the connection attempt continues.
        """
        if self._profile_launcher is None:
            return
        try:
            note = await self._profile_launcher(profile)
        except Exception:
            log.warning(
                "could not open a Chrome window for profile '%s' through Windows; "
                "letting Playwright try",
                profile,
                exc_info=True,
            )
            return
        if note:
            log.info("%s", note)

    async def _reset_connection(self) -> None:
        """Drop the Playwright connection so the next start connects afresh."""
        await self._stop_playwright()
        self.ready = False
        self.mode = None
        self._browser = None
        self._context = None
        self._page = None
        self.connection_detail = "not connected"
        self._connected_profile = None
        self._connected_profile_name = ""

    async def _stop_playwright(self) -> None:
        playwright, self._playwright = self._playwright, None
        if playwright is None:
            return
        try:
            await playwright.stop()
        except Exception:
            log.debug("stopping Playwright failed", exc_info=True)

    # --- derived properties ----------------------------------------------
    @property
    def _timeout_ms(self) -> float:
        return max(1.0, self.settings.tool_timeout_s) * 1000

    @property
    def _connect_timeout_ms(self) -> float:
        return max(1.0, self.settings.chrome_connect_timeout_s) * 1000

    @property
    def vision_enabled(self) -> bool:
        return self.settings.vision_mode is not VisionMode.OFF


__all__ = ["BrowserController", "ChromeProbe", "PlaywrightFactory", "ProfileLauncher"]
