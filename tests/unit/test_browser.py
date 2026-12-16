"""Browser controller tests against fake Playwright objects (no Chrome needed)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from PIL import Image

from computer.browser.controller import BrowserController
from computer.chrome_detect import ChromeInfo
from computer.types import BackendError, BackendErrorKind, BrowserTabInfo
from config.settings import ChromeMode
from tests.conftest import make_settings

# ---------------------------------------------------------------------------
# Fake Playwright surface
# ---------------------------------------------------------------------------


class PlaywrightTimeoutError(Exception):
    """Mirrors Playwright's exception class name for error mapping."""


class FakeLocator:
    def __init__(self, page: FakePage, kind: str, target: str) -> None:
        self.page = page
        self.kind = kind
        self.target = target
        self.first = self

    async def count(self) -> int:
        return 0 if self.target in self.page.missing else 1

    async def scroll_into_view_if_needed(self, timeout: float | None = None) -> None:
        self.page.scrolled.append(self.target)

    async def click(self, *, button: str = "left", timeout: float | None = None) -> None:
        if self.page.click_error is not None:
            raise self.page.click_error
        self.page.clicks.append((self.kind, self.target, button))

    async def fill(self, text: str, *, timeout: float | None = None) -> None:
        if self.page.fill_raises:
            raise RuntimeError("element is not an editable input")
        self.page.filled.append((self.target, text))


class FakeKeyboard:
    def __init__(self) -> None:
        self.typed: list[str] = []
        self.keys: list[str] = []

    async def type(self, text: str) -> None:
        self.typed.append(text)

    async def press(self, key: str) -> None:
        self.keys.append(key)


class FakeMouse:
    def __init__(self) -> None:
        self.wheels: list[tuple[int, int]] = []

    async def wheel(self, dx: int, dy: int) -> None:
        self.wheels.append((dx, dy))


class FakePage:
    def __init__(
        self,
        *,
        url: str = "https://example.com/",
        title: str = "Example",
        context: FakeContext | None = None,
    ) -> None:
        self.url = url
        self._title = title
        self.context = context
        self.missing: set[str] = set()
        self.clicks: list[tuple[str, str, str]] = []
        self.filled: list[tuple[str, str]] = []
        self.scrolled: list[str] = []
        self.goto_calls: list[tuple[str, dict[str, Any]]] = []
        self.evaluate_calls: list[str] = []
        self.fill_raises = False
        self.click_error: Exception | None = None
        self.snapshot = '- heading "Example" [ref=e1]\n- button "Sign in" [ref=e2]'
        self.snapshot_error: Exception | None = None
        self.inner_text_value = "visible page text"
        self.evaluate_result: Any = {"answer": 42}
        self.brought_to_front = 0
        self.closed = False
        self.keyboard = FakeKeyboard()
        self.mouse = FakeMouse()

    async def title(self) -> str:
        return self._title

    # Locator factories ---------------------------------------------------
    def get_by_text(self, text: str, *, exact: bool = False) -> FakeLocator:
        return FakeLocator(self, "text", text)

    def get_by_role(self, role: str, *, name: str | None = None) -> FakeLocator:
        target = f"{role}:{name}" if name else role
        return FakeLocator(self, "role", target)

    def get_by_label(self, text: str) -> FakeLocator:
        return FakeLocator(self, "label", text)

    def get_by_placeholder(self, text: str) -> FakeLocator:
        return FakeLocator(self, "placeholder", text)

    def get_by_test_id(self, value: str) -> FakeLocator:
        return FakeLocator(self, "test_id", value)

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(self, "css", selector)

    # Page operations -----------------------------------------------------
    async def aria_snapshot(self, *, mode: str | None = None) -> str:
        if self.snapshot_error is not None:
            raise self.snapshot_error
        return self.snapshot

    async def inner_text(self, selector: str) -> str:
        return self.inner_text_value

    async def goto(
        self, url: str, *, wait_until: str | None = None, timeout: float | None = None
    ) -> None:
        self.url = url
        self.goto_calls.append((url, {"wait_until": wait_until, "timeout": timeout}))

    async def go_back(self, *, wait_until: str | None = None, timeout: float | None = None) -> None:
        self.url = "https://example.com/previous"

    async def go_forward(
        self, *, wait_until: str | None = None, timeout: float | None = None
    ) -> None:
        self.url = "https://example.com/next"

    async def reload(self, *, wait_until: str | None = None, timeout: float | None = None) -> None:
        self.url = self.url + "?reloaded"

    async def bring_to_front(self) -> None:
        self.brought_to_front += 1

    async def close(self) -> None:
        self.closed = True
        if self.context is not None and self in self.context.pages:
            self.context.pages.remove(self)

    async def screenshot(
        self, *, type: str = "png", quality: int | None = None, scale: str = "css"
    ) -> bytes:
        return make_jpeg()

    async def evaluate(self, script: str) -> Any:
        self.evaluate_calls.append(script)
        return self.evaluate_result


class FakeContext:
    def __init__(self, pages: list[FakePage]) -> None:
        self.pages = pages
        self.closed = False
        for page in pages:
            page.context = self

    async def new_page(self) -> FakePage:
        page = FakePage(url="about:blank", title="New Tab", context=self)
        self.pages.append(page)
        return page

    async def close(self) -> None:
        self.closed = True


class FakeBrowser:
    def __init__(self, contexts: list[FakeContext]) -> None:
        self.contexts = contexts
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class FakeChromium:
    def __init__(
        self,
        *,
        browser: FakeBrowser | None = None,
        context: FakeContext | None = None,
        connect_errors: list[Exception] | None = None,
        launch_error: Exception | None = None,
    ) -> None:
        self.browser = browser
        self.context = context
        self.connect_errors = list(connect_errors or [])
        self.launch_error = launch_error
        self.connect_calls: list[dict[str, Any]] = []
        self.launch_calls: list[dict[str, Any]] = []

    async def connect_over_cdp(self, endpoint: str, **kwargs: Any) -> FakeBrowser:
        self.connect_calls.append({"endpoint": endpoint, **kwargs})
        if self.connect_errors:
            raise self.connect_errors.pop(0)
        assert self.browser is not None
        return self.browser

    async def launch_persistent_context(self, user_data_dir: str, **kwargs: Any) -> FakeContext:
        self.launch_calls.append({"user_data_dir": user_data_dir, **kwargs})
        if self.launch_error is not None:
            raise self.launch_error
        assert self.context is not None
        return self.context


class FakePlaywright:
    def __init__(self, chromium: FakeChromium) -> None:
        self.chromium = chromium
        self.stopped = False

    async def stop(self) -> None:
        self.stopped = True


def make_jpeg() -> bytes:
    image = Image.new("RGB", (120, 60), "white")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


class FakeChromeInfo(ChromeInfo):
    """ChromeInfo with a scriptable extension probe (no real file system)."""

    def __init__(
        self,
        extension_state: str = "enabled",
        *,
        states: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.fake_extension_state = extension_state
        self.fake_states = dict(states or {})

    def extension_state(self, profile: str = "Default") -> str:
        return self.fake_states.get(profile, self.fake_extension_state)

    def extension_installed(self, profile: str = "Default") -> bool:
        return self.extension_state(profile) != "missing"


def chrome_info(*, ok: bool = True, extension_state: str = "enabled") -> FakeChromeInfo:
    return FakeChromeInfo(
        extension_state=extension_state,
        ok=ok,
        detail="fake Chrome" if ok else "chrome.exe not found",
        executable=Path("C:/Program Files/Google/Chrome/Application/chrome.exe") if ok else None,
        user_data_dir=(Path("C:/Users/test/AppData/Local/Google/Chrome/User Data") if ok else None),
        profiles=["Default", "Profile 1"] if ok else [],
        running=True,
        version="158.0.0.0" if ok else None,
    )


def factory_for(playwright: FakePlaywright):
    async def _factory() -> FakePlaywright:
        return playwright

    return _factory


def build(
    tmp_path: Path,
    chromium: FakeChromium,
    *,
    info: ChromeInfo | None = None,
    extension_state: str = "enabled",
    **overrides: Any,
) -> tuple[BrowserController, FakePlaywright]:
    settings = make_settings(tmp_path, **overrides)
    playwright = FakePlaywright(chromium)
    controller = BrowserController(
        settings,
        playwright_factory=factory_for(playwright),
        chrome_probe=lambda **_: info or chrome_info(extension_state=extension_state),
    )
    return controller, playwright


def page_with_extension_tab() -> tuple[FakeContext, FakePage, FakePage]:
    connect = FakePage(url="chrome-extension://mmlmfjhmonkocbjadbfplnigmagldckm/connect.html")
    first = FakePage(url="https://mail.example/", title="Inbox - Mail")
    second = FakePage(url="https://docs.example/", title="Docs")
    return FakeContext([connect, first, second]), first, second


# ---------------------------------------------------------------------------
# Connection strategies
# ---------------------------------------------------------------------------


async def test_extension_connection_uses_profile_token_and_safe_options(tmp_path):
    context, first, _ = page_with_extension_tab()
    browser = FakeBrowser([context])
    chromium = FakeChromium(browser=browser)
    controller, playwright = build(
        tmp_path,
        chromium,
        chrome_profile_dir="Profile 1",
        playwright_extension_token="extension-secret-token",
    )

    tabs = await controller.list_tabs()

    assert controller.mode is ChromeMode.EXTENSION
    assert controller.ready
    assert [tab.index for tab in tabs] == [0, 1]
    assert [tab.title for tab in tabs] == ["Inbox - Mail", "Docs"]
    assert tabs[0].active
    assert first.url == "https://mail.example/"

    call = chromium.connect_calls[0]
    parsed = urlparse(call["endpoint"])
    assert parsed.scheme == "extension"
    assert parsed.path.lstrip("/") == "Profile%201"
    query = parse_qs(parsed.query)
    assert query["executablePath"][0].endswith("chrome.exe")
    assert "User Data" in query["userDataDir"][0]
    assert call["no_defaults"] is True
    assert call["is_local"] is True
    assert call["timeout"] == pytest.approx(120_000)

    headers = call["headers"]
    assert headers["x-playwright-extension-token"] == "extension-secret-token"
    assert headers["x-playwright-extension-client-name"] == "personal-agent"
    assert headers["x-playwright-extension-tab-group-title"] == "personal-agent"
    assert headers["x-playwright-extension-tab-group-color"] == "blue"
    assert headers["x-playwright-extension-background"] == "false"
    assert headers["x-playwright-extension-close-tabs-on-disconnect"] == "false"
    assert "chrome-extension" not in str([tab.url for tab in tabs])

    await controller.aclose()
    assert playwright.stopped
    assert browser.closed is False
    assert context.closed is False


async def test_extension_headers_omit_token_when_not_configured(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    controller, _ = build(tmp_path, chromium)
    await controller.start()
    assert "x-playwright-extension-token" not in chromium.connect_calls[0]["headers"]
    await controller.aclose()


async def test_extension_endpoint_relies_on_playwright_defaults_without_user_data_dir(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    info = chrome_info()
    info.user_data_dir = None
    controller, _ = build(tmp_path, chromium, info=info)

    await controller.start()

    endpoint = chromium.connect_calls[0]["endpoint"]
    assert "?" not in endpoint
    assert "executablePath" not in endpoint
    await controller.aclose()


async def test_extension_without_chrome_falls_back_to_cdp(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(
        browser=FakeBrowser([context]), connect_errors=[RuntimeError("no chrome")]
    )
    controller, _ = build(tmp_path, chromium)

    await controller.start()

    assert controller.mode is ChromeMode.CDP
    assert len(chromium.connect_calls) == 2
    assert chromium.connect_calls[0]["endpoint"].startswith("extension://chrome/Default")
    assert chromium.connect_calls[1]["endpoint"] == "http://127.0.0.1:9222"
    await controller.aclose()


async def test_all_strategies_failing_reports_each_one(tmp_path):
    chromium = FakeChromium(
        connect_errors=[RuntimeError("no extension"), RuntimeError("no cdp")],
        launch_error=RuntimeError("cannot launch"),
    )
    controller, playwright = build(tmp_path, chromium)

    with pytest.raises(BackendError) as excinfo:
        await controller.start()

    assert excinfo.value.kind is BackendErrorKind.UNAVAILABLE
    message = str(excinfo.value)
    assert "extension" in message and "cdp" in message and "launch" in message
    assert playwright.stopped


async def test_missing_extension_fails_fast_without_opening_the_connect_page(tmp_path):
    chromium = FakeChromium(
        connect_errors=[RuntimeError("no cdp")],
        launch_error=RuntimeError("cannot launch"),
    )
    controller, _ = build(tmp_path, chromium, extension_state="missing")

    with pytest.raises(BackendError) as excinfo:
        await controller.start()

    message = str(excinfo.value)
    assert "not installed" in message
    assert "mmlmfjhmonkocbjadbfplnigmagldckm" in message
    assert all("extension://" not in call["endpoint"] for call in chromium.connect_calls)


async def test_disabled_extension_reports_how_to_enable_it(tmp_path):
    chromium = FakeChromium(
        connect_errors=[RuntimeError("no cdp")],
        launch_error=RuntimeError("cannot launch"),
    )
    controller, _ = build(tmp_path, chromium, extension_state="disabled")

    with pytest.raises(BackendError) as excinfo:
        await controller.start()

    message = str(excinfo.value)
    assert "disabled" in message
    assert "chrome://extensions" in message


async def test_launch_mode_uses_real_chrome_and_owns_the_context(tmp_path):
    launched = FakeContext([FakePage(url="about:blank", title="New Tab")])
    chromium = FakeChromium(context=launched)
    controller, playwright = build(
        tmp_path,
        chromium,
        chrome_connection_mode=ChromeMode.LAUNCH,
        chrome_automation_profile_dir=tmp_path / "automation-profile",
    )

    await controller.start()

    assert controller.mode is ChromeMode.LAUNCH
    call = chromium.launch_calls[0]
    assert call["user_data_dir"] == str(tmp_path / "automation-profile")
    assert call["executable_path"].endswith("chrome.exe")
    assert call["headless"] is False
    assert chromium.connect_calls == []

    await controller.aclose()
    assert launched.closed is True
    assert playwright.stopped


async def test_startup_waits_for_the_user_to_approve_tabs(tmp_path):
    """The connect call itself blocks; no page is required until the first action."""
    empty_context = FakeContext([])
    chromium = FakeChromium(browser=FakeBrowser([empty_context]))
    controller, _ = build(tmp_path, chromium)

    await controller.start()
    assert controller.mode is ChromeMode.EXTENSION
    tabs = await controller.list_tabs()
    assert tabs == []
    await controller.aclose()


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------


async def test_switch_and_close_tabs(tmp_path):
    context, first, second = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()

    switched = await controller.switch_tab(index=1)
    assert switched.url == "https://docs.example/"
    assert second.brought_to_front == 1

    switched = await controller.switch_tab(title_contains="mail")
    assert switched.url == "https://mail.example/"
    assert first.brought_to_front == 1

    switched = await controller.switch_tab(url_contains="docs.example")
    assert switched.url == "https://docs.example/"

    remaining = await controller.close_tab(index=0)
    assert [tab.title for tab in remaining] == ["Docs"]
    assert first.closed is True

    with pytest.raises(BackendError) as excinfo:
        await controller.close_tab()
    assert excinfo.value.kind is BackendErrorKind.INVALID_STATE
    await controller.aclose()


async def test_switch_tab_rejects_unknown_title(tmp_path):
    context, _, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()
    with pytest.raises(BackendError) as excinfo:
        await controller.switch_tab(title_contains="missing")
    assert excinfo.value.kind is BackendErrorKind.NOT_FOUND
    await controller.aclose()


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


async def test_snapshot_counts_refs_and_truncates(tmp_path):
    context, _, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()

    page = await controller.snapshot(max_chars=10)

    assert page.url == "https://mail.example/"
    assert page.title == "Inbox - Mail"
    assert page.truncated is True
    assert page.aria.endswith("… (truncated)")
    assert page.element_count == 2
    assert page.tab_index == 0
    await controller.aclose()


async def test_snapshot_falls_back_to_visible_text(tmp_path):
    context, first, _ = page_with_extension_tab()
    first.snapshot_error = RuntimeError("aria snapshot unsupported")
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()
    page = await controller.snapshot()
    assert page.aria == "visible page text"
    assert page.element_count == 0
    await controller.aclose()


# ---------------------------------------------------------------------------
# Interaction
# ---------------------------------------------------------------------------


async def test_click_by_ref_uses_the_aria_ref_selector(tmp_path):
    context, first, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()

    outcome = await controller.click(target="e2", target_kind="ref")

    assert outcome.ok
    assert first.clicks == [("css", "aria-ref=e2", "left")]
    assert first.scrolled == ["aria-ref=e2"]
    await controller.aclose()


async def test_click_resolves_text_role_label_css(tmp_path):
    context, first, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()

    await controller.click(target="Sign in", target_kind="text")
    await controller.click(target="button:Sign in", target_kind="role")
    await controller.click(target="Email", target_kind="label")
    await controller.click(target="#submit", target_kind="css")

    assert [kind for kind, _, _ in first.clicks] == ["text", "role", "label", "css"]
    assert [target for _, target, _ in first.clicks] == [
        "Sign in",
        "button:Sign in",
        "Email",
        "#submit",
    ]
    await controller.aclose()


async def test_click_missing_element_is_not_found(tmp_path):
    context, first, _ = page_with_extension_tab()
    first.missing = {"Ghost"}
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()
    with pytest.raises(BackendError) as excinfo:
        await controller.click(target="Ghost", target_kind="text")
    assert excinfo.value.kind is BackendErrorKind.NOT_FOUND
    assert first.clicks == []
    await controller.aclose()


async def test_click_timeout_is_mapped(tmp_path):
    context, first, _ = page_with_extension_tab()
    first.click_error = PlaywrightTimeoutError("locator.click: Timeout 20000ms exceeded")
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()
    with pytest.raises(BackendError) as excinfo:
        await controller.click(target="Sign in", target_kind="text")
    assert excinfo.value.kind is BackendErrorKind.TIMEOUT
    assert excinfo.value.retryable is True
    await controller.aclose()


async def test_type_into_focused_element_and_submit(tmp_path):
    context, first, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()

    await controller.type_text(text="hello", submit=True)

    assert first.keyboard.typed == ["hello"]
    assert first.keyboard.keys == ["Enter"]
    await controller.aclose()


async def test_type_into_target_uses_fill_then_falls_back_to_keystrokes(tmp_path):
    context, first, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()

    await controller.type_text(text="a@b.test", target="Email")
    assert first.filled == [("Email", "a@b.test")]

    first.fill_raises = True
    await controller.type_text(text="fallback text", target="Search")
    assert first.keyboard.typed[-1] == "fallback text"
    assert ("text", "Search", "left") in first.clicks
    await controller.aclose()


async def test_press_key_scroll_and_navigate(tmp_path):
    context, first, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()

    await controller.press_key(key="Control+L")
    assert first.keyboard.keys == ["Control+L"]

    await controller.scroll(direction="down", amount=2)
    await controller.scroll(direction="left", amount=1)
    assert first.mouse.wheels == [(0, 240), (-120, 0)]

    page = await controller.navigate("reload", hard=True)
    assert page.url.endswith("?reloaded")
    await controller.aclose()


async def test_open_in_current_tab_and_new_tab(tmp_path):
    context, first, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()

    opened = await controller.open("https://example.org")
    assert opened.url == "https://example.org"
    assert first.goto_calls[0][0] == "https://example.org"
    assert len(context.pages) == 3

    opened = await controller.open("https://example.net", new_tab=True)
    assert opened.url == "https://example.net"
    assert len(context.pages) == 4
    assert opened.tab_index == 2
    await controller.aclose()


async def test_screenshot_is_downscaled_and_saved(tmp_path):
    context, _, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()

    capture = await controller.screenshot()

    assert capture.base64_jpeg
    assert capture.path is not None and capture.path.exists()
    assert capture.width <= 1280
    assert capture.bytes > 0
    await controller.aclose()


# ---------------------------------------------------------------------------
# JS gating
# ---------------------------------------------------------------------------


async def test_eval_js_is_blocked_by_default(tmp_path):
    context, first, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()
    with pytest.raises(BackendError) as excinfo:
        await controller.eval_js("document.title")
    assert excinfo.value.kind is BackendErrorKind.UNSUPPORTED
    assert first.evaluate_calls == []
    await controller.aclose()


async def test_eval_js_runs_when_explicitly_enabled(tmp_path):
    context, first, _ = page_with_extension_tab()
    controller, _ = build(
        tmp_path, FakeChromium(browser=FakeBrowser([context])), browser_allow_js_eval=True
    )
    await controller.start()
    result = await controller.eval_js("document.title")
    assert result == {"answer": 42}
    assert first.evaluate_calls == ["document.title"]
    await controller.aclose()


# ---------------------------------------------------------------------------
# Idempotence / lifecycle
# ---------------------------------------------------------------------------


async def test_start_connects_only_once(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    controller, _ = build(tmp_path, chromium)
    await controller.start()
    await controller.start()
    assert len(chromium.connect_calls) == 1
    await controller.aclose()


async def test_use_after_close_is_rejected(tmp_path):
    context, _, _ = page_with_extension_tab()
    controller, _ = build(tmp_path, FakeChromium(browser=FakeBrowser([context])))
    await controller.start()
    await controller.aclose()
    with pytest.raises(BackendError) as excinfo:
        await controller.snapshot()
    assert excinfo.value.kind is BackendErrorKind.INVALID_STATE


# ---------------------------------------------------------------------------
# Profile selection
# ---------------------------------------------------------------------------


def profile_info(tmp_path: Path) -> FakeChromeInfo:
    data = tmp_path / "chrome-data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "Local State").write_text(
        json.dumps(
            {
                "profile": {
                    "info_cache": {
                        "Default": {"name": "Person 1"},
                        "Profile 3": {"name": "iitj.ac.in"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return FakeChromeInfo(
        ok=True,
        detail="fake Chrome",
        executable=Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
        user_data_dir=data,
        profiles=["Default", "Profile 3"],
        running=True,
        states={"Default": "enabled", "Profile 3": "enabled"},
    )


async def test_use_profile_reconnects_to_a_display_name(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    controller, playwright = build(tmp_path, chromium, info=profile_info(tmp_path))

    await controller.start()
    assert controller.active_profile == "Default"
    assert controller.active_profile_name == "Person 1"

    directory = await controller.use_profile("iitj.ac.in")

    assert directory == "Profile 3"
    assert controller.active_profile == "Profile 3"
    assert controller.active_profile_name == "iitj.ac.in"
    assert playwright.stopped is True
    endpoints = [call["endpoint"] for call in chromium.connect_calls]
    assert len(endpoints) == 2
    assert "Default" in endpoints[0]
    assert "Profile%203" in endpoints[1]


async def test_configured_profile_accepts_chromes_display_name(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    controller, _ = build(
        tmp_path,
        chromium,
        info=profile_info(tmp_path),
        chrome_profile_dir="iitj.ac.in",
    )

    await controller.start()

    assert controller.active_profile == "Profile 3"
    assert "Profile%203" in chromium.connect_calls[0]["endpoint"]


async def test_use_profile_is_a_no_op_for_the_active_profile(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    controller, playwright = build(tmp_path, chromium, info=profile_info(tmp_path))

    await controller.start()
    assert await controller.use_profile("Default") == "Default"

    assert len(chromium.connect_calls) == 1
    assert playwright.stopped is False


async def test_use_profile_unknown_name_lists_available_profiles(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    controller, _ = build(tmp_path, chromium, info=profile_info(tmp_path))

    with pytest.raises(BackendError) as excinfo:
        await controller.use_profile("college")

    assert excinfo.value.kind is BackendErrorKind.NOT_FOUND
    assert "iitj.ac.in" in str(excinfo.value)
    assert chromium.connect_calls == []


async def test_selected_profile_without_the_extension_names_that_profile(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    info = profile_info(tmp_path)
    info.fake_states = {"Default": "missing", "Profile 3": "missing"}
    controller, _ = build(tmp_path, chromium, info=info)

    with pytest.raises(BackendError) as excinfo:
        await controller.use_profile("Profile 3")

    message = str(excinfo.value)
    assert "Profile 3" in message
    assert "not installed" in message
    assert "Default, Profile 3" in message
    # Profile selection never silently falls back to CDP or an isolated launch.
    assert chromium.connect_calls == []


async def test_snapshot_reports_the_connected_profile(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    controller, _ = build(tmp_path, chromium, info=profile_info(tmp_path))

    await controller.start()
    page = await controller.snapshot()

    assert page.profile == "Default"
    assert page.profile_name == "Person 1"


def build_with_hook(tmp_path: Path, chromium: FakeChromium, hook):
    settings = make_settings(tmp_path)
    playwright = FakePlaywright(chromium)
    controller = BrowserController(
        settings,
        playwright_factory=factory_for(playwright),
        chrome_probe=lambda **_: chrome_info(),
        on_connected=hook,
    )
    return controller


async def test_connected_hook_runs_after_connecting(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    seen: list[ChromeMode] = []

    async def hook(mode: ChromeMode) -> None:
        seen.append(mode)

    controller = build_with_hook(tmp_path, chromium, hook)
    await controller.start()

    assert seen == [ChromeMode.EXTENSION]


async def test_connected_hook_failure_does_not_break_the_connection(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))

    async def hook(mode: ChromeMode) -> None:
        raise RuntimeError("virtual desktop API exploded")

    controller = build_with_hook(tmp_path, chromium, hook)
    await controller.start()

    assert controller.ready is True
    assert controller.mode is ChromeMode.EXTENSION


def test_tab_model_defaults():
    tab = BrowserTabInfo(index=0)
    assert tab.active is False and tab.url == ""


# ---------------------------------------------------------------------------
# Windows-first profile launch
# ---------------------------------------------------------------------------


def build_with_launcher(tmp_path: Path, chromium: FakeChromium, launcher, *, profile="Profile 3"):
    settings = make_settings(tmp_path, chrome_profile_dir=profile)
    playwright = FakePlaywright(chromium)
    controller = BrowserController(
        settings,
        playwright_factory=factory_for(playwright),
        chrome_probe=lambda **_: profile_info(tmp_path),
        profile_launcher=launcher,
    )
    return controller, playwright


async def test_profile_launcher_opens_the_window_before_connecting(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    seen: list[str] = []

    async def launcher(profile: str) -> str:
        seen.append(profile)
        return "opened"

    controller, _ = build_with_launcher(tmp_path, chromium, launcher)
    await controller.start()

    assert seen == ["Profile 3"]
    assert chromium.connect_calls[0]["endpoint"].startswith("extension://chrome/Profile%203")
    assert controller.ready is True


async def test_profile_launcher_is_used_for_a_mid_task_switch(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))
    seen: list[str] = []

    async def launcher(profile: str) -> str:
        seen.append(profile)
        return ""

    controller, _ = build_with_launcher(tmp_path, chromium, launcher)
    await controller.use_profile("iitj.ac.in")

    assert seen == ["Profile 3"]
    assert controller.active_profile == "Profile 3"


async def test_profile_launcher_failure_does_not_block_the_connection(tmp_path):
    context, _, _ = page_with_extension_tab()
    chromium = FakeChromium(browser=FakeBrowser([context]))

    async def launcher(profile: str) -> str:
        raise RuntimeError("chrome.exe could not start")

    controller, _ = build_with_launcher(tmp_path, chromium, launcher)
    await controller.start()

    assert controller.ready is True
    assert controller.mode is ChromeMode.EXTENSION
