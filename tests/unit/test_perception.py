"""Perception and vision-policy tests with fake backends."""

from __future__ import annotations

import base64

from computer.chrome_detect import ChromeProfile
from computer.types import (
    BrowserPageInfo,
    BrowserTabInfo,
    Rect,
    ScreenCapture,
    UiNode,
    WindowInfo,
)
from config.settings import VisionMode
from models.schemas import ImagePart, ModelMessage
from perception.observer import Observation, Observer, VisionPolicy
from tests.conftest import make_settings


class FakeDesktop:
    def __init__(self) -> None:
        self.windows = [
            WindowInfo(
                handle=10,
                title="Chrome — Example",
                process="chrome.exe",
                rect=Rect(left=0, top=0, right=1280, bottom=720),
                is_foreground=True,
            ),
            WindowInfo(handle=11, title="Notepad", process="notepad.exe"),
        ]
        self.nodes = [
            UiNode(element_id="e0", role="Button", name="Minimize", depth=1),
            UiNode(element_id="e1", role="Edit", name="Search", value="cats", depth=2),
        ]
        self.tree_calls: list[dict[str, object]] = []
        self.capture_calls = 0

    async def list_windows(self, *, include_minimized: bool = True) -> list[WindowInfo]:
        return self.windows

    async def ui_tree(self, **kwargs: object) -> list[UiNode]:
        self.tree_calls.append(kwargs)
        return self.nodes

    async def capture_screen(self, *, region: Rect | None = None) -> ScreenCapture:
        self.capture_calls += 1
        return ScreenCapture(
            width=1280,
            height=720,
            bytes=9,
            base64_jpeg=base64.b64encode(b"fake-jpeg").decode("ascii"),
            scale=0.6667,
        )


class FakeBrowser:
    def __init__(self) -> None:
        self.page = BrowserPageInfo(
            url="https://example.com/inbox",
            title="Inbox",
            tab_index=1,
            aria='- heading "Inbox" [ref=e1]\n- button "Compose" [ref=e2]',
            truncated=False,
            element_count=2,
        )
        self.tabs = [
            BrowserTabInfo(index=0, url="https://example.com/", title="Home"),
            BrowserTabInfo(index=1, url="https://example.com/inbox", title="Inbox", active=True),
        ]
        self.capture_calls = 0
        self.snapshot_calls = 0

    async def snapshot(self, *, max_chars: int = 20_000) -> BrowserPageInfo:
        self.snapshot_calls += 1
        return self.page

    async def list_tabs(self) -> list[BrowserTabInfo]:
        return self.tabs

    async def screenshot(self) -> ScreenCapture:
        self.capture_calls += 1
        return ScreenCapture(
            width=640,
            height=360,
            bytes=7,
            base64_jpeg=base64.b64encode(b"browser-shot").decode("ascii"),
            scale=0.5,
        )


def observer(tmp_path, **overrides):
    settings = make_settings(tmp_path, **overrides)
    desktop = FakeDesktop()
    browser = FakeBrowser()
    return Observer(settings, desktop=desktop, browser=browser), desktop, browser


# ---------------------------------------------------------------------------
# Browser setup (before connecting)
# ---------------------------------------------------------------------------


def test_browser_setup_lists_profiles_without_connecting(tmp_path):
    walker, _, browser = observer(tmp_path)
    browser.ready = False
    browser.active_profile = "Default"
    browser.profiles = lambda: [
        ChromeProfile("Default", "Person 1", "enabled"),
        ChromeProfile("Profile 3", "iitj.ac.in", "enabled"),
    ]

    text = walker.browser_setup()

    assert "Chrome is not connected yet" in text
    assert "Profile 3 — iitj.ac.in" in text
    assert "<- configured" in text
    assert "browser_connect_profile" in text
    assert "through Windows" in text
    assert "desktop_open_application" in text
    assert browser.snapshot_calls == 0


def test_browser_setup_survives_a_broken_profile_listing(tmp_path):
    walker, _, browser = observer(tmp_path)
    browser.active_profile = "Default"

    def boom():
        raise RuntimeError("profile scan exploded")

    browser.profiles = boom

    text = walker.browser_setup()

    assert "Chrome is not connected yet" in text
    assert "No Chrome profiles could be listed" in text


# ---------------------------------------------------------------------------
# Desktop observations
# ---------------------------------------------------------------------------


async def test_desktop_observation_lists_windows_and_elements(tmp_path):
    walker, desktop, _ = observer(tmp_path)

    observation = await walker.observe_desktop()

    assert observation.kind == "desktop"
    assert observation.window is not None
    assert observation.window.handle == 10
    assert 'Active window: "Chrome — Example", chrome.exe, 1280x720 at (0,0)' in observation.text
    assert "Visible windows (2):" in observation.text
    assert "* Chrome — Example [chrome.exe] (handle 10)" in observation.text
    assert '[e0] Button "Minimize"' in observation.text
    assert "value='cats'" in observation.text
    assert desktop.tree_calls[0]["handle"] == 10
    assert desktop.capture_calls == 0
    assert observation.attached is False


async def test_named_window_that_is_missing_does_not_fall_back_to_foreground(tmp_path):
    walker, desktop, _ = observer(tmp_path)

    observation = await walker.observe_desktop(title="Ghost window")

    assert observation.window is None
    assert "Active window: (none found)" in observation.text
    assert desktop.tree_calls == []


async def test_desktop_without_accessibility_nodes_explains_chrome_limitation(tmp_path):
    walker, desktop, _ = observer(tmp_path)
    desktop.nodes = []

    observation = await walker.observe_desktop()

    assert "Accessibility elements: none exposed" in observation.text
    assert "use the browser tools" in observation.text


async def test_ui_tree_size_is_bounded(tmp_path):
    walker, desktop, _ = observer(tmp_path)
    desktop.nodes = [UiNode(element_id=f"e{i}", role="Button", name=f"Row {i}") for i in range(300)]

    observation = await walker.observe_desktop()

    assert observation.text.count("[e") == 220
    assert "80 more elements omitted" in observation.text


# ---------------------------------------------------------------------------
# Vision policy
# ---------------------------------------------------------------------------


async def test_on_demand_captures_only_when_requested(tmp_path):
    walker, desktop, _ = observer(tmp_path, vision_mode=VisionMode.ON_DEMAND)

    passive = await walker.observe_desktop()
    assert passive.screenshot is None
    assert desktop.capture_calls == 0

    explicit = await walker.observe_desktop(include_screenshot=True)
    assert explicit.screenshot is not None
    assert explicit.attached is True
    assert desktop.capture_calls == 1
    assert "image scale 0.67" in explicit.text
    assert "multiply measured image coordinates by 1.50" in explicit.text


async def test_every_step_captures_every_observation(tmp_path):
    walker, desktop, _ = observer(tmp_path, vision_mode=VisionMode.EVERY_STEP)

    observation = await walker.observe_desktop()

    assert desktop.capture_calls == 1
    assert observation.attached is True
    image = observation.image_part()
    assert isinstance(image, ImagePart)
    assert image.mime_type == "image/jpeg"
    assert image.data == b"fake-jpeg"
    assert image.detail == "low"


async def test_off_never_captures_or_attaches(tmp_path):
    walker, desktop, _ = observer(tmp_path, vision_mode=VisionMode.OFF)

    observation = await walker.observe_desktop(include_screenshot=True)

    assert desktop.capture_calls == 0
    assert observation.screenshot is None
    assert observation.attached is False
    assert observation.image_part() is None
    message = observation.to_message()
    assert len(message.parts) == 1


async def test_every_step_observation_becomes_text_plus_image_message(tmp_path):
    walker, _, _ = observer(tmp_path, vision_mode=VisionMode.EVERY_STEP)

    message = (await walker.observe_browser()).to_message()

    assert isinstance(message, ModelMessage)
    assert message.role == "user"
    assert len(message.parts) == 2
    assert isinstance(message.parts[1], ImagePart)
    assert message.parts[1].data == b"browser-shot"


def test_vision_policy_matrix(tmp_path):
    settings = make_settings(tmp_path)
    off = VisionPolicy(VisionMode.OFF)
    on_demand = VisionPolicy(VisionMode.ON_DEMAND)
    every = VisionPolicy(VisionMode.EVERY_STEP)

    assert off.should_capture() is False
    assert off.should_capture(explicit=True) is False
    assert off.attach_explicit() is False

    assert on_demand.should_capture() is False
    assert on_demand.should_capture(explicit=True) is True
    assert on_demand.attach_explicit() is True

    assert every.should_capture() is True
    assert every.should_capture(explicit=False) is False
    assert every.attach_explicit() is True
    assert settings.vision_mode is VisionMode.ON_DEMAND


def test_observation_without_attachment_never_builds_an_image(tmp_path):
    observation = Observation(
        kind="desktop",
        text="state",
        screenshot=ScreenCapture(
            width=1,
            height=1,
            base64_jpeg=base64.b64encode(b"x").decode("ascii"),
        ),
        attached=False,
    )
    assert observation.image_part() is None
    assert len(observation.to_message().parts) == 1


# ---------------------------------------------------------------------------
# Browser observations
# ---------------------------------------------------------------------------


async def test_browser_observation_reports_tab_url_and_ref_guidance(tmp_path):
    walker, _, _ = observer(tmp_path)

    observation = await walker.observe_browser()

    assert observation.kind == "browser"
    assert observation.page is not None
    assert 'Active tab (tab 2/2): "Inbox" — https://example.com/inbox' in observation.text
    assert "target_kind='ref'" in observation.text
    assert "[ref=e2]" in observation.text
    assert observation.attached is False


async def test_browser_truncated_snapshot_is_flagged(tmp_path):
    walker, _, browser = observer(tmp_path)
    browser.page.truncated = True

    observation = await walker.observe_browser()

    assert "snapshot truncated" in observation.text


async def test_browser_observation_reports_the_connected_profile(tmp_path):
    walker, _, browser = observer(tmp_path)
    browser.page.profile = "Profile 3"
    browser.page.profile_name = "iitj.ac.in"

    observation = await walker.observe_browser()

    assert "Chrome profile: Profile 3 — iitj.ac.in" in observation.text


async def test_browser_observation_survives_tab_listing_failure(tmp_path):
    walker, _, browser = observer(tmp_path)

    async def boom() -> list[BrowserTabInfo]:
        raise RuntimeError("tab crashed")

    browser.list_tabs = boom  # type: ignore[method-assign]
    observation = await walker.observe_browser()
    assert "Active tab:" in observation.text
