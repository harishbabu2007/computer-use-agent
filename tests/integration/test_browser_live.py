"""Opt-in integration tests for the user's real Google Chrome.

Run with: ``uv run pytest -m browser``.

Extension mode opens the Playwright approval page in the configured profile and
waits up to CHROME_CONNECT_TIMEOUT_S for the user to share tabs. The fallback
chain may launch a dedicated Chrome profile if the extension is unavailable.
"""

from __future__ import annotations

import pytest

from config.settings import ChromeMode
from tests.conftest import make_settings

pytestmark = pytest.mark.browser


async def test_connect_list_tabs_and_snapshot(tmp_path):
    from computer.browser.controller import BrowserController

    settings = make_settings(
        tmp_path,
        chrome_connection_mode=ChromeMode.EXTENSION,
        chrome_connect_timeout_s=60,
    )
    controller = BrowserController(settings)
    try:
        tabs = await controller.list_tabs()
        assert isinstance(tabs, list)
        page = await controller.snapshot(max_chars=2_000)
        assert page.url is not None
        assert controller.mode is not None
    finally:
        await controller.aclose()


async def test_screenshot_is_saved_and_bounded(tmp_path):
    from computer.browser.controller import BrowserController

    settings = make_settings(tmp_path, chrome_connect_timeout_s=60)
    controller = BrowserController(settings)
    try:
        capture = await controller.screenshot()
        assert capture.width <= settings.screenshot_max_edge
        assert capture.path is not None and capture.path.exists()
    finally:
        await controller.aclose()
