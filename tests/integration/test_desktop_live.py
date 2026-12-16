"""Opt-in integration tests for the real Windows desktop.

Run with: ``uv run pytest -m desktop``.
"""

from __future__ import annotations

import pytest

from tests.conftest import make_settings

pytestmark = pytest.mark.desktop


async def test_list_windows_capture_and_uia(tmp_path):
    from computer.desktop.controller import DesktopController

    settings = make_settings(tmp_path)
    desktop = DesktopController(settings)
    try:
        windows = await desktop.list_windows()
        assert isinstance(windows, list)

        capture = await desktop.capture_screen()
        assert capture.width > 0 and capture.height > 0
        assert capture.base64_jpeg

        if windows:
            nodes = await desktop.ui_tree(handle=windows[0].handle, max_nodes=50)
            assert isinstance(nodes, list)
    finally:
        await desktop.aclose()
