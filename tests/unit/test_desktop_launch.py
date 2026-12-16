"""Fresh Chrome window placement: only the new window is moved and focused."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

from computer.desktop import apps, virtual_desktop, windows
from computer.desktop.controller import DesktopController
from computer.types import BackendError, BackendErrorKind, LaunchedApplication, WindowInfo
from tests.conftest import make_settings


def _launched() -> LaunchedApplication:
    return LaunchedApplication(
        app="chrome",
        executable="C:/Chrome/chrome.exe",
        arguments=["--profile-directory=Profile 3", "--new-window", "about:blank"],
        pid=7,
        detail="started Google Chrome in profile 'Profile 3'",
    )


def _controller(tmp_path, **overrides) -> DesktopController:
    return DesktopController(make_settings(tmp_path, **overrides))


def test_open_application_moves_and_focuses_only_the_new_chrome_window(tmp_path, monkeypatch):
    controller = _controller(tmp_path)
    try:
        snapshots = iter([[100, 101], [100, 101, 202]])
        monkeypatch.setattr(
            apps,
            "launch",
            lambda *args, **kwargs: _launched(),
        )
        monkeypatch.setattr(
            virtual_desktop,
            "chrome_window_handles",
            lambda: next(snapshots, [100, 101, 202]),
        )
        moved: list[int] = []

        def move(hwnd: int) -> bool:
            moved.append(hwnd)
            return True

        monkeypatch.setattr(virtual_desktop, "move_window_to_current_desktop", move)
        focused: list[int] = []
        monkeypatch.setattr(windows, "focus_window", focused.append)

        result = controller._open_application("chrome", "Profile 3", "about:blank")

        assert result.window_handle == 202
        assert moved == [202]
        assert focused == [202]
        assert "current virtual desktop" in result.detail
        assert 100 not in moved and 101 not in moved
    finally:
        asyncio.run(controller.aclose())


def test_open_application_never_moves_existing_windows_when_none_appears(tmp_path, monkeypatch):
    controller = _controller(tmp_path, chrome_window_timeout_s=0.05)
    try:
        monkeypatch.setattr(apps, "launch", lambda *args, **kwargs: _launched())
        monkeypatch.setattr(virtual_desktop, "chrome_window_handles", lambda: [100, 101])
        moved: list[int] = []
        monkeypatch.setattr(
            virtual_desktop,
            "move_window_to_current_desktop",
            lambda hwnd: moved.append(hwnd) or True,
        )
        focused: list[int] = []
        monkeypatch.setattr(windows, "focus_window", focused.append)

        result = controller._open_application("chrome", "Profile 3", "about:blank")

        assert result.window_handle is None
        assert moved == []
        assert focused == []
    finally:
        asyncio.run(controller.aclose())


def test_open_application_skips_placement_when_snapshot_fails(tmp_path, monkeypatch):
    controller = _controller(tmp_path)
    try:
        monkeypatch.setattr(apps, "launch", lambda *args, **kwargs: _launched())

        def fail():
            raise BackendError(BackendErrorKind.UNAVAILABLE, "pyvda unavailable")

        monkeypatch.setattr(virtual_desktop, "chrome_window_handles", fail)
        moved: list[int] = []
        monkeypatch.setattr(
            virtual_desktop,
            "move_window_to_current_desktop",
            lambda hwnd: moved.append(hwnd) or True,
        )
        focused: list[int] = []
        monkeypatch.setattr(windows, "focus_window", focused.append)

        result = controller._open_application("chrome", "Profile 3", "about:blank")

        assert result.window_handle is None
        assert moved == []
        assert focused == []
    finally:
        asyncio.run(controller.aclose())


def test_open_application_returns_new_window_handle_for_notepad(tmp_path, monkeypatch):
    controller = _controller(tmp_path, app_window_timeout_s=0.2)
    try:
        launched = LaunchedApplication(
            app="notepad",
            executable="C:/Windows/System32/notepad.exe",
            pid=42,
            detail="started Notepad",
        )
        monkeypatch.setattr(apps, "launch", lambda *args, **kwargs: launched)
        existing = WindowInfo(handle=100, title="Old Notepad", process="Notepad.exe")
        fresh = WindowInfo(handle=303, title="Untitled - Notepad", process="Notepad.exe", pid=42)
        snapshots = iter([[existing], [existing, fresh]])
        monkeypatch.setattr(
            windows,
            "list_windows",
            lambda **kwargs: next(snapshots, [existing, fresh]),
        )
        focused: list[int] = []
        monkeypatch.setattr(windows, "focus_window", focused.append)

        result = controller._open_application("notepad", None, None)

        assert result.window_handle == 303
        assert focused == [303]
        assert "new window 303" in result.detail
    finally:
        asyncio.run(controller.aclose())


def test_tile_rects_split_exact_work_area_without_overlap():
    work = (0, 0, 1920, 1080)

    left, right = windows._tile_rects(work, "side_by_side")

    assert left == (0, 0, 960, 1080)
    assert right == (960, 0, 1920, 1080)
    assert left[2] == right[0]

    top, bottom = windows._tile_rects(work, "stacked", gap=10)

    assert top[1] == 0 and bottom[3] == 1080
    assert top[3] + 10 == bottom[1]


def test_snap_rect_covers_requested_positions():
    work = (0, 0, 1920, 1080)

    assert windows._snap_rect(work, "left") == (0, 0, 960, 1080)
    assert windows._snap_rect(work, "right") == (960, 0, 1920, 1080)
    assert windows._snap_rect(work, "top") == (0, 0, 1920, 540)
    assert windows._snap_rect(work, "bottom") == (0, 540, 1920, 1080)
    assert windows._snap_rect(work, "top_right") == (960, 0, 1920, 540)
    assert windows._snap_rect(work, "bottom_left") == (0, 540, 960, 1080)


def test_place_window_does_not_call_missing_win32gui_IsZoomed(monkeypatch):
    calls: dict[str, object] = {}
    fake_gui = SimpleNamespace(
        IsIconic=lambda hwnd: False,
        ShowWindow=lambda hwnd, cmd: calls.setdefault("show", (hwnd, cmd)),
        GetWindowRect=lambda hwnd: (10, 10, 500, 400),
        SetWindowPos=lambda *args: calls.setdefault("pos", args),
        error=OSError,
    )
    fake_user32 = SimpleNamespace(IsZoomed=lambda hwnd: 1)
    fake_ctypes = SimpleNamespace(windll=SimpleNamespace(user32=fake_user32))
    monkeypatch.setattr(windows, "win32gui", fake_gui)
    monkeypatch.setattr(windows, "ctypes", fake_ctypes)
    monkeypatch.setattr(windows.time, "sleep", lambda seconds: None)

    windows._place_window(55, (0, 0, 960, 1080))

    assert calls["show"] == (55, windows.win32con.SW_RESTORE)
    assert calls["pos"][0] == 55


def test_controller_tile_windows_rejects_same_window(tmp_path, monkeypatch):
    controller = _controller(tmp_path)
    try:
        monkeypatch.setattr(windows, "find_window", lambda **_: 77)

        try:
            controller._tile_windows("Code", None, "Visual Studio Code", None, "side_by_side", 0)
        except BackendError as exc:
            assert exc.kind is BackendErrorKind.INVALID_STATE
            assert "same window" in exc.message
        else:  # pragma: no cover
            raise AssertionError("expected BackendError")
    finally:
        asyncio.run(controller.aclose())


def test_chrome_window_handles_lists_all_chrome_windows_across_desktops(monkeypatch):
    views = [SimpleNamespace(hwnd=1), SimpleNamespace(hwnd=2), SimpleNamespace(hwnd=3)]
    calls: list[tuple[bool, bool]] = []

    def fake_apps(*, switcher_windows: bool, current_desktop: bool):
        calls.append((switcher_windows, current_desktop))
        return views

    fake_pyvda = SimpleNamespace(get_apps_by_z_order=fake_apps)
    monkeypatch.setitem(sys.modules, "pyvda", fake_pyvda)
    monkeypatch.setattr(
        virtual_desktop,
        "_window_process",
        lambda hwnd: "chrome.exe" if hwnd in (1, 3) else "code.exe",
    )

    assert virtual_desktop.chrome_window_handles() == [1, 3]
    assert calls == [(True, False)]


def test_move_window_to_current_desktop_moves_only_the_given_handle(monkeypatch):
    created: list[object] = []

    class FakeView:
        def __init__(self, hwnd: int | None = None) -> None:
            self.hwnd = hwnd
            self.on_current = False
            self.moved_to: list[object] = []
            created.append(self)

        def is_on_current_desktop(self) -> bool:
            return self.on_current

        def move(self, desktop: object) -> None:
            self.moved_to.append(desktop)

    current = object()
    fake_pyvda = SimpleNamespace(
        AppView=FakeView,
        VirtualDesktop=SimpleNamespace(current=lambda: current),
    )
    monkeypatch.setitem(sys.modules, "pyvda", fake_pyvda)

    assert virtual_desktop.move_window_to_current_desktop(202) is True
    assert created[0].hwnd == 202
    assert created[0].moved_to == [current]

    created.clear()

    class AlreadyThere(FakeView):
        def is_on_current_desktop(self) -> bool:
            return True

    monkeypatch.setitem(
        sys.modules,
        "pyvda",
        SimpleNamespace(
            AppView=AlreadyThere, VirtualDesktop=SimpleNamespace(current=lambda: current)
        ),
    )
    assert virtual_desktop.move_window_to_current_desktop(303) is False
    assert created[0].moved_to == []
