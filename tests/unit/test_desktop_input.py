"""Paced desktop keyboard and mouse input tests (no real input events)."""

from __future__ import annotations

from types import SimpleNamespace

from computer.desktop import keyboard, mouse


class FakeGui:
    def __init__(self) -> None:
        self.writes: list[tuple[str, float]] = []
        self.key_events: list[tuple[str, str]] = []
        self.moves: list[tuple[int, int, float]] = []
        self.down_ups: list[str] = []
        self.scrolls: list[int] = []
        self.hscrolls: list[int] = []
        self.drag_steps: list[tuple[int, int]] = []

    def write(self, text: str, interval: float = 0.0) -> None:
        self.writes.append((text, interval))

    def keyDown(self, key: str) -> None:
        self.key_events.append(("down", key))

    def keyUp(self, key: str) -> None:
        self.key_events.append(("up", key))

    def moveTo(self, x: int, y: int, duration: float = 0.0) -> None:
        self.moves.append((x, y, duration))
        self.drag_steps.append((x, y))

    def mouseDown(self, button: str = "left") -> None:
        self.down_ups.append(f"down:{button}")

    def mouseUp(self, button: str = "left") -> None:
        self.down_ups.append(f"up:{button}")

    def scroll(self, clicks: int) -> None:
        self.scrolls.append(clicks)

    def hscroll(self, clicks: int) -> None:
        self.hscrolls.append(clicks)

    def size(self) -> tuple[int, int]:
        return (1920, 1080)


def _patch_sleep(monkeypatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr(keyboard.time, "sleep", sleeps.append)
    monkeypatch.setattr(mouse.time, "sleep", sleeps.append)
    return sleeps


def test_type_text_types_short_text_slowly_and_replaces_when_asked(monkeypatch):
    fake = FakeGui()
    sleeps = _patch_sleep(monkeypatch)
    monkeypatch.setattr(keyboard, "_gui", lambda: fake)

    outcome = keyboard.type_text(
        "sample.txt",
        submit=True,
        interval_s=0.04,
        key_delay_s=0.07,
        settle_s=0.2,
        replace=True,
    )

    assert fake.writes == [("sample.txt", 0.04)]
    assert fake.key_events[:4] == [
        ("down", "ctrl"),
        ("down", "a"),
        ("up", "a"),
        ("up", "ctrl"),
    ]
    assert fake.key_events[-2:] == [("down", "enter"), ("up", "enter")]
    assert sleeps and all(delay > 0 for delay in sleeps)
    assert outcome.data["mode"] == "typed"
    assert outcome.data["replaced"] is True


def test_type_text_pastes_long_or_unicode_text_with_settled_clipboard(monkeypatch):
    fake = FakeGui()
    _patch_sleep(monkeypatch)
    monkeypatch.setattr(keyboard, "_gui", lambda: fake)
    clipboard: list[str] = ["previous"]
    calls: list[str] = []

    def paste() -> str:
        calls.append("paste")
        return clipboard[-1]

    def copy(text: str) -> None:
        calls.append(f"copy:{text[:8]}")
        clipboard.append(text)

    monkeypatch.setattr(keyboard.pyperclip, "paste", paste)
    monkeypatch.setattr(keyboard.pyperclip, "copy", copy)

    text = "Hello world.\n" * 20
    outcome = keyboard.type_text(text, interval_s=0.05)

    assert fake.writes == []
    assert fake.key_events == [
        ("down", "ctrl"),
        ("down", "v"),
        ("up", "v"),
        ("up", "ctrl"),
    ]
    # The requested text stays on the clipboard so slow dialogs cannot paste
    # stale clipboard contents after a premature restore.
    assert clipboard[-1] == text
    assert outcome.data["mode"] == "pasted"


def test_press_keys_spaces_modifier_events(monkeypatch):
    fake = FakeGui()
    sleeps = _patch_sleep(monkeypatch)
    monkeypatch.setattr(keyboard, "_gui", lambda: fake)

    outcome = keyboard.press_keys(["control", "s"], key_delay_s=0.08, settle_s=0.2)

    assert fake.key_events == [
        ("down", "ctrl"),
        ("down", "s"),
        ("up", "s"),
        ("up", "ctrl"),
    ]
    assert len(sleeps) >= 3
    assert outcome.data["keys"] == ["ctrl", "s"]


def test_click_at_moves_slowly_then_holds_button(monkeypatch):
    fake = FakeGui()
    sleeps = _patch_sleep(monkeypatch)
    monkeypatch.setattr(mouse, "_gui", lambda: fake)

    outcome = mouse.click_at(400, 300, clicks=2, move_duration_s=0.3, settle_s=0.25)

    assert fake.moves == [(400, 300, 0.3)]
    assert fake.down_ups == ["down:left", "up:left", "down:left", "up:left"]
    assert sleeps and sleeps[0] == 0.12
    assert "x2" in outcome.detail


def test_click_element_uses_paced_center_click(monkeypatch):
    fake = FakeGui()
    _patch_sleep(monkeypatch)
    monkeypatch.setattr(mouse, "_gui", lambda: fake)

    class Element:
        def __init__(self) -> None:
            self.click_input_called = False

        def window_text(self) -> str:
            return "Save"

        def rectangle(self):
            return SimpleNamespace(left=100, top=200, right=180, bottom=240)

        def click_input(self, **kwargs) -> None:
            self.click_input_called = True

    element = Element()
    outcome = mouse.click_element(element, move_duration_s=0.25, settle_s=0.2)

    assert fake.moves == [(140, 220, 0.25)]
    assert fake.down_ups == ["down:left", "up:left"]
    assert not element.click_input_called
    assert outcome.detail == "clicked Save at (140, 220)"


def test_drag_moves_and_releases_with_pause(monkeypatch):
    fake = FakeGui()
    sleeps = _patch_sleep(monkeypatch)
    monkeypatch.setattr(mouse, "_gui", lambda: fake)

    mouse.drag(10, 20, 300, 400, duration_s=0.5, move_duration_s=0.3, settle_s=0.2)

    assert fake.drag_steps == [(10, 20), (300, 400)]
    assert fake.down_ups == ["down:left", "up:left"]
    assert fake.moves[0] == (10, 20, 0.3)
    assert sleeps
