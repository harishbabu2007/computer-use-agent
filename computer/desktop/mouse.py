"""Mouse actions via pyautogui and UIA element clicks."""

from __future__ import annotations

import logging
from contextlib import suppress
from functools import lru_cache
from typing import Any

from computer.types import ActionOutcome, BackendError, BackendErrorKind

log = logging.getLogger("agent.desktop.mouse")


@lru_cache(maxsize=1)
def _gui() -> Any:
    import pyautogui

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.03
    return pyautogui


def screen_size() -> tuple[int, int]:
    return _gui().size()


def click_at(x: int, y: int, *, button: str = "left", clicks: int = 1) -> ActionOutcome:
    width, height = screen_size()
    if not (0 <= x < width and 0 <= y < height):
        raise BackendError(
            BackendErrorKind.INVALID_STATE,
            f"point ({x}, {y}) is outside the {width}x{height} virtual screen",
        )
    gui = _gui()
    gui.moveTo(x, y, duration=0.08)
    gui.click(x=x, y=y, clicks=max(1, clicks), interval=0.06, button=button)
    return ActionOutcome(detail=f"{button} click x{clicks} at ({x}, {y})")


def click_element(element: Any, *, button: str = "left", clicks: int = 1) -> ActionOutcome:
    try:
        element.click_input(button=button, double=clicks >= 2, wheel_dist=0)
    except Exception as exc:
        raise BackendError(
            BackendErrorKind.FAILED, f"could not click the element: {exc}", retryable=True
        ) from exc
    label = ""
    with suppress(Exception):
        label = (element.window_text() or "").strip()[:60]
    return ActionOutcome(detail=f"clicked {label or 'element'}")


def scroll_at(
    direction: str,
    amount: int,
    *,
    x: int | None = None,
    y: int | None = None,
) -> ActionOutcome:
    gui = _gui()
    if x is not None and y is not None:
        gui.moveTo(x, y, duration=0.05)
    notches = abs(amount)
    if direction == "down":
        gui.scroll(-notches)
    elif direction == "up":
        gui.scroll(notches)
    elif direction == "right":
        gui.hscroll(-notches)
    elif direction == "left":
        gui.hscroll(notches)
    else:  # pragma: no cover - schema restricts values
        raise BackendError(BackendErrorKind.INVALID_STATE, f"unknown direction '{direction}'")
    return ActionOutcome(detail=f"scrolled {direction} x{notches}")


def drag(
    from_x: int,
    from_y: int,
    to_x: int,
    to_y: int,
    *,
    duration_s: float = 0.4,
) -> ActionOutcome:
    gui = _gui()
    gui.moveTo(from_x, from_y, duration=0.1)
    gui.dragTo(to_x, to_y, duration=max(0.1, duration_s), button="left")
    return ActionOutcome(detail=f"dragged ({from_x}, {from_y}) → ({to_x}, {to_y})")


__all__ = ["click_at", "click_element", "drag", "screen_size", "scroll_at"]
