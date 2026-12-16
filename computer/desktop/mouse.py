"""Mouse actions via pyautogui and UIA element clicks with human-like pacing."""

from __future__ import annotations

import logging
import time
from contextlib import suppress
from functools import lru_cache
from typing import Any

from computer.types import ActionOutcome, BackendError, BackendErrorKind

log = logging.getLogger("agent.desktop.mouse")


@lru_cache(maxsize=1)
def _gui() -> Any:
    import pyautogui

    pyautogui.FAILSAFE = True
    # Baseline pause between low-level calls; each action adds deliberate
    # move/hold/settle delays so apps and dialogs can process the event.
    pyautogui.PAUSE = 0.08
    return pyautogui


def screen_size() -> tuple[int, int]:
    return _gui().size()


def click_at(
    x: int,
    y: int,
    *,
    button: str = "left",
    clicks: int = 1,
    move_duration_s: float = 0.3,
    settle_s: float = 0.25,
) -> ActionOutcome:
    width, height = screen_size()
    if not (0 <= x < width and 0 <= y < height):
        raise BackendError(
            BackendErrorKind.INVALID_STATE,
            f"point ({x}, {y}) is outside the {width}x{height} virtual screen",
        )
    gui = _gui()
    clicks = max(1, clicks)
    gui.moveTo(x, y, duration=max(0.0, move_duration_s))
    time.sleep(0.12)
    for index in range(clicks):
        gui.mouseDown(button=button)
        time.sleep(0.07)
        gui.mouseUp(button=button)
        if index + 1 < clicks:
            time.sleep(0.16)
    time.sleep(max(0.1, settle_s))
    return ActionOutcome(detail=f"{button} click x{clicks} at ({x}, {y})")


def click_element(
    element: Any,
    *,
    button: str = "left",
    clicks: int = 1,
    move_duration_s: float = 0.3,
    settle_s: float = 0.25,
) -> ActionOutcome:
    label = ""
    with suppress(Exception):
        label = (element.window_text() or "").strip()[:60]
    try:
        rect = element.rectangle()
        left, top, right, bottom = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
        if right <= left or bottom <= top:
            raise ValueError("empty element rectangle")
        x = (left + right) // 2
        y = (top + bottom) // 2
    except Exception:
        # Fallback for elements without a usable rectangle (e.g. offscreen).
        try:
            element.click_input(button=button, double=clicks >= 2, wheel_dist=0)
            time.sleep(max(0.1, settle_s))
        except Exception as exc:
            raise BackendError(
                BackendErrorKind.FAILED,
                f"could not click the element: {exc}",
                retryable=True,
            ) from exc
        return ActionOutcome(detail=f"clicked {label or 'element'}")

    outcome = click_at(
        x,
        y,
        button=button,
        clicks=clicks,
        move_duration_s=move_duration_s,
        settle_s=settle_s,
    )
    return ActionOutcome(
        detail=f"clicked {label or 'element'} at ({x}, {y})",
        data=outcome.data,
    )


def scroll_at(
    direction: str,
    amount: int,
    *,
    x: int | None = None,
    y: int | None = None,
    move_duration_s: float = 0.25,
    settle_s: float = 0.2,
) -> ActionOutcome:
    gui = _gui()
    if x is not None and y is not None:
        gui.moveTo(x, y, duration=max(0.0, move_duration_s))
        time.sleep(0.1)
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
    time.sleep(max(0.1, settle_s))
    return ActionOutcome(detail=f"scrolled {direction} x{notches}")


def drag(
    from_x: int,
    from_y: int,
    to_x: int,
    to_y: int,
    *,
    duration_s: float = 0.4,
    move_duration_s: float = 0.3,
    settle_s: float = 0.25,
) -> ActionOutcome:
    gui = _gui()
    gui.moveTo(from_x, from_y, duration=max(0.0, move_duration_s))
    time.sleep(0.12)
    gui.mouseDown(button="left")
    try:
        time.sleep(0.08)
        gui.moveTo(to_x, to_y, duration=max(0.2, duration_s))
        time.sleep(0.15)
    finally:
        gui.mouseUp(button="left")
    time.sleep(max(0.1, settle_s))
    return ActionOutcome(detail=f"dragged ({from_x}, {from_y}) → ({to_x}, {to_y})")


__all__ = ["click_at", "click_element", "drag", "screen_size", "scroll_at"]
