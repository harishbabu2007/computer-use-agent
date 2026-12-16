"""Shared data-transfer objects for desktop and browser execution.

These models deliberately contain no Windows or Playwright types so that the
tool layer, tests and the orchestrator can be written without touching a real
desktop. Concrete controllers live in `computer.desktop` and `computer.browser`.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class BackendErrorKind(StrEnum):
    UNAVAILABLE = "unavailable"
    NOT_FOUND = "not_found"
    PERMISSION = "permission"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    UNSUPPORTED = "unsupported"
    INVALID_STATE = "invalid_state"
    FAILED = "failed"


class BackendError(RuntimeError):
    """Raised by controllers; mapped to a structured tool error by the registry."""

    def __init__(
        self,
        kind: BackendErrorKind,
        message: str,
        *,
        retryable: bool = False,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.detail = detail or {}

    def __str__(self) -> str:
        return f"{self.kind.value}: {self.message}"


class Rect(BaseModel):
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def center(self) -> tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)

    def as_dict(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "right": self.right,
            "bottom": self.bottom,
            "width": self.width,
            "height": self.height,
        }


class ScreenCapture(BaseModel):
    """One screenshot. `path` is on disk; `base64_jpeg` is for vision models."""

    path: Path | None = None
    width: int
    height: int
    bytes: int = 0
    base64_jpeg: str | None = None
    scale: float = 1.0
    region: Rect | None = None

    def public_dict(self) -> dict[str, Any]:
        """Screenshot metadata without the base64 payload (safe for logs/DB)."""
        return {
            "width": self.width,
            "height": self.height,
            "bytes": self.bytes,
            "scale": self.scale,
            "path": str(self.path) if self.path else None,
        }


class WindowInfo(BaseModel):
    handle: int | None = None
    title: str = ""
    process: str | None = None
    pid: int | None = None
    rect: Rect | None = None
    is_foreground: bool = False
    is_minimized: bool = False
    virtual_desktop: int | None = None


class UiNode(BaseModel):
    element_id: str
    role: str = ""
    name: str = ""
    value: str | None = None
    bounds: Rect | None = None
    enabled: bool = True
    depth: int = 0
    children: int = 0

    def line(self, name_max: int = 60) -> str:
        name = self.name if len(self.name) <= name_max else self.name[: name_max - 1] + "…"
        parts = [f"[{self.element_id}]", self.role or "?", f'"{name}"']
        if self.value:
            value = self.value if len(self.value) <= 40 else self.value[:39] + "…"
            parts.append(f"value={value!r}")
        if not self.enabled:
            parts.append("disabled")
        return " ".join(parts)


class ActionOutcome(BaseModel):
    ok: bool = True
    detail: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class VirtualDesktopInfo(BaseModel):
    count: int
    current: int
    names: list[str] = Field(default_factory=list)


class BrowserTabInfo(BaseModel):
    index: int
    url: str = ""
    title: str = ""
    active: bool = False


class BrowserPageInfo(BaseModel):
    url: str = ""
    title: str = ""
    tab_index: int | None = None
    aria: str = ""
    text: str = ""
    truncated: bool = False
    element_count: int = 0
    # Chrome profile the agent is connected to (directory and Chrome's label).
    profile: str = ""
    profile_name: str = ""


class LaunchedApplication(BaseModel):
    """Result of starting one allowlisted Windows application."""

    app: str
    executable: str
    arguments: list[str] = Field(default_factory=list)
    pid: int | None = None
    # Handle of the newly created top-level window (Chrome), once located.
    window_handle: int | None = None
    detail: str = ""


class BrowserTargetKind(StrEnum):
    TEXT = "text"
    ROLE = "role"
    LABEL = "label"
    PLACEHOLDER = "placeholder"
    TEST_ID = "test_id"
    CSS = "css"
    REF = "ref"


Direction = Literal["up", "down", "left", "right"]
MouseButton = Literal["left", "right", "middle"]
