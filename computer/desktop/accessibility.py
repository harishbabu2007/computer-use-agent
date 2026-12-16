"""UI Automation tree reading and element resolution (pywinauto UIA backend)."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

from pywinauto import Desktop
from pywinauto.controls.uiawrapper import UIAWrapper

from computer.types import BackendError, BackendErrorKind, Rect, UiNode
from config.defaults import UI_TREE_SKIP_ROLES, UI_VALUE_MAX_CHARS

log = logging.getLogger("agent.desktop.accessibility")

_LABEL_ROLES = frozenset(
    {
        "Button",
        "CheckBox",
        "ComboBox",
        "Edit",
        "Hyperlink",
        "ListItem",
        "MenuItem",
        "RadioButton",
        "TabItem",
        "Text",
        "TreeItem",
        "Document",
        "ToolBar",
        "SplitButton",
        "Slider",
        "Spinner",
    }
)


class UiTreeReader:
    """Reads a window's UIA tree and keeps element ids clickable until the next read."""

    def __init__(self) -> None:
        self._desktop = Desktop(backend="uia")
        self._elements: dict[str, tuple[UIAWrapper, int]] = {}
        self._window_handle: int | None = None

    # --- reading ----------------------------------------------------------
    def read(
        self,
        hwnd: int,
        *,
        max_nodes: int,
        max_depth: int,
        name_max_chars: int = 80,
    ) -> list[UiNode]:
        self._elements.clear()
        self._window_handle = hwnd
        try:
            root = self._desktop.window(handle=hwnd)
            _ = root.element_info.name  # forces a UIA connection, raises if gone
        except Exception as exc:
            raise BackendError(
                BackendErrorKind.NOT_FOUND,
                f"cannot read the accessibility tree of window {hwnd}: {exc}",
            ) from exc

        nodes: list[UiNode] = []
        queue: deque[tuple[UIAWrapper, int]] = deque([(root, 0)])
        visited = 0
        budget = max_nodes * 3

        while queue and len(nodes) < max_nodes and visited < budget:
            wrapper, depth = queue.popleft()
            visited += 1
            try:
                children = wrapper.children()
            except Exception:
                continue
            for child in children:
                if len(nodes) >= max_nodes:
                    break
                info = child.element_info
                role = (getattr(info, "control_type", "") or "").strip()
                name = (getattr(info, "name", "") or "").strip()
                include = bool(name) or role in _LABEL_ROLES
                if include and role not in UI_TREE_SKIP_ROLES:
                    element_id = f"e{len(nodes)}"
                    self._elements[element_id] = (child, hwnd)
                    nodes.append(
                        UiNode(
                            element_id=element_id,
                            role=role or "Unknown",
                            name=name[:name_max_chars],
                            value=self._value_of(child, role),
                            bounds=self._bounds_of(info),
                            enabled=self._enabled_of(info),
                            depth=depth + 1,
                            children=len(children),
                        )
                    )
                if depth + 1 < max_depth:
                    queue.append((child, depth + 1))

        log.debug("UIA tree for %s: %d nodes (visited %d)", hwnd, len(nodes), visited)
        return nodes

    # --- resolution -------------------------------------------------------
    def resolve(self, element_id: str) -> UIAWrapper:
        entry = self._elements.get(element_id)
        if entry is None:
            raise BackendError(
                BackendErrorKind.NOT_FOUND,
                f"element id '{element_id}' is unknown or expired; call desktop_ui_tree again",
            )
        wrapper = entry[0]
        try:
            # Touching the element info forces a UIA call and detects a dead node.
            _ = wrapper.element_info.control_type
            if not wrapper.is_visible():
                raise BackendError(
                    BackendErrorKind.NOT_FOUND,
                    f"element '{element_id}' is no longer visible; re-read the UI tree",
                )
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(
                BackendErrorKind.NOT_FOUND,
                f"element '{element_id}' disappeared ({exc}); re-read the UI tree",
            ) from exc
        return wrapper

    def element_window(self, element_id: str) -> int | None:
        entry = self._elements.get(element_id)
        return entry[1] if entry else None

    def label_for(self, element_id: str) -> str:
        entry = self._elements.get(element_id)
        if entry is None:
            return element_id
        try:
            return entry[0].window_text() or element_id
        except Exception:
            return element_id

    def clear(self) -> None:
        self._elements.clear()
        self._window_handle = None

    # --- helpers ----------------------------------------------------------
    @staticmethod
    def _value_of(wrapper: UIAWrapper, role: str) -> str | None:
        if role not in {"Edit", "Document", "Spinner"}:
            return None
        try:
            text = wrapper.window_text() or ""
        except Exception:
            return None
        if not text:
            return None
        return text[:UI_VALUE_MAX_CHARS]

    @staticmethod
    def _bounds_of(info: Any) -> Rect | None:
        try:
            left, top, right, bottom = info.rectangle
        except Exception:
            return None
        if right <= left or bottom <= top:
            return None
        return Rect(left=left, top=top, right=right, bottom=bottom)

    @staticmethod
    def _enabled_of(info: Any) -> bool:
        try:
            return bool(info.is_enabled)
        except Exception:
            return True


__all__ = ["UiTreeReader"]
