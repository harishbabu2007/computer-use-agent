"""Translate Playwright target descriptions into locators.

Tool callers should not need to know Playwright's selector engines, so this
module is the single place that maps the tool-level ``target_kind`` values onto
the public Playwright locator API.
"""

from __future__ import annotations

from typing import Any

from computer.types import BackendError, BackendErrorKind, BrowserTargetKind

#: Roles understood by ``get_by_role``. Used to give the model a precise error.
_ARIA_ROLES = frozenset(
    {
        "alert",
        "alertdialog",
        "application",
        "article",
        "banner",
        "blockquote",
        "button",
        "caption",
        "cell",
        "checkbox",
        "code",
        "columnheader",
        "combobox",
        "complementary",
        "contentinfo",
        "definition",
        "deletion",
        "dialog",
        "directory",
        "document",
        "emphasis",
        "feed",
        "figure",
        "form",
        "generic",
        "grid",
        "gridcell",
        "group",
        "heading",
        "img",
        "image",
        "insertion",
        "link",
        "list",
        "listbox",
        "listitem",
        "log",
        "main",
        "marquee",
        "math",
        "menu",
        "menubar",
        "menuitem",
        "menuitemcheckbox",
        "menuitemradio",
        "meter",
        "navigation",
        "none",
        "note",
        "option",
        "paragraph",
        "presentation",
        "progressbar",
        "radio",
        "radiogroup",
        "region",
        "row",
        "rowgroup",
        "rowheader",
        "scrollbar",
        "search",
        "searchbox",
        "separator",
        "slider",
        "spinbutton",
        "status",
        "strong",
        "subscript",
        "superscript",
        "switch",
        "tab",
        "table",
        "tablist",
        "tabpanel",
        "term",
        "textbox",
        "time",
        "timer",
        "toolbar",
        "tooltip",
        "tree",
        "treegrid",
        "treeitem",
    }
)


def parse_role_target(target: str) -> tuple[str, str | None]:
    """Split ``"button:Sign in"`` into (``button``, ``Sign in``).

    A bare role such as ``"button"`` is accepted and matches the first element
    with that role; prefer the ``role:name`` form whenever the name is known.
    """
    role, _separator, name = target.partition(":")
    role = role.strip().lower()
    if not role:
        raise BackendError(
            BackendErrorKind.INVALID_STATE,
            "role target must start with an ARIA role, for example 'button:Sign in'",
        )
    if role not in _ARIA_ROLES:
        raise BackendError(
            BackendErrorKind.INVALID_STATE,
            f"unknown ARIA role '{role}'; use target_kind='text' for visible text",
            detail={"role": role},
        )
    cleaned = name.strip()
    return role, cleaned or None


def _normalise_kind(kind: str | BrowserTargetKind) -> str:
    value = getattr(kind, "value", kind)
    return str(value).strip().lower()


def locator_for(page: Any, target: str, kind: str | BrowserTargetKind) -> Any:
    """Return a Playwright locator for a tool-level target description."""
    text = (target or "").strip()
    if not text:
        raise BackendError(BackendErrorKind.INVALID_STATE, "target must not be empty")
    value = _normalise_kind(kind)

    if value == BrowserTargetKind.TEXT.value:
        return page.get_by_text(text, exact=False)
    if value == BrowserTargetKind.ROLE.value:
        role, name = parse_role_target(text)
        if name is None:
            return page.get_by_role(role)
        return page.get_by_role(role, name=name)
    if value == BrowserTargetKind.LABEL.value:
        return page.get_by_label(text)
    if value == BrowserTargetKind.PLACEHOLDER.value:
        return page.get_by_placeholder(text)
    if value == BrowserTargetKind.TEST_ID.value:
        return page.get_by_test_id(text)
    if value == BrowserTargetKind.CSS.value:
        return page.locator(text)
    if value == BrowserTargetKind.REF.value:
        ref = text[4:] if text.lower().startswith("ref=") else text
        if not ref:
            raise BackendError(BackendErrorKind.INVALID_STATE, "ref target must not be empty")
        return page.locator(f"aria-ref={ref}")

    raise BackendError(
        BackendErrorKind.UNSUPPORTED,
        f"unknown target_kind '{value}'",
        detail={"supported": [item.value for item in BrowserTargetKind]},
    )


__all__ = ["locator_for", "parse_role_target"]
