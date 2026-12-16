"""Locate the real Google Chrome installation, profiles and Playwright extension.

Nothing here launches Chrome or touches page content; it is read-only discovery
used by `doctor` and the browser controller.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from config.defaults import CHROME_EXTENSION_ID

_EXE_CANDIDATES = (
    r"Google\Chrome\Application\chrome.exe",
    r"Google\Chrome Beta\Application\chrome.exe",
)


@dataclass(slots=True)
class ChromeInfo:
    ok: bool
    detail: str
    executable: Path | None = None
    user_data_dir: Path | None = None
    profiles: list[str] = field(default_factory=list)
    running: bool = False
    version: str | None = None

    def profile_path(self, profile: str = "Default") -> Path | None:
        if not self.user_data_dir:
            return None
        return self.user_data_dir / (profile or "Default")

    def extension_installed(self, profile: str = "Default") -> bool:
        """True when the Playwright Extension is present in that profile."""
        base = self.profile_path(profile)
        if base is None:
            return False
        extension_dir = base / "Extensions" / CHROME_EXTENSION_ID
        if extension_dir.is_dir():
            return True
        for name in ("Secure Preferences", "Preferences"):
            prefs = base / name
            if not prefs.is_file():
                continue
            try:
                text = prefs.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if CHROME_EXTENSION_ID in text:
                return True
        return False


def _chrome_running() -> bool:
    try:
        import psutil

        for process in psutil.process_iter(["name"]):
            name = (process.info.get("name") or "").lower()
            if name in {"chrome.exe", "chrome"}:
                return True
    except Exception:
        return False
    return False


def _file_version(path: Path) -> str | None:
    try:
        import win32api

        info = win32api.GetFileVersionInfo(str(path), "\\")
        ms, ls = info["FileVersionMS"], info["FileVersionLS"]
        return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"
    except Exception:
        return None


def _find_executable(explicit: Path | None) -> Path | None:
    if explicit:
        return explicit if explicit.is_file() else None
    roots = [
        os.environ.get("PROGRAMFILES"),
        os.environ.get("PROGRAMFILES(X86)"),
        os.environ.get("LOCALAPPDATA"),
    ]
    for root in roots:
        if not root:
            continue
        for relative in _EXE_CANDIDATES:
            candidate = Path(root) / relative
            if candidate.is_file():
                return candidate
    return None


def _find_user_data_dir(explicit: Path | None) -> Path | None:
    if explicit and explicit.is_dir():
        return explicit
    local_appdata = os.environ.get("LOCALAPPDATA")
    if not local_appdata:
        return None
    candidate = Path(local_appdata) / "Google" / "Chrome" / "User Data"
    return candidate if candidate.is_dir() else None


def _list_profiles(user_data_dir: Path | None) -> list[str]:
    if user_data_dir is None or not user_data_dir.is_dir():
        return []
    profiles: list[str] = []
    for child in sorted(user_data_dir.iterdir(), key=lambda path: path.name.casefold()):
        if not child.is_dir():
            continue
        if child.name != "Default" and not child.name.startswith("Profile "):
            continue
        if (child / "Preferences").is_file():
            profiles.append(child.name)
    return profiles


def detect_chrome(
    *,
    explicit_path: Path | None = None,
    user_data_dir: Path | None = None,
) -> ChromeInfo:
    executable = _find_executable(explicit_path)
    data_dir = _find_user_data_dir(user_data_dir)
    running = _chrome_running()
    version = _file_version(executable) if executable else None
    profiles = _list_profiles(data_dir)

    if executable is None:
        reason = f"chrome.exe not found (expected path: {explicit_path})"
        if explicit_path:
            reason = f"CHROME_EXECUTABLE_PATH does not exist: {explicit_path}"
        return ChromeInfo(ok=False, detail=reason, user_data_dir=data_dir, running=running)

    parts = [
        f"Chrome {version or 'version unknown'}",
        str(executable),
        f"running={'yes' if running else 'no'}",
    ]
    if data_dir:
        parts.append(f"profiles={', '.join(profiles) or 'none'}")
    else:
        parts.append("user data dir not found")
    return ChromeInfo(
        ok=True,
        detail="; ".join(parts),
        executable=executable,
        user_data_dir=data_dir,
        profiles=profiles,
        running=running,
        version=version,
    )


def extension_status(info: ChromeInfo, profile: str) -> tuple[bool, str]:
    """(installed, human-readable status) for the Playwright browser extension."""
    if not info.ok:
        return False, "Chrome not detected"
    if not info.profile_path(profile):
        return False, f"profile '{profile}' not found"
    if info.extension_installed(profile):
        return True, f"Playwright Extension installed in '{profile}'"
    return False, (
        f"Playwright Extension missing from '{profile}'. Install it from the Chrome Web Store "
        f"(id {CHROME_EXTENSION_ID}) and pin it once."
    )


def chrome_secure_preferences(info: ChromeInfo, profile: str) -> dict[str, object]:
    """Parsed Secure Preferences for diagnostics (never logged verbatim)."""
    base = info.profile_path(profile)
    if base is None:
        return {}
    path = base / "Secure Preferences"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


__all__ = ["ChromeInfo", "chrome_secure_preferences", "detect_chrome", "extension_status"]
