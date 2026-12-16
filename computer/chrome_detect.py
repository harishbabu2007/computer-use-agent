"""Locate the real Google Chrome installation, profiles and Playwright extension.

Nothing here launches Chrome or touches page content; it is read-only discovery
used by `doctor` and the browser controller.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from config.defaults import CHROME_EXTENSION_ID

log = logging.getLogger("agent.chrome.detect")

_EXE_CANDIDATES = (
    r"Google\Chrome\Application\chrome.exe",
    r"Google\Chrome Beta\Application\chrome.exe",
)


@dataclass(slots=True)
class ChromeProfile:
    """One Chrome profile: its directory name and Chrome's display name."""

    directory: str
    name: str = ""
    extension_state: str = "missing"

    @property
    def label(self) -> str:
        return self.name or self.directory

    def describe(self) -> str:
        details = [self.directory]
        if self.name and self.name != self.directory:
            details.append(self.name)
        suffix = "" if self.extension_state == "enabled" else f", extension {self.extension_state}"
        return " — ".join(details) + suffix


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

    def extension_state(self, profile: str = "Default") -> str:
        """'enabled', 'disabled' or 'missing' for the Playwright Extension."""
        base = self.profile_path(profile)
        if base is None:
            return "missing"
        extension_dir = base / "Extensions" / CHROME_EXTENSION_ID
        if extension_dir.is_dir():
            return "disabled" if _extension_disabled(base) else "enabled"
        # A store install can be recorded in Preferences before its files land.
        for name in ("Secure Preferences", "Preferences"):
            prefs = base / name
            if not prefs.is_file():
                continue
            try:
                text = prefs.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if CHROME_EXTENSION_ID in text:
                return "disabled" if _extension_disabled(base) else "enabled"
        return "missing"

    def extension_installed(self, profile: str = "Default") -> bool:
        """True when the Playwright Extension is present in that profile."""
        return self.extension_state(profile) != "missing"


def _extension_disabled(base: Path) -> bool:
    """Best-effort read of Chrome's stored extension state (0 = disabled)."""
    for name in ("Secure Preferences", "Preferences"):
        prefs = base / name
        if not prefs.is_file():
            continue
        try:
            payload = json.loads(prefs.read_text(encoding="utf-8", errors="ignore"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        extensions = payload.get("extensions")
        settings = extensions.get("settings") if isinstance(extensions, dict) else None
        entry = settings.get(CHROME_EXTENSION_ID) if isinstance(settings, dict) else None
        if not isinstance(entry, dict):
            continue
        if entry.get("disable_reasons"):
            return True
        state = entry.get("state")
        if isinstance(state, int):
            return state == 0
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


def profile_from_cmdline(cmdline: list[str] | tuple[str, ...]) -> str | None:
    """Extract ``--profile-directory=`` from one Chrome command line.

    psutil keeps ``--profile-directory=Profile 3`` as a single argument, so the
    value may contain spaces and must not be split on whitespace.
    """
    parts = [str(part) for part in cmdline]
    for index, part in enumerate(parts):
        lowered = part.casefold()
        if lowered.startswith("--profile-directory="):
            value = part.split("=", 1)[1].strip().strip("\"'")
            return value or None
        if lowered == "--profile-directory" and index + 1 < len(parts):
            value = parts[index + 1].strip().strip("\"'")
            return value or None
    return None


def _chrome_browser_cmdlines() -> list[list[str]]:
    """Command lines of Chrome browser processes (not renderer/GPU children)."""
    try:
        import psutil
    except Exception:  # pragma: no cover - psutil is a dependency
        return []
    commands: list[list[str]] = []
    for process in psutil.process_iter(["name", "cmdline"]):
        try:
            name = (process.info.get("name") or "").lower()
            if name not in {"chrome.exe", "chrome"}:
                continue
            cmdline = [str(part) for part in (process.info.get("cmdline") or [])]
        except Exception:
            continue
        if not cmdline or any(part.startswith("--type=") for part in cmdline):
            continue
        commands.append(cmdline)
    return commands


def running_profile_directories() -> set[str]:
    """Chrome profile directories that currently have a browser process."""
    found: set[str] = set()
    try:
        for cmdline in _chrome_browser_cmdlines():
            profile = profile_from_cmdline(cmdline)
            if profile:
                found.add(profile)
    except Exception:
        log.debug("could not inspect running Chrome processes", exc_info=True)
    return found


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


def _profile_names(user_data_dir: Path | None) -> dict[str, str]:
    """Directory name -> the display name Chrome shows in its profile menu."""
    if user_data_dir is None:
        return {}
    path = user_data_dir / "Local State"
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    profile = payload.get("profile")
    cache = profile.get("info_cache") if isinstance(profile, dict) else None
    if not isinstance(cache, dict):
        return {}
    names: dict[str, str] = {}
    for directory, entry in cache.items():
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if isinstance(name, str) and name.strip():
            names[str(directory)] = name.strip()
    return names


def list_profiles(info: ChromeInfo) -> list[ChromeProfile]:
    """Every real profile, with Chrome's display name and extension state."""
    names = _profile_names(info.user_data_dir)
    profiles: list[ChromeProfile] = []
    for directory in info.profiles:
        profiles.append(
            ChromeProfile(
                directory=directory,
                name=names.get(directory, ""),
                extension_state=info.extension_state(directory),
            )
        )
    return profiles


def resolve_profile(info: ChromeInfo, query: str) -> str:
    """Map a profile directory or display name to its directory name.

    Accepts ``Profile 3``, ``Default``, a display name such as ``iitj.ac.in``,
    or a unique fragment of either. Raises ``LookupError`` with the available
    profiles when the match is missing or ambiguous.
    """
    needle = (query or "").strip().casefold()
    if not needle:
        raise LookupError("a Chrome profile name is required")
    profiles = list_profiles(info)
    if not profiles:
        raise LookupError(f"no Chrome profiles were found under {info.user_data_dir or 'Chrome'}")

    exact = [
        profile
        for profile in profiles
        if needle in {profile.directory.casefold(), profile.name.casefold()}
    ]
    if len(exact) == 1:
        return exact[0].directory
    matches = exact or [
        profile
        for profile in profiles
        if needle in profile.directory.casefold() or needle in profile.name.casefold()
    ]
    if len(matches) == 1:
        return matches[0].directory
    available = "; ".join(profile.describe() for profile in profiles)
    if matches:
        raise LookupError(
            f"profile '{query}' is ambiguous; it matches "
            + ", ".join(profile.describe() for profile in matches)
            + f". Available profiles: {available}"
        )
    raise LookupError(f"no Chrome profile matched '{query}'. Available profiles: {available}")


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
        names = _profile_names(data_dir)
        described = [
            f"{directory} ({names[directory]})" if names.get(directory) else directory
            for directory in profiles
        ]
        parts.append(f"profiles={', '.join(described) or 'none'}")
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
    """(usable, human-readable status) for the Playwright browser extension."""
    if not info.ok:
        return False, "Chrome not detected"
    if not info.profile_path(profile):
        return False, f"profile '{profile}' not found"
    state = info.extension_state(profile)
    if state == "enabled":
        return True, f"Playwright Extension enabled in '{profile}'"
    if state == "disabled":
        return False, (
            f"Playwright Extension is installed but DISABLED in '{profile}'. "
            "Enable it at chrome://extensions."
        )
    return False, (
        f"Playwright Extension missing from '{profile}'. Install it from the Chrome Web Store "
        f"(id {CHROME_EXTENSION_ID}) while that profile is active."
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


__all__ = [
    "ChromeInfo",
    "ChromeProfile",
    "chrome_secure_preferences",
    "detect_chrome",
    "extension_status",
    "list_profiles",
    "resolve_profile",
]
