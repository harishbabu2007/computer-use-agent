"""Allowlisted Windows application launcher.

The agent has no shell and no free-form command line. This module is the only
place that starts a program, and it only accepts the short allowlist below.

Chrome is always started from the real installation, optionally in a named
Chrome profile, so Playwright can attach to that profile afterwards. That is
the "open through Windows, then drive with Playwright" flow: Windows owns the
process and the window, Playwright only speaks to its tabs.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

from computer.chrome_detect import detect_chrome
from computer.types import LaunchedApplication

log = logging.getLogger("agent.desktop.apps")

APPLICATIONS: Mapping[str, str] = {
    "chrome": "Google Chrome",
    "notepad": "Notepad",
    "explorer": "File Explorer",
    "calculator": "Calculator",
    "paint": "Paint",
    "vscode": "Visual Studio Code",
}

_SYSTEM_EXECUTABLES: Mapping[str, str] = {
    "notepad": "notepad.exe",
    "explorer": "explorer.exe",
    "calculator": "calc.exe",
    "paint": "mspaint.exe",
}

# Chrome profile directories are simple names ("Default", "Profile 3"). Reject
# anything that could smuggle a second command-line switch.
_PROFILE_PATTERN = re.compile(r"^[A-Za-z0-9 ._-]{1,64}$")
_URL_PATTERN = re.compile(r"^(?:https?://|about:)[^\s<>\"']*$", re.IGNORECASE)


def application_names() -> list[str]:
    """Names accepted by ``launch``, for tool descriptions and error messages."""
    return list(APPLICATIONS)


def _creation_flags() -> int:
    # Detach the started application from the agent's console so closing the
    # CLI never takes Notepad or Chrome with it.
    return getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )


def _system_executable(name: str) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found)
    windir = os.environ.get("WINDIR") or os.environ.get("SYSTEMROOT") or r"C:\Windows"
    candidate = Path(windir) / "System32" / name
    return candidate if candidate.is_file() else None


def _vscode_executable() -> Path | None:
    """Locate the real Visual Studio Code executable (user or system install)."""
    candidates: list[Path] = []
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(Path(local) / "Programs" / "Microsoft VS Code" / "Code.exe")
    for env_name in ("ProgramFiles", "ProgramFiles(x86)"):
        base = os.environ.get(env_name)
        if base:
            candidates.append(Path(base) / "Microsoft VS Code" / "Code.exe")
    found = shutil.which("Code.exe")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _chrome_executable(explicit: Path | None) -> Path:
    info = detect_chrome(explicit_path=explicit)
    if info.ok and info.executable is not None:
        return info.executable
    raise FileNotFoundError(
        "real Google Chrome was not found"
        + (f": {info.detail}" if info.detail else "")
        + ". Set CHROME_EXECUTABLE_PATH to chrome.exe."
    )


def _validate_profile(profile: str) -> str:
    cleaned = profile.strip()
    if not _PROFILE_PATTERN.match(cleaned):
        raise ValueError(
            f"invalid Chrome profile directory '{profile}': use the directory name "
            "from browser_list_profiles, for example 'Default' or 'Profile 3'"
        )
    return cleaned


def _validate_url(url: str) -> str:
    cleaned = url.strip()
    if not _URL_PATTERN.match(cleaned):
        raise ValueError(
            f"invalid URL '{url}': only http://, https:// and about: URLs can be opened"
        )
    return cleaned


def launch(
    app: str,
    *,
    profile: str | None = None,
    url: str | None = None,
    chrome_executable: Path | None = None,
) -> LaunchedApplication:
    """Start one allowlisted application and return what was started."""
    name = (app or "").strip().lower()
    if name not in APPLICATIONS:
        raise ValueError(
            f"'{app}' is not on the allowed application list; choose one of: "
            + ", ".join(APPLICATIONS)
        )
    if name != "chrome" and (profile or url):
        raise ValueError("'profile' and 'url' only apply to Chrome")

    arguments: list[str] = []
    if name == "chrome":
        executable = _chrome_executable(chrome_executable)
        if profile:
            directory = _validate_profile(profile)
            arguments.append(f"--profile-directory={directory}")
        arguments.append("--new-window")
        if url:
            arguments.append(_validate_url(url))
    elif name == "vscode":
        found_code = _vscode_executable()
        if found_code is None:
            raise FileNotFoundError(
                "Visual Studio Code (Code.exe) was not found on this machine; "
                "install VS Code or add it to PATH"
            )
        executable = found_code
        arguments.append("--new-window")
    else:
        executable_name = _SYSTEM_EXECUTABLES[name]
        found = _system_executable(executable_name)
        if found is None:
            raise FileNotFoundError(
                f"{APPLICATIONS[name]} ({executable_name}) was not found on this machine"
            )
        executable = found

    command = [str(executable), *arguments]
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=_creation_flags(),
        )
    except OSError as exc:
        raise OSError(f"could not start {APPLICATIONS[name]}: {exc}") from exc

    detail = f"started {APPLICATIONS[name]}"
    if profile:
        detail += f" in profile '{profile.strip()}'"
    log.info("opened application '%s' (%s)", name, " ".join(command))
    return LaunchedApplication(
        app=name,
        executable=str(executable),
        arguments=arguments,
        pid=process.pid,
        detail=detail,
    )


__all__ = ["APPLICATIONS", "application_names", "launch"]
