"""Windows application launcher for any installed app.

The agent still has no shell and no free-form command line: this module only
starts programs with an argument vector, never through ``cmd /c``. Users can
open any application by Start Menu name, executable name on PATH, registry App
Path, or full path to an ``.exe``; a few friendly aliases (chrome, notepad,
explorer, calculator, paint, vscode) have dedicated resolution so Chrome can be
opened in a chosen profile for Playwright.

Chrome is always started from the real installation, optionally in a named
Chrome profile, so Playwright can attach to that profile afterwards. That is
the "open through Windows, then drive with Playwright" flow: Windows owns the
process and the window, Playwright only speaks to its tabs.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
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

_ALIASES: Mapping[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "notepad": "notepad",
    "explorer": "explorer",
    "file explorer": "explorer",
    "calculator": "calculator",
    "calc": "calculator",
    "paint": "paint",
    "mspaint": "paint",
    "vscode": "vscode",
    "vs code": "vscode",
    "visual studio code": "vscode",
    "code": "vscode",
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
    """Well-known aliases accepted by ``launch`` (any other app name also works)."""
    return list(APPLICATIONS)


def is_chrome_application(app: str) -> bool:
    """True when ``app`` names Chrome (including the 'Google Chrome' alias)."""
    return _ALIASES.get((app or "").strip().casefold()) == "chrome"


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


def _registry_app_path(name: str) -> Path | None:
    """Look up an executable registered under App Paths (Word, Excel, ...)."""
    try:
        import winreg
    except ImportError:  # pragma: no cover - non-Windows fallback
        return None
    executable_name = name if name.casefold().endswith(".exe") else f"{name}.exe"
    locations = (
        (
            winreg.HKEY_LOCAL_MACHINE,
            rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{executable_name}",
        ),
        (
            winreg.HKEY_CURRENT_USER,
            rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{executable_name}",
        ),
        (
            winreg.HKEY_LOCAL_MACHINE,
            rf"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\App Paths\{executable_name}",
        ),
    )
    for root, key_path in locations:
        try:
            with winreg.OpenKey(root, key_path) as key:
                value, _ = winreg.QueryValueEx(key, None)
        except OSError:
            continue
        expanded = os.path.expandvars(str(value).strip().strip('"'))
        candidate = Path(expanded)
        if candidate.is_file():
            return candidate
    return None


def _start_menu_roots() -> list[Path]:
    roots: list[Path] = []
    for env_name in ("ProgramData", "APPDATA"):
        base = os.environ.get(env_name)
        if not base:
            continue
        programs = Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        if programs.is_dir():
            roots.append(programs)
    return roots


def _split_shortcut_args(raw: str) -> list[str]:
    if not raw.strip():
        return []
    try:
        parts = shlex.split(raw, posix=False)
    except ValueError:
        parts = raw.split()
    return [part.strip('"') for part in parts if part.strip('"')]


def _resolve_shortcut(lnk: Path) -> tuple[Path, list[str]] | None:
    """Resolve a .lnk to its target executable and literal shortcut arguments."""
    try:
        import win32com.client

        shell = win32com.client.Dispatch("WScript.Shell")
        shortcut = shell.CreateShortcut(str(lnk))
        target = (shortcut.TargetPath or "").strip().strip('"')
        arguments = _split_shortcut_args(shortcut.Arguments or "")
    except Exception:
        log.debug("could not resolve shortcut %s", lnk, exc_info=True)
        return None
    if not target:
        return None
    executable = Path(os.path.expandvars(target))
    if not executable.is_file():
        return None
    return executable, arguments


def _start_menu_target(raw: str) -> tuple[Path, list[str]] | None:
    """Find a Start Menu shortcut matching a friendly app name."""
    needle = raw.strip().strip('"').casefold()
    if needle.endswith(".lnk"):
        needle = needle[:-4]
    if needle.endswith(".exe"):
        needle = needle[:-4]
    if not needle:
        return None
    exact: list[Path] = []
    partial: list[tuple[int, str, Path]] = []
    for root in _start_menu_roots():
        try:
            for lnk in root.rglob("*.lnk"):
                stem = lnk.stem.casefold()
                if stem == needle:
                    exact.append(lnk)
                elif needle in stem:
                    partial.append((len(stem), str(lnk).casefold(), lnk))
        except OSError:
            continue
    for lnk in sorted(exact, key=lambda path: str(path).casefold()):
        target = _resolve_shortcut(lnk)
        if target is not None:
            return target
    for _, _, lnk in sorted(partial):
        target = _resolve_shortcut(lnk)
        if target is not None:
            return target
    return None


def _resolve_application(raw: str) -> tuple[Path, list[str]]:
    """Resolve an arbitrary app name/path to an executable and its arguments."""
    cleaned = raw.strip().strip('"')
    if not cleaned:
        raise ValueError("application name must not be empty")
    expanded = os.path.expandvars(os.path.expanduser(cleaned))
    has_separator = any(sep in expanded for sep in ("\\", "/"))
    looks_like_path = has_separator or expanded.casefold().endswith(".exe")
    if looks_like_path:
        candidate = Path(expanded)
        if candidate.is_file():
            return candidate, []
        found = shutil.which(expanded)
        if found:
            return Path(found), []
        if has_separator:
            raise FileNotFoundError(f"application executable not found: '{raw}'")

    for candidate_name in (expanded, f"{expanded}.exe"):
        found = shutil.which(candidate_name)
        if found:
            return Path(found), []
    registered = _registry_app_path(expanded)
    if registered is not None:
        return registered, []
    shortcut = _start_menu_target(expanded)
    if shortcut is not None:
        return shortcut
    raise FileNotFoundError(
        f"application '{raw}' was not found on this machine. Use a Start Menu app "
        "name (for example 'Word' or 'Spotify'), an executable on PATH (for "
        "example 'winword.exe'), or the full path to an .exe file."
    )


def launch(
    app: str,
    *,
    profile: str | None = None,
    url: str | None = None,
    chrome_executable: Path | None = None,
) -> LaunchedApplication:
    """Start any installed application and return what was started."""
    raw = (app or "").strip()
    if not raw:
        raise ValueError("application name must not be empty")
    canonical = _ALIASES.get(raw.casefold())
    if (profile or url) and canonical != "chrome":
        raise ValueError("'profile' and 'url' only apply to Chrome")

    arguments: list[str] = []
    display = raw
    if canonical == "chrome":
        executable = _chrome_executable(chrome_executable)
        display = APPLICATIONS["chrome"]
        if profile:
            directory = _validate_profile(profile)
            arguments.append(f"--profile-directory={directory}")
        arguments.append("--new-window")
        if url:
            arguments.append(_validate_url(url))
    elif canonical == "vscode":
        found_code = _vscode_executable()
        if found_code is None:
            raise FileNotFoundError(
                "Visual Studio Code (Code.exe) was not found on this machine; "
                "install VS Code or add it to PATH"
            )
        executable = found_code
        display = APPLICATIONS["vscode"]
        arguments.append("--new-window")
    elif canonical in _SYSTEM_EXECUTABLES:
        executable_name = _SYSTEM_EXECUTABLES[canonical]
        found = _system_executable(executable_name)
        if found is None:
            raise FileNotFoundError(
                f"{APPLICATIONS[canonical]} ({executable_name}) was not found on this machine"
            )
        executable = found
        display = APPLICATIONS[canonical]
    else:
        executable, shortcut_args = _resolve_application(raw)
        arguments.extend(shortcut_args)
        display = raw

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
        raise OSError(f"could not start {display}: {exc}") from exc

    detail = f"started {display}"
    if profile:
        detail += f" in profile '{profile.strip()}'"
    app_name = canonical or raw
    log.info("opened application '%s' (%s)", app_name, " ".join(command))
    return LaunchedApplication(
        app=app_name,
        executable=str(executable),
        arguments=arguments,
        pid=process.pid,
        detail=detail,
    )


__all__ = ["APPLICATIONS", "application_names", "is_chrome_application", "launch"]
