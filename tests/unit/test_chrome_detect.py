"""Chrome discovery: profile listing and Playwright Extension state.

These tests build throwaway Chrome user-data directories; they never touch the
real installation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from computer.chrome_detect import (
    ChromeInfo,
    extension_status,
    list_profiles,
    profile_from_cmdline,
    resolve_profile,
    running_profile_directories,
)
from config.defaults import CHROME_EXTENSION_ID


def _info(tmp_path: Path) -> ChromeInfo:
    return ChromeInfo(
        ok=True,
        detail="test Chrome",
        executable=Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
        user_data_dir=tmp_path,
        profiles=["Default"],
    )


def _profile(tmp_path: Path) -> Path:
    profile = tmp_path / "Default"
    profile.mkdir(parents=True, exist_ok=True)
    return profile


def _write_preferences(profile: Path, payload: dict, *, name: str = "Secure Preferences") -> None:
    (profile / name).write_text(json.dumps(payload), encoding="utf-8")


def _extension_settings(
    state: int | None = None, *, disable_reasons: list[int] | None = None
) -> dict:
    entry: dict[str, object] = {}
    if state is not None:
        entry["state"] = state
    if disable_reasons is not None:
        entry["disable_reasons"] = disable_reasons
    return {"extensions": {"settings": {CHROME_EXTENSION_ID: entry}}}


# ---------------------------------------------------------------------------
# Extension state
# ---------------------------------------------------------------------------


def test_extension_is_missing_without_files_or_preferences(tmp_path):
    _profile(tmp_path)
    info = _info(tmp_path)

    assert info.extension_state("Default") == "missing"
    assert info.extension_installed("Default") is False


def test_extension_is_enabled_when_its_directory_exists(tmp_path):
    extension = _profile(tmp_path) / "Extensions" / CHROME_EXTENSION_ID / "1.0_0"
    extension.mkdir(parents=True)
    info = _info(tmp_path)

    assert info.extension_state("Default") == "enabled"
    assert info.extension_installed("Default") is True


def test_extension_is_enabled_when_preferences_only_mention_it(tmp_path):
    _write_preferences(_profile(tmp_path), _extension_settings(state=1))

    assert _info(tmp_path).extension_state("Default") == "enabled"


def test_extension_is_disabled_when_chrome_records_state_zero(tmp_path):
    profile = _profile(tmp_path)
    (profile / "Extensions" / CHROME_EXTENSION_ID / "1.0_0").mkdir(parents=True)
    _write_preferences(profile, _extension_settings(state=0))

    inf = _info(tmp_path)
    assert inf.extension_state("Default") == "disabled"
    # Installed, but not usable.
    assert inf.extension_installed("Default") is True
    usable, detail = extension_status(inf, "Default")
    assert usable is False
    assert "DISABLED" in detail and "chrome://extensions" in detail


def test_extension_is_disabled_when_disable_reasons_are_present(tmp_path):
    profile = _profile(tmp_path)
    (profile / "Extensions" / CHROME_EXTENSION_ID / "1.0_0").mkdir(parents=True)
    _write_preferences(profile, _extension_settings(disable_reasons=[1]))

    assert _info(tmp_path).extension_state("Default") == "disabled"


def test_corrupt_preferences_do_not_crash_discovery(tmp_path):
    profile = _profile(tmp_path)
    (profile / "Secure Preferences").write_text("{not json", encoding="utf-8")
    (profile / "Preferences").write_text("{also not json", encoding="utf-8")

    assert _info(tmp_path).extension_state("Default") == "missing"


def test_extension_status_explains_missing_install(tmp_path):
    _profile(tmp_path)
    usable, detail = extension_status(_info(tmp_path), "Default")

    assert usable is False
    assert "missing" in detail.lower()
    assert CHROME_EXTENSION_ID in detail


# ---------------------------------------------------------------------------
# Profile discovery and selection
# ---------------------------------------------------------------------------


def _make_profile(tmp_path: Path, directory: str, *, extension: bool = False) -> Path:
    profile = tmp_path / directory
    profile.mkdir(parents=True, exist_ok=True)
    _write_preferences(profile, {})
    if extension:
        (profile / "Extensions" / CHROME_EXTENSION_ID / "1.0_0").mkdir(parents=True)
    return profile


def _write_local_state(tmp_path: Path, names: dict[str, str]) -> None:
    cache = {directory: {"name": name} for directory, name in names.items()}
    (tmp_path / "Local State").write_text(
        json.dumps({"profile": {"info_cache": cache}}), encoding="utf-8"
    )


def _multi_info(tmp_path: Path, profiles: list[str]) -> ChromeInfo:
    return ChromeInfo(ok=True, detail="test Chrome", user_data_dir=tmp_path, profiles=profiles)


def test_list_profiles_uses_chrome_display_names(tmp_path):
    _make_profile(tmp_path, "Default")
    _make_profile(tmp_path, "Profile 3", extension=True)
    _write_local_state(tmp_path, {"Default": "Person 1", "Profile 3": "iitj.ac.in"})

    profiles = list_profiles(_multi_info(tmp_path, ["Default", "Profile 3"]))

    assert [entry.directory for entry in profiles] == ["Default", "Profile 3"]
    assert [entry.name for entry in profiles] == ["Person 1", "iitj.ac.in"]
    # Default has the extension recorded nowhere; Profile 3 has its directory.
    assert [entry.extension_state for entry in profiles] == ["missing", "enabled"]
    assert profiles[1].label == "iitj.ac.in"
    assert "Profile 3 — iitj.ac.in" in profiles[1].describe()


def test_resolve_profile_accepts_directory_display_name_and_fragment(tmp_path):
    _make_profile(tmp_path, "Default")
    _make_profile(tmp_path, "Profile 3")
    _write_local_state(tmp_path, {"Default": "Person 1", "Profile 3": "iitj.ac.in"})
    info = _multi_info(tmp_path, ["Default", "Profile 3"])

    assert resolve_profile(info, "Profile 3") == "Profile 3"
    assert resolve_profile(info, "iitj.ac.in") == "Profile 3"
    assert resolve_profile(info, "IITJ") == "Profile 3"
    assert resolve_profile(info, "default") == "Default"
    assert resolve_profile(info, "person 1") == "Default"


def test_resolve_profile_without_local_state_uses_directories(tmp_path):
    _make_profile(tmp_path, "Default")
    _make_profile(tmp_path, "Profile 2")

    assert resolve_profile(_multi_info(tmp_path, ["Default", "Profile 2"]), "Profile 2") == (
        "Profile 2"
    )


def test_resolve_profile_rejects_an_ambiguous_fragment(tmp_path):
    _make_profile(tmp_path, "Profile 1")
    _make_profile(tmp_path, "Profile 2")
    _write_local_state(tmp_path, {"Profile 1": "Work laptop", "Profile 2": "Work desktop"})

    with pytest.raises(LookupError) as excinfo:
        resolve_profile(_multi_info(tmp_path, ["Profile 1", "Profile 2"]), "work")

    message = str(excinfo.value)
    assert "ambiguous" in message
    assert "Work laptop" in message and "Work desktop" in message


def test_resolve_profile_unknown_name_lists_available_profiles(tmp_path):
    _make_profile(tmp_path, "Default")
    _make_profile(tmp_path, "Profile 3")
    _write_local_state(tmp_path, {"Default": "Person 1", "Profile 3": "iitj.ac.in"})

    with pytest.raises(LookupError) as excinfo:
        resolve_profile(_multi_info(tmp_path, ["Default", "Profile 3"]), "college")

    message = str(excinfo.value)
    assert "no Chrome profile matched 'college'" in message
    assert "iitj.ac.in" in message
    assert "Profile 3" in message


def test_resolve_profile_without_any_profiles_explains_itself(tmp_path):
    with pytest.raises(LookupError) as excinfo:
        resolve_profile(_multi_info(tmp_path, []), "Default")

    assert "no Chrome profiles" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Running browsers
# ---------------------------------------------------------------------------


def test_profile_from_cmdline_handles_spaces_and_quotes():
    assert (
        profile_from_cmdline(["chrome.exe", "--profile-directory=Profile 3", "--new-window"])
        == "Profile 3"
    )
    assert profile_from_cmdline(["chrome.exe", "--profile-directory", "Default"]) == "Default"
    assert profile_from_cmdline(["chrome.exe", '--profile-directory="Profile 1"']) == "Profile 1"
    assert profile_from_cmdline(["chrome.exe", "--type=renderer"]) is None
    assert profile_from_cmdline([]) is None


def test_running_profile_directories_reads_the_browser_processes(monkeypatch):
    commands = [
        ["chrome.exe", "--profile-directory=Profile 3", "--source-shortcut-location=taskbar"],
        ["chrome.exe", "--profile-directory=Default"],
        ["chrome.exe", "--profile-directory=Profile 3"],
        ["chrome.exe"],
    ]
    monkeypatch.setattr("computer.chrome_detect._chrome_browser_cmdlines", lambda: commands)

    assert running_profile_directories() == {"Default", "Profile 3"}
