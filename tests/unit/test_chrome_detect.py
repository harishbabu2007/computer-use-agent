"""Chrome discovery: profile listing and Playwright Extension state.

These tests build throwaway Chrome user-data directories; they never touch the
real installation.
"""

from __future__ import annotations

import json
from pathlib import Path

from computer.chrome_detect import ChromeInfo, extension_status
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
