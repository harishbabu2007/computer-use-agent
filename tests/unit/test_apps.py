"""Allowlisted application launcher tests: no process is really started."""

from __future__ import annotations

from pathlib import Path

import pytest

from computer.chrome_detect import ChromeInfo
from computer.desktop import apps


class FakeProcess:
    pid = 4242


def fake_popen(monkeypatch) -> list[tuple[list[str], dict[str, object]]]:
    calls: list[tuple[list[str], dict[str, object]]] = []

    def popen(command: list[str], **kwargs: object) -> FakeProcess:
        calls.append((command, kwargs))
        return FakeProcess()

    monkeypatch.setattr(apps.subprocess, "Popen", popen)
    return calls


def fake_chrome(monkeypatch, tmp_path: Path) -> Path:
    executable = tmp_path / "chrome.exe"
    executable.write_text("", encoding="utf-8")
    info = ChromeInfo(ok=True, detail="test Chrome", executable=executable)
    monkeypatch.setattr(apps, "detect_chrome", lambda **_: info)
    return executable


def test_application_names_are_the_allowlist():
    assert apps.application_names() == [
        "chrome",
        "notepad",
        "explorer",
        "calculator",
        "paint",
        "vscode",
    ]


def test_unknown_application_is_rejected(monkeypatch):
    calls = fake_popen(monkeypatch)

    with pytest.raises(FileNotFoundError) as excinfo:
        apps.launch("definitely-not-installed-xyz")

    assert "was not found" in str(excinfo.value)
    assert calls == []


def test_any_executable_path_can_be_started(monkeypatch, tmp_path):
    calls = fake_popen(monkeypatch)
    executable = tmp_path / "MyTool.exe"
    executable.write_text("", encoding="utf-8")

    launched = apps.launch(str(executable))

    assert launched.app == str(executable)
    assert launched.executable == str(executable)
    assert launched.arguments == []
    assert calls[0][0] == [str(executable)]


def test_start_menu_app_resolves_target_and_arguments(monkeypatch, tmp_path):
    calls = fake_popen(monkeypatch)
    executable = tmp_path / "WINWORD.EXE"
    executable.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        apps, "_start_menu_target", lambda raw: (executable, ["/n"]) if raw == "Word" else None
    )

    launched = apps.launch("Word")

    assert launched.app == "Word"
    assert launched.executable == str(executable)
    assert launched.arguments == ["/n"]
    assert calls[0][0] == [str(executable), "/n"]


def test_bare_exe_name_resolves_via_app_paths_registry(monkeypatch, tmp_path):
    calls = fake_popen(monkeypatch)
    executable = tmp_path / "WINWORD.EXE"
    executable.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        apps,
        "_registry_app_path",
        lambda name: executable if name.casefold() == "winword.exe" else None,
    )

    launched = apps.launch("winword.exe")

    assert launched.executable == str(executable)
    assert calls[0][0] == [str(executable)]


def test_google_chrome_alias_is_treated_as_chrome():
    assert apps.is_chrome_application("Google Chrome")
    assert apps.is_chrome_application("chrome")
    assert not apps.is_chrome_application("Word")


def test_chrome_opens_the_requested_profile(monkeypatch, tmp_path):
    calls = fake_popen(monkeypatch)
    executable = fake_chrome(monkeypatch, tmp_path)

    launched = apps.launch("chrome", profile="Profile 3", chrome_executable=executable)

    assert launched.app == "chrome"
    assert launched.pid == 4242
    assert launched.arguments == ["--profile-directory=Profile 3", "--new-window"]
    command, kwargs = calls[0]
    assert command == [str(executable), "--profile-directory=Profile 3", "--new-window"]
    assert kwargs["stdin"] is apps.subprocess.DEVNULL


def test_chrome_accepts_a_url_in_the_new_window(monkeypatch, tmp_path):
    calls = fake_popen(monkeypatch)
    executable = fake_chrome(monkeypatch, tmp_path)

    apps.launch(
        "chrome",
        profile="Default",
        url="https://classroom.google.com/",
        chrome_executable=executable,
    )

    assert calls[0][0][-1] == "https://classroom.google.com/"


def test_chrome_rejects_a_smuggled_switch(monkeypatch, tmp_path):
    calls = fake_popen(monkeypatch)
    executable = fake_chrome(monkeypatch, tmp_path)

    with pytest.raises(ValueError) as excinfo:
        apps.launch(
            "chrome",
            profile='Default" --load-extension=C:\\evil',
            chrome_executable=executable,
        )

    assert "invalid Chrome profile directory" in str(excinfo.value)
    assert calls == []


def test_chrome_rejects_non_web_urls(monkeypatch, tmp_path):
    calls = fake_popen(monkeypatch)
    executable = fake_chrome(monkeypatch, tmp_path)

    with pytest.raises(ValueError) as excinfo:
        apps.launch(
            "chrome", url="file:///C:/Windows/System32/calc.exe", chrome_executable=executable
        )

    assert "invalid URL" in str(excinfo.value)
    assert calls == []


def test_profile_is_chrome_only(monkeypatch):
    calls = fake_popen(monkeypatch)

    with pytest.raises(ValueError) as excinfo:
        apps.launch("notepad", profile="Default")

    assert "only apply to Chrome" in str(excinfo.value)
    assert calls == []


def test_notepad_is_resolved_and_started(monkeypatch, tmp_path):
    calls = fake_popen(monkeypatch)
    executable = tmp_path / "notepad.exe"
    executable.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        apps, "_system_executable", lambda name: executable if name == "notepad.exe" else None
    )

    launched = apps.launch("notepad")

    assert launched.arguments == []
    assert calls[0][0] == [str(executable)]


def test_vscode_opens_a_new_window(monkeypatch, tmp_path):
    calls = fake_popen(monkeypatch)
    executable = tmp_path / "Code.exe"
    executable.write_text("", encoding="utf-8")
    monkeypatch.setattr(apps, "_vscode_executable", lambda: executable)

    launched = apps.launch("vscode")

    assert launched.app == "vscode"
    assert launched.arguments == ["--new-window"]
    assert calls[0][0] == [str(executable), "--new-window"]


def test_missing_vscode_explains_itself(monkeypatch):
    calls = fake_popen(monkeypatch)
    monkeypatch.setattr(apps, "_vscode_executable", lambda: None)

    with pytest.raises(FileNotFoundError) as excinfo:
        apps.launch("vscode")

    assert "Visual Studio Code" in str(excinfo.value)
    assert calls == []


def test_missing_system_application_explains_itself(monkeypatch):
    fake_popen(monkeypatch)
    monkeypatch.setattr(apps, "_system_executable", lambda _: None)

    with pytest.raises(FileNotFoundError) as excinfo:
        apps.launch("paint")

    assert "mspaint.exe" in str(excinfo.value)


def test_missing_chrome_explains_itself(monkeypatch):
    fake_popen(monkeypatch)
    monkeypatch.setattr(
        apps, "detect_chrome", lambda **_: ChromeInfo(ok=False, detail="chrome.exe not found")
    )

    with pytest.raises(FileNotFoundError) as excinfo:
        apps.launch("chrome")

    assert "CHROME_EXECUTABLE_PATH" in str(excinfo.value)
