"""Startup diagnostics, exposed as `doctor` and reused by the CLI banner."""

from __future__ import annotations

import platform
import sqlite3
import sys
import warnings
from dataclasses import dataclass

from rich.console import Console
from rich.table import Table

from config.settings import Settings


@dataclass(slots=True)
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str


def _check_python() -> Check:
    ok = sys.version_info[:2] == (3, 12)
    return Check(
        "Python",
        "ok" if ok else "warn",
        f"{platform.python_version()} ({sys.executable})" + ("" if ok else " — target is 3.12"),
    )


def _check_platform() -> Check:
    if sys.platform == "win32":
        return Check("Platform", "ok", f"Windows {platform.release()} ({platform.version()})")
    return Check("Platform", "fail", f"{platform.system()} — desktop control requires Windows 11")


def _check_paths(settings: Settings) -> Check:
    try:
        settings.prepare_directories()
        probe = settings.data_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return Check("Directories", "ok", f"data={settings.data_dir} logs={settings.log_dir}")
    except OSError as exc:
        return Check("Directories", "fail", f"cannot write: {exc}")


def _check_database(settings: Settings) -> Check:
    try:
        conn = sqlite3.connect(settings.db_path)
        try:
            version = conn.execute("select sqlite_version()").fetchone()[0]
            conn.execute("pragma journal_mode=wal").fetchone()
        finally:
            conn.close()
        return Check("SQLite", "ok", f"{version} at {settings.db_path}")
    except sqlite3.Error as exc:
        return Check("SQLite", "fail", str(exc))


def _check_free_llm(settings: Settings) -> Check:
    return Check(
        "FreeLLMAPI",
        "warn",
        f"configured for {settings.freellmapi_base_url} (model={settings.freellmapi_model}); "
        "run 'doctor --online' to test connectivity",
    )


def _check_gemini(settings: Settings) -> Check:
    return Check(
        "Gemini",
        "warn",
        f"configured model={settings.gemini_model} fallback={settings.gemini_fallback_model}; "
        "run 'doctor --online' to test connectivity",
    )


def run_checks(settings: Settings) -> list[Check]:
    checks = [
        _check_python(),
        _check_platform(),
        _check_paths(settings),
        _check_database(settings),
        _check_free_llm(settings),
        _check_gemini(settings),
    ]
    if sys.platform == "win32":
        checks.extend(_windows_checks(settings))
    return checks


def _windows_checks(settings: Settings) -> list[Check]:
    from computer.chrome_detect import detect_chrome
    from computer.desktop.probe import probe_desktop

    checks: list[Check] = []
    with warnings.catch_warnings():
        # pywinauto prints this to stderr while importing on some systems.
        warnings.filterwarnings("ignore", message="Revert to STA COM threading mode")
        desktop = probe_desktop()
    checks.append(
        Check(
            "Desktop automation",
            "ok" if desktop.ok else "fail",
            desktop.detail,
        )
    )

    chrome = detect_chrome(
        explicit_path=settings.chrome_executable_path,
        user_data_dir=settings.chrome_user_data_dir,
    )
    if not chrome.ok:
        checks.append(Check("Chrome", "fail", chrome.detail))
    else:
        ext = chrome.extension_installed(settings.chrome_profile_dir)
        checks.append(
            Check(
                "Chrome",
                "ok" if ext or settings.chrome_connection_mode != "extension" else "warn",
                chrome.detail
                + (
                    f"; Playwright Extension installed in '{settings.chrome_profile_dir}'"
                    if ext
                    else f"; Playwright Extension NOT installed in '{settings.chrome_profile_dir}'"
                    " (required for extension mode)"
                ),
            )
        )
    return checks


def render_checks(checks: list[Check], console: Console | None = None) -> None:
    console = console or Console()
    table = Table(title="Environment doctor", show_lines=False)
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Detail", overflow="fold")
    colours = {"ok": "green", "warn": "yellow", "fail": "red"}
    for check in checks:
        table.add_row(check.name, f"[{colours[check.status]}]{check.status}[/]", check.detail)
    console.print(table)


def has_failures(checks: list[Check]) -> bool:
    return any(c.status == "fail" for c in checks)


def doctor(settings: Settings, *, online: bool = False) -> int:
    checks = run_checks(settings)
    if online:
        checks.extend(_online_checks(settings))
    render_checks(checks)
    return 1 if has_failures(checks) else 0


def _online_checks(settings: Settings) -> list[Check]:
    import asyncio

    from models.factory import build_providers
    from models.router import ModelRouter

    async def probe() -> list[Check]:
        providers = build_providers(settings)
        router = ModelRouter(providers, settings=settings)
        results: list[Check] = []
        for provider in providers.values():
            health = await provider.health_check()
            results.append(
                Check(
                    f"{provider.name} health",
                    "ok" if health.ok else "fail",
                    health.detail,
                )
            )
        await router.aclose()
        return results

    try:
        return asyncio.run(probe())
    except Exception as exc:  # pragma: no cover - network diagnostics path
        return [Check("Online checks", "fail", str(exc))]


__all__ = ["Check", "doctor", "has_failures", "render_checks", "run_checks"]
