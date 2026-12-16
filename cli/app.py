"""Typer entrypoint: `computer-use-agent` (or `python main.py`).

Commands:
  (default)      interactive shell
  chat           same, explicitly
  run "task"     one-shot task, exit code 0 only on success
  sessions       list stored conversations
  doctor         environment diagnostics; --online probes both providers
"""

from __future__ import annotations

import asyncio
import logging
import warnings
from contextlib import suppress

import typer
from rich.console import Console

from agent.hooks import AgentHooks, TaskResult
from cli.doctor import doctor as run_doctor
from cli.interface import InteractiveShell
from cli.maintenance import purge_screenshots
from cli.render import Renderer
from cli.runtime import Runtime, build_runtime
from config.settings import ConfigError, Settings, load_settings
from logsetup.setup import setup_logging

log = logging.getLogger("agent.cli")

app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    invoke_without_command=True,
    help="Local computer-use agent for Windows 11 and Google Chrome.",
)


def _settings_or_exit() -> Settings:
    try:
        return load_settings()
    except ConfigError as exc:
        Console(stderr=True).print(str(exc), style="red")
        raise typer.Exit(code=2) from exc


def _prepare(settings: Settings) -> None:
    settings.prepare_directories()
    setup_logging(settings, console=False)
    # pywinauto emits this on import after comtypes has initialised COM.
    warnings.filterwarnings(
        "ignore", message="Revert to STA COM threading mode", category=UserWarning
    )
    purge = purge_screenshots(settings)
    if purge.touched_anything:
        log.info(
            "purged %d old screenshot(s), %d MB freed",
            purge.deleted,
            purge.bytes_freed // (1024 * 1024),
        )


def with_suppress_close(runtime: Runtime) -> None:
    with suppress(Exception):
        asyncio.run(runtime.aclose())


def _launch_chat() -> None:
    settings = _settings_or_exit()
    _prepare(settings)
    renderer = Renderer()
    try:
        runtime = build_runtime(settings)
    except Exception as exc:
        log.exception("could not initialise the runtime")
        renderer.error(f"Could not start the agent: {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc

    try:
        shell = InteractiveShell(runtime, renderer)
    except Exception as exc:
        log.exception("could not start the interactive shell")
        renderer.error(f"Could not start the shell: {type(exc).__name__}: {exc}")
        with_suppress_close(runtime)
        raise typer.Exit(code=1) from exc

    try:
        shell.run()
    except KeyboardInterrupt:
        renderer.info("Interrupted. Bye.")
    except Exception as exc:
        log.exception("interactive shell failed")
        renderer.error(f"Shell failed: {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        shell.shutdown()


async def _one_shot(settings: Settings, task: str, renderer: Renderer) -> TaskResult:
    runtime = build_runtime(settings)
    hooks = AgentHooks(
        on_text=renderer.stream,
        on_status=renderer.status,
        on_tool_call=renderer.tool_call,
        on_tool_result=renderer.tool_result,
        on_screenshot=renderer.screenshot,
        confirm=_confirm_async,
    )
    try:
        result = await runtime.run(task, hooks)
    finally:
        await runtime.aclose()
    renderer.newline()
    renderer.result(result)
    return result


async def _confirm_async(prompt: str) -> bool:
    # One-shot runs own the terminal; blocking input is safe here.
    return bool(typer.confirm(prompt, default=False))


@app.callback()
def root(ctx: typer.Context) -> None:
    """Start the interactive shell when no subcommand is given."""
    if ctx.invoked_subcommand is None:
        _launch_chat()


@app.command()
def chat() -> None:
    """Start the interactive shell."""
    _launch_chat()


@app.command()
def run(
    task: str = typer.Argument(..., help="Task for the agent, in quotes."),
) -> None:
    """Run one task and exit."""
    settings = _settings_or_exit()
    _prepare(settings)
    renderer = Renderer()
    try:
        result = asyncio.run(_one_shot(settings, task, renderer))
    except KeyboardInterrupt:
        renderer.error("Interrupted.")
        raise typer.Exit(code=130) from None
    except Exception as exc:
        log.exception("one-shot task failed")
        renderer.error(f"Task failed: {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc
    raise typer.Exit(code=0 if result.success else 1)


@app.command()
def sessions() -> None:
    """List stored conversations."""
    settings = _settings_or_exit()
    settings.prepare_directories()
    from memory.database import Database
    from memory.session_manager import SessionManager

    database = Database(settings.db_path)
    database.connect()
    try:
        manager = SessionManager(database)
        renderer = Renderer()
        active = manager.get_active()
        renderer.sessions_table(manager.list(), active.session_id)
    finally:
        database.close()


@app.command()
def doctor(
    online: bool = typer.Option(
        False, "--online", help="Probe FreeLLMAPI and Gemini connectivity."
    ),
) -> None:
    """Check the environment, Chrome, desktop automation and providers."""
    settings = _settings_or_exit()
    settings.prepare_directories()
    raise typer.Exit(code=run_doctor(settings, online=online))


def main() -> None:
    app()


__all__ = ["app", "main"]
