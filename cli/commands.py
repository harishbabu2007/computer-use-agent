"""Slash commands for the interactive shell.

These run on the main thread between tasks, so they are synchronous. Anything
that destroys data asks for confirmation first, using the same plain prompt as
the agent's confirmation bridge.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from cli.render import Renderer
from memory.message_store import MessageStore
from memory.models import Session
from memory.session_manager import SessionError, SessionManager, SessionNotFound

HELP_ROWS: tuple[tuple[str, str], ...] = (
    ("/new [title]", "start a new conversation"),
    ("/sessions", "list conversations and their ids"),
    ("/switch <id|#>", "switch to another conversation"),
    ("/rename <title>", "rename the current conversation"),
    ("/history [n]", "show the last n messages (default 20)"),
    ("/clear", "delete every message in this conversation"),
    ("/delete [id|#]", "delete this or another conversation"),
    ("/stop", "how to interrupt a running task"),
    ("/help", "show this help"),
    ("/exit", "quit"),
)

MAX_HISTORY = 200

# All-digit session ids are common (ids are random hex). Only a token of at
# least this length is assumed to be an id prefix rather than a list number.
ID_PREFIX_MIN_CHARS = 4


class SlashCommands:
    def __init__(
        self,
        sessions: SessionManager,
        messages: MessageStore,
        renderer: Renderer,
        *,
        confirm: Callable[[str], bool],
    ) -> None:
        self.sessions = sessions
        self.messages = messages
        self.renderer = renderer
        self.confirm = confirm

    @staticmethod
    def is_command(text: str) -> bool:
        return text.strip().startswith("/")

    def dispatch(self, text: str) -> bool:
        """Run one command. Returns False when the shell should exit."""
        payload = text.strip()[1:]
        name, _, argument = payload.partition(" ")
        name = name.strip().lower()
        argument = argument.strip()

        handler = getattr(self, f"_cmd_{name}", None) if name else None
        if handler is None:
            self.renderer.error(f"Unknown command '/{name}'. Type /help.")
            return True
        return bool(handler(argument))

    # --- conversation management -----------------------------------------
    def _cmd_help(self, _: str) -> bool:
        self.renderer.help_table(HELP_ROWS)
        return True

    def _cmd_exit(self, _: str) -> bool:
        return False

    _cmd_quit = _cmd_exit

    def _cmd_new(self, argument: str) -> bool:
        session = self.sessions.create(argument or None)
        self.sessions.set_active(session.session_id)
        self.renderer.info(f"New session {session.session_id}: {session.title}")
        return True

    def _cmd_sessions(self, _: str) -> bool:
        sessions = self.sessions.list()
        active = self.sessions.get_active()
        self.renderer.sessions_table(sessions, active.session_id)
        return True

    def _cmd_switch(self, argument: str) -> bool:
        if not argument:
            self.renderer.error("Usage: /switch <id prefix or list number>")
            return True
        session = self._resolve(argument)
        if session is None:
            return True
        self.sessions.set_active(session.session_id)
        self.renderer.info(f"Switched to {session.session_id}: {session.title}")
        return True

    def _cmd_rename(self, argument: str) -> bool:
        if not argument:
            self.renderer.error("Usage: /rename <new title>")
            return True
        session = self.sessions.get_active()
        try:
            updated = self.sessions.rename(session.session_id, argument)
        except (SessionError, SessionNotFound) as exc:
            self.renderer.error(str(exc))
            return True
        self.renderer.info(f"Renamed to: {updated.title}")
        return True

    def _cmd_history(self, argument: str) -> bool:
        limit = 20
        if argument:
            try:
                limit = max(1, min(MAX_HISTORY, int(argument)))
            except ValueError:
                self.renderer.error("Usage: /history [number]")
                return True
        session = self.sessions.get_active()
        self.renderer.info(f"History for {session.session_id}: {session.title}")
        self.renderer.history(self.messages.recent(session.session_id, limit))
        return True

    def _cmd_clear(self, _: str) -> bool:
        session = self.sessions.get_active()
        if not self.confirm(f"Delete all messages in '{session.title}'?"):
            self.renderer.info("Cancelled.")
            return True
        removed = self.sessions.clear_messages(session.session_id)
        self.renderer.info(f"Cleared {removed} message(s). The conversation continues.")
        return True

    def _cmd_delete(self, argument: str) -> bool:
        if argument:
            session = self._resolve(argument)
            if session is None:
                return True
        else:
            session = self.sessions.get_active()
        if not self.confirm(f"Delete conversation '{session.title}' ({session.session_id})?"):
            self.renderer.info("Cancelled.")
            return True
        active = self.sessions.get_active().session_id == session.session_id
        if not self.sessions.delete(session.session_id):
            self.renderer.error(f"Session {session.session_id} no longer exists.")
            return True
        self.renderer.info(f"Deleted {session.session_id}.")
        if active:
            replacement = self.sessions.get_active()
            self.renderer.info(
                f"Active session is now {replacement.session_id}: {replacement.title}"
            )
        return True

    def _cmd_stop(self, _: str) -> bool:
        self.renderer.info(
            "Press Ctrl+C while a task is running, or use the global emergency "
            "hotkey. The agent stops after the current step and saves the session."
        )
        return True

    # --- helpers ----------------------------------------------------------
    def _resolve(self, reference: str) -> Session | None:
        sessions = self.sessions.list()
        if not sessions:
            self.renderer.error("There are no conversations to select.")
            return None
        token = reference.strip()
        if not token:
            self.renderer.error("Give a session id, id prefix or list number.")
            return None

        id_matches = [session for session in sessions if session.session_id.startswith(token)]
        # Session ids are random hex, so an all-digit token can be a real id
        # prefix (e.g. "944635"). A long digit-only token is far more likely to
        # be an id than a list index, so it wins when it is unambiguous.
        if token.isdigit() and len(token) >= ID_PREFIX_MIN_CHARS and len(id_matches) == 1:
            return id_matches[0]
        if token.isdigit():
            index = int(token) - 1
            if 0 <= index < len(sessions):
                return sessions[index]
            if len(id_matches) == 1:
                return id_matches[0]
            if len(id_matches) > 1:
                self.renderer.error(
                    f"'{reference}' matches {len(id_matches)} sessions; use a longer id prefix."
                )
                return None
            self.renderer.error(f"No session #{token}; run /sessions for the list.")
            return None

        matches: Sequence[Session] = [
            session
            for session in sessions
            if session.session_id.startswith(token) or token.casefold() in session.title.casefold()
        ]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            self.renderer.error(f"No session matches '{reference}'.")
            return None
        self.renderer.error(
            f"'{reference}' matches {len(matches)} sessions; use a longer id prefix "
            "or the list number."
        )
        return None


__all__ = ["HELP_ROWS", "SlashCommands"]
