"""Logging: redaction, JSONL formatting and format-argument safety.

Regression coverage for a filter that used to stringify every log argument,
which made ``%d``/``%f`` specifiers raise ``TypeError`` inside the logging
machinery (visible as "--- Logging error ---" on the console).
"""

from __future__ import annotations

import json
import logging

from logsetup.redaction import MASK, RedactionFilter, redact
from logsetup.setup import JsonFormatter, reset_logging_for_tests, setup_logging
from tests.conftest import make_settings


def _record(msg: str, args: tuple[object, ...] = ()) -> logging.LogRecord:
    return logging.LogRecord(
        name="agent.test",
        level=logging.DEBUG,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=args,
        exc_info=None,
    )


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def test_redact_masks_registered_and_shaped_secrets():
    text = "key=freellmapi-abcdef123456 token=AIzaABCDEFGHIJKLMNOPQRSTUVWXYZ12345"

    masked = redact(text, secrets=["freellmapi-abcdef123456"])

    assert "freellmapi-abcdef123456" not in masked
    assert "AIzaABCDEFGHIJKLMNOPQRSTUVWXYZ12345" not in masked
    assert MASK in masked


def test_redact_leaves_ordinary_text_untouched():
    assert redact("runtime ready: 24 tools") == "runtime ready: 24 tools"


# ---------------------------------------------------------------------------
# Filter: argument types must survive (regression)
# ---------------------------------------------------------------------------


def test_filter_keeps_numeric_format_specifiers_working():
    record = _record("runtime ready: %d tools, session %s", (24, "0ba77e27"))

    assert RedactionFilter().filter(record) is True

    assert record.getMessage() == "runtime ready: 24 tools, session 0ba77e27"
    assert record.args == ()


def test_filter_redacts_secrets_passed_as_arguments():
    record = _record("using key %s", ("freellmapi-abcdef123456",))

    RedactionFilter().filter(record)

    assert "freellmapi-abcdef123456" not in record.getMessage()
    assert MASK in record.getMessage()


def test_filter_never_raises_on_mismatched_format_arguments():
    record = _record("bad %d", ("not-a-number",))

    assert RedactionFilter().filter(record) is True
    assert record.getMessage() == "<unloggable record>"


def test_filter_handles_non_string_arguments_such_as_paths(tmp_path):
    record = _record("wrote %s (%d bytes)", (tmp_path / "a.txt", 12))

    RedactionFilter().filter(record)

    assert "a.txt" in record.getMessage()
    assert "(12 bytes)" in record.getMessage()


# ---------------------------------------------------------------------------
# Formatters and end-to-end setup
# ---------------------------------------------------------------------------


def test_json_formatter_emits_one_object_with_context_fields():
    record = _record("tool failed: %s", ("browser_click",))
    record.session_id = "abc12345"
    record.duration_ms = 42
    RedactionFilter().filter(record)

    payload = json.loads(JsonFormatter().format(record))

    assert payload["level"] == "DEBUG"
    assert payload["logger"] == "agent.test"
    assert payload["message"] == "tool failed: browser_click"
    assert payload["session_id"] == "abc12345"
    assert payload["duration_ms"] == 42


def test_setup_logging_writes_redacted_jsonl_and_numeric_args(tmp_path):
    settings = make_settings(tmp_path)
    settings.prepare_directories()
    reset_logging_for_tests()
    try:
        setup_logging(settings, console=False)
        logger = logging.getLogger("agent")
        logger.debug("runtime ready: %d tools, session %s", 24, "0ba77e27")
        logger.debug("connecting with %s", "freellmapi-abcdef123456")
        for handler in logging.getLogger().handlers:
            handler.flush()

        raw = (settings.log_dir / "agent.jsonl").read_text(encoding="utf-8")
    finally:
        reset_logging_for_tests()

    lines = [json.loads(line) for line in raw.splitlines() if line.strip()]
    messages = [line["message"] for line in lines]
    assert "runtime ready: 24 tools, session 0ba77e27" in messages
    assert "freellmapi-abcdef123456" not in raw
    assert MASK in raw
