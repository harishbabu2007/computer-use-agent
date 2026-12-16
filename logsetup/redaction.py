"""Secret redaction for logs and CLI output."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable

# Shape-based patterns catch secrets that were never registered at startup.
_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"freellmapi-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-]{10,}"),
    re.compile(r"(?i)\b(x-goog-api-key|x-playwright-extension-token)\b\s*[:=]\s*\S+"),
    re.compile(r"(?i)\b(api[_-]?key|token|password|secret)\b\s*[:=]\s*[\"']?[^\s\"',}]{6,}"),
    re.compile(r"data:image/[a-z]+;base64,[A-Za-z0-9+/=]{40,}"),
)

MASK = "***REDACTED***"


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """Replace literal secret values and anything shaped like a secret."""
    if not text:
        return text
    result = str(text)
    for secret in secrets:
        if secret and len(secret) >= 4:
            result = result.replace(secret, MASK)
    for pattern in _PATTERNS:
        result = pattern.sub(MASK, result)
    return result


class RedactionFilter(logging.Filter):
    """Logging filter that scrubs secrets from messages and arguments."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = redact(str(record.msg), self._secrets)
            if isinstance(record.args, tuple):
                record.args = tuple(redact(str(a), self._secrets) for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: redact(str(v), self._secrets) for k, v in record.args.items()}
        except Exception:  # pragma: no cover - logging must never raise
            record.msg = "<unloggable record>"
            record.args = ()
        return True
