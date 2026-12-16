"""Conservative token estimation without a tokenizer dependency.

Used only for context budgeting and usage bookkeeping; provider-reported usage
always wins when available.
"""

from __future__ import annotations

import math
from typing import Any

from config.defaults import TOKENS_PER_IMAGE, TOKENS_PER_MESSAGE_OVERHEAD


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff")
    latin = max(0, len(text) - cjk)
    return max(1, math.ceil(latin / 3.6 + cjk / 1.8))


def estimate_parts_tokens(parts: dict[str, Any] | None, content: str = "") -> int:
    tokens = estimate_text_tokens(content)
    if not parts:
        return tokens + TOKENS_PER_MESSAGE_OVERHEAD
    for key in ("tool_calls",):
        payload = parts.get(key)
        if payload:
            tokens += estimate_text_tokens(str(payload))
    if parts.get("images"):
        tokens += TOKENS_PER_IMAGE * len(parts["images"])
    return tokens + TOKENS_PER_MESSAGE_OVERHEAD
