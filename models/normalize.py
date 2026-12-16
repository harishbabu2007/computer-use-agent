"""Cross-provider normalisation helpers.

Tool schemas produced by Pydantic cannot be sent to Gemini verbatim ($defs/$ref,
anyOf nullables, unsupported keywords), and small/free upstream models sometimes
return almost-JSON. Both problems are handled here, in one place.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

# Keywords accepted by both OpenAI and Gemini function schemas.
_ALLOWED_KEYS = frozenset(
    {
        "type",
        "description",
        "properties",
        "required",
        "items",
        "enum",
        "format",
        "nullable",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "pattern",
        "default",
        "anyOf",
        "title",
        "additionalProperties",
    }
)


def sanitize_json_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Inline $refs, unwrap Optional, drop unsupported keywords.

    Returns a plain object schema that both providers accept as function
    parameters. Unknown constructs are reduced to ``{"type": "string"}`` rather
    than silently producing an invalid schema.
    """
    if not schema:
        return {"type": "object", "properties": {}}
    defs = schema.get("$defs") or schema.get("definitions") or {}
    resolved = _resolve(schema, defs, seen=set(), depth=0)
    if not isinstance(resolved, dict):
        resolved = {"type": "object", "properties": {}}
    if "type" not in resolved:
        resolved["type"] = "object"
    if resolved.get("type") == "object" and "properties" not in resolved:
        resolved["properties"] = {}
    return resolved


def _resolve(node: Any, defs: dict[str, Any], seen: set[str], depth: int) -> Any:
    if depth > 8:
        return {"type": "string"}
    if isinstance(node, list):
        return [_resolve(item, defs, seen, depth + 1) for item in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        ref = str(node["$ref"])
        name = ref.rsplit("/", 1)[-1]
        if name in seen or name not in defs:
            return {"type": "string"}
        return _resolve(defs[name], defs, seen | {name}, depth + 1)

    # Optional[X] == anyOf[X, {type: null}]
    if "anyOf" in node and isinstance(node["anyOf"], list):
        branches = [b for b in node["anyOf"] if not _is_null_branch(b)]
        has_null = len(branches) != len(node["anyOf"])
        if len(branches) == 1:
            merged = _resolve(branches[0], defs, seen, depth + 1)
            if isinstance(merged, dict):
                if node.get("description") and "description" not in merged:
                    merged["description"] = node["description"]
                if has_null:
                    merged["nullable"] = True
                return merged
        resolved_branches = [_resolve(b, defs, seen, depth + 1) for b in branches[:3]]
        return {"anyOf": resolved_branches}

    # oneOf/allOf collapse to the first / merged branch.
    for combinator in ("oneOf", "allOf"):
        if combinator in node and isinstance(node[combinator], list) and node[combinator]:
            return _resolve(node[combinator][0], defs, seen, depth + 1)

    result: dict[str, Any] = {}
    for key, value in node.items():
        if key not in _ALLOWED_KEYS or key in {"$defs", "definitions"}:
            continue
        if key == "properties" and isinstance(value, dict):
            result[key] = {
                prop: _resolve(subschema, defs, seen, depth + 1)
                for prop, subschema in value.items()
            }
        elif key == "items":
            result[key] = _resolve(value, defs, seen, depth + 1)
        elif key in {"anyOf", "oneOf", "allOf"}:
            continue
        else:
            result[key] = value
    if result.get("type") == "object" and "properties" not in result:
        result["properties"] = {}
    return result


def _is_null_branch(branch: Any) -> bool:
    return isinstance(branch, dict) and (
        branch.get("type") == "null" or ("const" in branch and branch["const"] is None)
    )


def extract_json(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from model output."""
    if not text:
        return None
    candidates: list[str] = []
    stripped = text.strip()
    candidates.append(stripped)

    fence = _FENCE_RE.search(stripped)
    if fence:
        candidates.append(fence.group(1).strip())

    brace_start = stripped.find("{")
    if brace_start != -1:
        depth = 0
        in_string = False
        escape = False
        for index in range(brace_start, len(stripped)):
            char = stripped[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(stripped[brace_start : index + 1])
                    break

    for candidate in candidates:
        for variant in (candidate, _strip_trailing_commas(candidate)):
            try:
                parsed = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def _strip_trailing_commas(value: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", value)


def apply_response_schema_hint(system: str, schema: dict[str, Any] | None) -> str:
    """For providers without native structured output, append a JSON contract."""
    if not schema:
        return system
    hint = (
        "\n\nRespond with a single JSON object that conforms to this JSON Schema. "
        "No prose, no markdown fences.\n" + json.dumps(schema, ensure_ascii=False)
    )
    return system + hint


def normalize_finish_reason(raw: str | None) -> str:
    value = (raw or "").lower()
    if value in {"stop", "end_turn", "completed"}:
        return "stop"
    if value in {"tool_calls", "tool_use", "function_call"}:
        return "tool_calls"
    if value in {"length", "max_tokens", "token_limit"}:
        return "length"
    if "safety" in value or "content_filter" in value or "blocklist" in value:
        return "content_filter"
    return "unknown"
