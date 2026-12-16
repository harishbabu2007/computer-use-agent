"""Typed tool registry: validation, risk gating, timeouts, dedupe, recording."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from computer.types import BackendError, BackendErrorKind
from logsetup.redaction import redact
from models.normalize import sanitize_json_schema
from models.schemas import ToolSchema
from tools.safety import SafetyGate, summarize_arguments
from tools.schemas import (
    RiskLevel,
    ToolContext,
    ToolError,
    ToolErrorInfo,
    ToolErrorKind,
    ToolResult,
)

log = logging.getLogger("agent.tools")

ToolHandler = Callable[[Any, ToolContext], Awaitable[Any]]

_BACKEND_KIND_MAP = {
    BackendErrorKind.UNAVAILABLE: ToolErrorKind.UNAVAILABLE,
    BackendErrorKind.NOT_FOUND: ToolErrorKind.NOT_FOUND,
    BackendErrorKind.PERMISSION: ToolErrorKind.DENIED,
    BackendErrorKind.TIMEOUT: ToolErrorKind.TIMEOUT,
    BackendErrorKind.CANCELLED: ToolErrorKind.CANCELLED,
    BackendErrorKind.UNSUPPORTED: ToolErrorKind.UNSUPPORTED,
    BackendErrorKind.INVALID_STATE: ToolErrorKind.EXECUTION_FAILED,
    BackendErrorKind.FAILED: ToolErrorKind.EXECUTION_FAILED,
}


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler
    risk: RiskLevel = RiskLevel.SAFE
    timeout_s: float | None = None
    requires: Literal["desktop", "browser"] | None = None
    terminal: bool = False
    tags: frozenset[str] = field(default_factory=frozenset)

    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=sanitize_json_schema(self.args_model.model_json_schema()),
        )


class ToolRegistry:
    def __init__(self, *, default_timeout_s: float = 20.0) -> None:
        self._tools: dict[str, Tool] = {}
        self._default_timeout_s = default_timeout_s
        self._executed: set[tuple[str, str, str]] = set()

    # --- registration -----------------------------------------------------
    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool
        return tool

    def register_all(self, tools: Iterable[Tool]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def require(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(
                ToolErrorKind.NOT_FOUND,
                f"Unknown tool '{name}'.",
                detail={"available": sorted(self._tools)},
            )
        return tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def schemas(self) -> list[ToolSchema]:
        return [tool.schema() for tool in self._tools.values()]

    def risk_of(self, name: str) -> RiskLevel:
        tool = self._tools.get(name)
        return tool.risk if tool else RiskLevel.SAFE

    # --- execution --------------------------------------------------------
    async def execute(
        self,
        *,
        tool_call_id: str,
        name: str,
        arguments: dict[str, Any],
        ctx: ToolContext,
    ) -> ToolResult:
        started = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return self._finish(
                ToolResult(
                    tool=name,
                    tool_call_id=tool_call_id,
                    ok=False,
                    error=ToolErrorInfo(
                        kind=ToolErrorKind.NOT_FOUND,
                        message=f"Unknown tool '{name}'.",
                        detail={"available": sorted(self._tools)},
                    ),
                ),
                started,
                arguments,
                ctx,
                tool_call_id=tool_call_id,
                record=False,
            )

        if ctx.cancelled():
            return self._finish(
                self._failure(
                    tool, ToolErrorKind.CANCELLED, "execution cancelled before it started"
                ),
                started,
                arguments,
                ctx,
                tool_call_id=tool_call_id,
                record=False,
            )

        dedupe_key = (ctx.session_id, ctx.task_id, tool_call_id) if tool_call_id else None
        if dedupe_key and (
            dedupe_key in self._executed
            or (ctx.recorder and ctx.recorder.was_tool_executed(*dedupe_key))
        ):
            log.info("tool %s deduplicated (call %s)", name, tool_call_id)
            return ToolResult(
                tool=name,
                tool_call_id=tool_call_id,
                ok=True,
                deduplicated=True,
                risk=tool.risk,
                duration_ms=0,
            )

        backend = self._backend_for(tool, ctx)
        if tool.requires and backend is None:
            return self._finish(
                self._failure(
                    tool,
                    ToolErrorKind.UNAVAILABLE,
                    f"{tool.requires} backend is not available in this session",
                ),
                started,
                arguments,
                ctx,
                tool_call_id=tool_call_id,
            )

        try:
            parsed = tool.args_model.model_validate(arguments)
        except ValidationError as exc:
            detail = [
                {
                    "field": ".".join(str(part) for part in err.get("loc", ())) or "(root)",
                    "problem": err.get("msg", "invalid"),
                }
                for err in exc.errors()[:10]
            ]
            return self._finish(
                self._failure(
                    tool,
                    ToolErrorKind.INVALID_ARGUMENTS,
                    "arguments did not match the tool schema",
                    detail=detail,
                ),
                started,
                arguments,
                ctx,
                tool_call_id=tool_call_id,
            )

        gate = ctx.safety or SafetyGate(
            ctx.settings.safety_mode,
            dry_run=ctx.dry_run_active,
            confirm=ctx.confirm,
        )
        decision = await gate.check(
            tool_name=tool.name,
            risk=tool.risk,
            description=tool.description,
            arguments=parsed.model_dump(mode="json"),
        )
        if decision.denied:
            log.info("tool %s denied: %s", tool.name, decision.reason)
            return self._finish(
                self._failure(tool, ToolErrorKind.DENIED, decision.reason),
                started,
                arguments,
                ctx,
                tool_call_id=tool_call_id,
            )

        timeout_s = tool.timeout_s or ctx.settings.tool_timeout_s or self._default_timeout_s
        log.debug(
            "tool %s start risk=%s args=%s",
            tool.name,
            tool.risk.value,
            summarize_arguments(parsed.model_dump(mode="json")),
        )
        try:
            async with asyncio.timeout(timeout_s):
                raw = await tool.handler(parsed, ctx)
        except ToolError as exc:
            return self._finish(
                self._failure(
                    tool,
                    exc.kind,
                    exc.message,
                    detail=exc.detail,
                    retryable=exc.retryable,
                ),
                started,
                arguments,
                ctx,
                tool_call_id=tool_call_id,
            )
        except TimeoutError:
            return self._finish(
                self._failure(
                    tool,
                    ToolErrorKind.TIMEOUT,
                    f"tool exceeded its {timeout_s:.0f}s timeout",
                    retryable=True,
                ),
                started,
                arguments,
                ctx,
                tool_call_id=tool_call_id,
            )
        except asyncio.CancelledError:
            raise
        except BackendError as exc:
            return self._finish(
                self._failure(
                    tool,
                    _BACKEND_KIND_MAP.get(exc.kind, ToolErrorKind.EXECUTION_FAILED),
                    exc.message,
                    detail={**exc.detail, "backend_kind": exc.kind.value},
                    retryable=exc.retryable,
                ),
                started,
                arguments,
                ctx,
                tool_call_id=tool_call_id,
            )
        except Exception as exc:
            log.exception("tool %s crashed", tool.name)
            return self._finish(
                self._failure(
                    tool,
                    ToolErrorKind.EXECUTION_FAILED,
                    redact(f"{type(exc).__name__}: {exc}")[:500],
                ),
                started,
                arguments,
                ctx,
                tool_call_id=tool_call_id,
            )

        result = ToolResult(
            tool=tool.name,
            tool_call_id=tool_call_id,
            ok=True,
            data=_as_data(raw),
            risk=tool.risk,
            terminal=tool.terminal,
        )
        return self._finish(result, started, arguments, ctx)

    # --- internals --------------------------------------------------------
    @staticmethod
    def _backend_for(tool: Tool, ctx: ToolContext) -> Any:
        if tool.requires == "desktop":
            return ctx.desktop
        if tool.requires == "browser":
            return ctx.browser
        return True

    @staticmethod
    def _failure(
        tool: Tool,
        kind: ToolErrorKind,
        message: str,
        *,
        detail: dict[str, Any] | list[dict[str, Any]] | None = None,
        retryable: bool = False,
    ) -> ToolResult:
        payload: dict[str, Any] = {"fields": detail} if isinstance(detail, list) else detail or {}
        return ToolResult(
            tool=tool.name,
            ok=False,
            error=ToolErrorInfo(
                kind=kind, message=redact(message)[:600], detail=payload, retryable=retryable
            ),
            risk=tool.risk,
        )

    def _finish(
        self,
        result: ToolResult,
        started: float,
        arguments: dict[str, Any],
        ctx: ToolContext,
        *,
        tool_call_id: str = "",
        record: bool = True,
    ) -> ToolResult:
        result.duration_ms = int((time.perf_counter() - started) * 1000)
        if not result.tool_call_id:
            result.tool_call_id = tool_call_id
        if result.tool_call_id:
            key = (ctx.session_id, ctx.task_id, result.tool_call_id)
            self._executed.add(key)
            if record and ctx.recorder is not None:
                try:
                    ctx.recorder.record_tool_execution(
                        session_id=ctx.session_id,
                        task_id=ctx.task_id,
                        tool_call_id=result.tool_call_id,
                        tool_name=result.tool,
                        arguments=arguments,
                        result=result.model_dump(mode="json", include={"ok", "data", "error"}),
                        status=_db_status(result),
                        error_kind=result.error.kind.value if result.error else None,
                        risk=result.risk.value,
                        duration_ms=result.duration_ms,
                    )
                except Exception:
                    log.exception("failed to record tool execution for %s", result.tool)
        log.info(
            "tool %s %s in %dms (risk=%s)",
            result.tool,
            "ok" if result.ok else f"failed:{result.error.kind.value if result.error else '?'}",
            result.duration_ms,
            result.risk.value,
            extra={
                "tool": result.tool,
                "status": _db_status(result),
                "duration_ms": result.duration_ms,
                "session_id": ctx.session_id,
                "task_id": ctx.task_id,
            },
        )
        return result


def _as_data(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"items": [_as_data(item) if not isinstance(item, str) else item for item in value]}
    return {"result": value}


def _db_status(result: ToolResult) -> str:
    if result.ok:
        return "skipped" if result.deduplicated else "ok"
    if result.error is None:
        return "error"
    kind = result.error.kind
    if kind is ToolErrorKind.DENIED:
        return "denied"
    if kind is ToolErrorKind.TIMEOUT:
        return "timeout"
    return "error"


__all__ = ["Tool", "ToolHandler", "ToolRegistry"]
