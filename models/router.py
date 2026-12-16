"""Capability-aware routing, fallback and usage accounting.

The router owns every decision about *which* provider answers a request. Callers
(orchestrator, CLI) never talk to an SDK directly and never choose a provider
themselves.

Guarantees:
  * a request carrying images is never sent to a provider without vision;
  * a request needing tools is never sent to a provider without tool calling;
  * repeated failures put a provider on a short cooldown instead of hammering it;
  * every attempt is reported exactly once through an optional CallRecorder.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping

from pydantic import BaseModel

from config.routing import RoutingPolicy
from config.settings import Settings
from models.base import (
    BaseModelProvider,
    ErrorKind,
    HealthTracker,
    ProviderError,
)
from models.schemas import (
    FinishReason,
    ModelRequest,
    ModelResponse,
    ProviderErrorInfo,
    StreamEvent,
)

log = logging.getLogger("agent.models.router")

Clock = Callable[[], float]

# A single timeout benches a provider only briefly. Long cooldowns with two
# failing providers used to leave the router with zero candidates ("empty
# response"); recovered providers should also become eligible again quickly.
TIMEOUT_COOLDOWN_S = 20.0


class AllProvidersFailed(RuntimeError):
    """Every eligible provider failed for one request."""

    def __init__(self, task_type: str, errors: list[ProviderError]) -> None:
        self.task_type = task_type
        self.errors = errors
        summary = "; ".join(str(err) for err in errors) or "no eligible provider"
        super().__init__(f"No provider could answer a '{task_type}' request: {summary}")

    @property
    def error_info(self) -> ProviderErrorInfo:
        first = self.errors[0] if self.errors else None
        return ProviderErrorInfo(
            kind=first.kind.value if first else ErrorKind.UNKNOWN.value,
            message=str(self),
        )


class CallRecord(BaseModel):
    """One model attempt, shaped like the `model_calls` table row."""

    task_type: str
    provider: str
    model: str | None = None
    routed_via: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: int | None = None
    status: str = "ok"
    error_kind: str | None = None
    session_id: str | None = None
    task_id: str | None = None


CallRecorder = Callable[[CallRecord], None]


class Selection(BaseModel):
    """A provider the router intends to use, plus why others were skipped."""

    provider: str
    reason: str = ""


class ModelRouter:
    """Routes provider-neutral requests across the two configured providers."""

    def __init__(
        self,
        providers: Mapping[str, BaseModelProvider],
        *,
        settings: Settings,
        policy: RoutingPolicy | None = None,
        recorder: CallRecorder | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        if not providers:
            raise ValueError("ModelRouter requires at least one provider")
        self._providers: dict[str, BaseModelProvider] = dict(providers)
        self._settings = settings
        self._policy = policy or RoutingPolicy.from_raw(settings.routing_policy)
        self._recorder = recorder
        self._clock = clock
        self._health: dict[str, HealthTracker] = {name: HealthTracker() for name in self._providers}
        self._last_skipped: list[Selection] = []

    # --- wiring -----------------------------------------------------------
    def set_recorder(self, recorder: CallRecorder | None) -> None:
        self._recorder = recorder

    @property
    def providers(self) -> Mapping[str, BaseModelProvider]:
        return self._providers

    @property
    def policy(self) -> RoutingPolicy:
        return self._policy

    @property
    def last_skipped(self) -> list[Selection]:
        """Why providers were skipped on the most recent routing decision."""
        return list(self._last_skipped)

    # --- selection --------------------------------------------------------
    def candidates(self, request: ModelRequest) -> list[str]:
        """Ordered provider names that may legally answer `request`.

        Never returns a provider that cannot see images when images are present,
        cannot call tools when tools are required, cannot emit the requested JSON
        schema, or is currently cooling down.
        """
        now = self._clock()
        ordered = self._policy.candidates(request.task_type.value)
        # Any configured provider missing from the policy is still a last resort,
        # so an explicit ROUTING_POLICY cannot make the agent unusable.
        for name in self._providers:
            if name not in ordered:
                ordered = (*ordered, name)

        selected: list[str] = []
        skipped: list[Selection] = []
        for name in ordered:
            provider = self._providers.get(name)
            if provider is None:
                skipped.append(Selection(provider=name, reason="not configured"))
                continue
            ok, reason = provider.capabilities.satisfies(request)
            if not ok:
                skipped.append(Selection(provider=name, reason=reason))
                continue
            tracker = self._health[name]
            if tracker.cooldown_until > now:
                remaining = round(tracker.cooldown_until - now, 1)
                skipped.append(Selection(provider=name, reason=f"cooling down for {remaining}s"))
                continue
            selected.append(name)
        self._last_skipped = skipped
        if skipped:
            log.debug(
                "routing %s: %s selected, skipped %s",
                request.task_type.value,
                selected,
                [(s.provider, s.reason) for s in skipped],
            )
        return selected

    def _last_resort_candidates(self, request: ModelRequest) -> list[str]:
        """Pick one cooling provider when every capable provider is benched.

        Returning no candidates at all makes the agent abort with an empty
        response. Trying the provider whose cooldown expires soonest is always
        better: it may have recovered, and a real provider error is actionable.
        """
        now = self._clock()
        ordered = self._policy.candidates(request.task_type.value)
        for name in self._providers:
            if name not in ordered:
                ordered = (*ordered, name)

        capable: list[tuple[float, int, str]] = []
        for index, name in enumerate(ordered):
            provider = self._providers.get(name)
            if provider is None:
                continue
            ok, _ = provider.capabilities.satisfies(request)
            if not ok:
                continue
            tracker = self._health[name]
            if tracker.cooldown_until > now:
                capable.append((tracker.cooldown_until, index, name))
        if not capable:
            return []
        capable.sort()
        chosen = capable[0][2]
        log.debug(
            "all capable providers are cooling down; trying %s as last resort",
            chosen,
        )
        return [chosen]

    # --- non-streaming ----------------------------------------------------
    async def generate(
        self,
        request: ModelRequest,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
    ) -> ModelResponse:
        errors: list[ProviderError] = []
        unavailable: set[str] = set()
        order = self.candidates(request) or self._last_resort_candidates(request)

        for name in order:
            if name in unavailable:
                continue
            provider = self._providers[name]
            started = time.perf_counter()
            try:
                response = await provider.generate(request)
            except ProviderError as exc:
                self._on_failure(name, exc)
                errors.append(exc)
                self._record(
                    CallRecord(
                        task_type=request.task_type.value,
                        provider=name,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        status="error",
                        error_kind=exc.kind.value,
                        session_id=session_id,
                        task_id=task_id,
                    )
                )
                if exc.kind in {
                    ErrorKind.UNSUPPORTED_CAPABILITY,
                    ErrorKind.CONTENT_BLOCKED,
                    ErrorKind.BAD_REQUEST,
                }:
                    unavailable.add(name)
                continue
            except Exception as exc:
                wrapped = ProviderError(
                    ErrorKind.UNKNOWN,
                    f"unexpected provider exception: {exc}"[:300],
                    provider=name,
                )
                self._on_failure(name, wrapped)
                errors.append(wrapped)
                self._record(
                    CallRecord(
                        task_type=request.task_type.value,
                        provider=name,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        status="error",
                        error_kind=wrapped.kind.value,
                        session_id=session_id,
                        task_id=task_id,
                    )
                )
                continue

            latency_ms = int((time.perf_counter() - started) * 1000)
            self._health[name].record_success(self._clock())
            if requested_schema := request.response_schema:
                response = _coerce_structured(response, requested_schema, provider)
            self._record(
                CallRecord(
                    task_type=request.task_type.value,
                    provider=name,
                    model=response.model or None,
                    routed_via=response.routed_via,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    latency_ms=response.latency_ms or latency_ms,
                    status="ok",
                    session_id=session_id,
                    task_id=task_id,
                )
            )
            return response

        self._last_skipped = self._skipped_for_errors(errors)
        raise AllProvidersFailed(request.task_type.value, errors)

    # --- streaming --------------------------------------------------------
    async def stream(
        self,
        request: ModelRequest,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream deltas, falling back only while nothing has been emitted yet."""
        errors: list[ProviderError] = []
        emitted = False
        order = self.candidates(request) or self._last_resort_candidates(request)
        if not order:
            reasons = [
                ProviderError(
                    ErrorKind.UNSUPPORTED_CAPABILITY
                    if "cooling" not in item.reason and item.reason != "not configured"
                    else ErrorKind.UNKNOWN,
                    item.reason,
                    provider=item.provider,
                )
                for item in self._last_skipped
            ]
            raise AllProvidersFailed(request.task_type.value, reasons)

        for name in order:
            provider = self._providers[name]
            started = time.perf_counter()
            first_event = True
            called_provider = False
            failed: ProviderError | None = None

            async for event in provider.stream(request):
                called_provider = True
                if event.type == "error":
                    info = event.error
                    try:
                        kind = ErrorKind(info.kind) if info else ErrorKind.UNKNOWN
                    except ValueError:
                        kind = ErrorKind.UNKNOWN
                    failed = ProviderError(
                        kind,
                        info.message if info else "stream failed",
                        provider=name,
                        status=info.status if info else None,
                        retry_after_s=info.retry_after_s if info else None,
                    )
                    break
                if first_event and event.type == "text":
                    emitted = True
                first_event = False
                yield event

            if failed is None:
                self._health[name].record_success(self._clock())
                self._record(
                    CallRecord(
                        task_type=request.task_type.value,
                        provider=name,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        status="ok",
                        session_id=session_id,
                        task_id=task_id,
                    )
                )
                return

            if not called_provider:
                # The adapter failed before producing a single event.
                self._on_failure(name, failed)
                errors.append(failed)
                self._record(
                    CallRecord(
                        task_type=request.task_type.value,
                        provider=name,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        status="error",
                        error_kind=failed.kind.value,
                        session_id=session_id,
                        task_id=task_id,
                    )
                )
                continue

            self._on_failure(name, failed)
            self._record(
                CallRecord(
                    task_type=request.task_type.value,
                    provider=name,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    status="error",
                    error_kind=failed.kind.value,
                    session_id=session_id,
                    task_id=task_id,
                )
            )
            if emitted:
                # Partial text was already shown; switching providers now would
                # duplicate it. Surface the error instead.
                yield StreamEvent(
                    type="error",
                    error=failed.as_info(),
                    finish_reason=FinishReason.ERROR,
                )
                return
            errors.append(failed)

        if errors:
            raise AllProvidersFailed(request.task_type.value, errors)

    # --- maintenance ------------------------------------------------------
    async def aclose(self) -> None:
        for provider in self._providers.values():
            try:
                await provider.aclose()
            except Exception:
                log.debug("error closing provider %s", provider.name, exc_info=True)

    def health(self) -> dict[str, HealthTracker]:
        return {name: tracker.model_copy(deep=True) for name, tracker in self._health.items()}

    def status_lines(self) -> list[str]:
        now = self._clock()
        lines: list[str] = []
        for name, provider in self._providers.items():
            tracker = self._health[name]
            caps = provider.capabilities
            flags = "".join(
                letter
                for letter, enabled in (
                    ("V", caps.vision),
                    ("T", caps.tools),
                    ("S", caps.streaming),
                    ("J", caps.json_schema),
                )
                if enabled
            )
            cooldown = (
                f" cooling {tracker.cooldown_until - now:.0f}s"
                if tracker.cooldown_until > now
                else ""
            )
            lines.append(
                f"{name}: caps={flags or '-'} failures={tracker.failures}"
                f"{cooldown}" + (f" last={tracker.last_error}" if tracker.last_error else "")
            )
        return lines

    # --- internals --------------------------------------------------------
    def _on_failure(self, name: str, error: ProviderError) -> None:
        # Capability mismatches are not provider outages: do not cool down.
        if error.kind in {ErrorKind.UNSUPPORTED_CAPABILITY, ErrorKind.BAD_REQUEST}:
            log.debug("provider %s rejected request: %s", name, error)
            return
        tracker = self._health[name]
        retry_after = error.retry_after_s
        if error.kind is ErrorKind.TIMEOUT and retry_after is None:
            # Bench a stalling provider briefly so the next turn prefers the
            # other one, without keeping it out for long after it recovers.
            retry_after = TIMEOUT_COOLDOWN_S
        tracker.record_failure(error.kind.value, error.message, self._clock(), retry_after)
        if (
            error.kind is ErrorKind.QUOTA_EXHAUSTED
            and tracker.consecutive_failures >= 2
            and name == "gemini"
        ):
            provider = self._providers[name]
            switch = getattr(provider, "use_fallback_model", None)
            if callable(switch):
                switch()

    def _record(self, record: CallRecord) -> None:
        if self._recorder is None:
            return
        try:
            self._recorder(record)
        except Exception:
            log.debug("call recorder failed", exc_info=True)

    @staticmethod
    def _skipped_for_errors(errors: list[ProviderError]) -> list[Selection]:
        return [
            Selection(provider=err.provider or "unknown", reason=err.kind.value) for err in errors
        ]


def _coerce_structured(
    response: ModelResponse, schema: dict, provider: BaseModelProvider
) -> ModelResponse:
    """Best-effort structured output for providers without native JSON mode.

    Native providers are trusted; the rest get the JSON contract appended to the
    system prompt by their adapter, so the object is parsed out here and exposed
    as ``raw_meta['structured']``.
    """
    if provider.capabilities.json_schema:
        return response
    if isinstance(response.raw_meta.get("structured"), dict):
        return response
    from models.normalize import extract_json

    parsed = extract_json(response.text)
    if parsed is not None:
        merged = dict(response.raw_meta)
        merged["structured"] = parsed
        return response.model_copy(update={"raw_meta": merged})
    return response
