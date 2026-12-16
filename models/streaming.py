"""Shared guards for provider streaming.

A streaming request can hang in two places: while waiting for the response
headers, and between chunks. The adapters bound the first with the request
timeout; this helper bounds the second so one stalled socket cannot freeze a
task forever. The resulting ``TimeoutError`` is classified by each adapter and
lets the router fall back while nothing has been emitted yet.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator


class StreamIdleTimeout(TimeoutError):
    """No stream event arrived within the configured idle window."""


async def with_idle_timeout[T](
    source: AsyncIterator[T],
    *,
    idle_timeout_s: float,
    provider: str,
    first_event_timeout_s: float | None = None,
) -> AsyncIterator[T]:
    """Yield from ``source``, failing if it stalls between events.

    ``first_event_timeout_s`` gives the provider time to produce its first
    token/tool call (thinking models can take tens of seconds before the first
    chunk); after that, ``idle_timeout_s`` guards gaps between chunks.
    """
    iterator = source.__aiter__()
    first = True
    try:
        while True:
            timeout_s = (
                first_event_timeout_s
                if first and first_event_timeout_s is not None
                else idle_timeout_s
            )
            try:
                async with asyncio.timeout(timeout_s):
                    item = await anext(iterator)
            except StopAsyncIteration:
                return
            except TimeoutError as exc:
                if first:
                    raise StreamIdleTimeout(
                        f"{provider} sent no first event within {timeout_s:.0f}s"
                    ) from exc
                raise StreamIdleTimeout(
                    f"{provider} stream sent no data for {timeout_s:.0f}s"
                ) from exc
            first = False
            yield item
    finally:
        close = getattr(iterator, "aclose", None)
        if callable(close):
            with contextlib.suppress(Exception):
                await close()


__all__ = ["StreamIdleTimeout", "with_idle_timeout"]
