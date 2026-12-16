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
) -> AsyncIterator[T]:
    """Yield from ``source``, failing if it stalls between events."""
    iterator = source.__aiter__()
    try:
        while True:
            try:
                async with asyncio.timeout(idle_timeout_s):
                    item = await anext(iterator)
            except StopAsyncIteration:
                return
            except TimeoutError as exc:
                raise StreamIdleTimeout(
                    f"{provider} stream sent no data for {idle_timeout_s:.0f}s"
                ) from exc
            yield item
    finally:
        close = getattr(iterator, "aclose", None)
        if callable(close):
            with contextlib.suppress(Exception):
                await close()


__all__ = ["StreamIdleTimeout", "with_idle_timeout"]
