"""One COM-initialised worker thread for every native UI call.

pywinauto's UIA backend requires COM to be initialised on the calling thread,
and UIA wrappers are apartment-bound. All desktop operations therefore run on a
single dedicated thread; async callers await the result.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import comtypes

from computer.desktop.dpi import enable_dpi_awareness

log = logging.getLogger("agent.desktop.worker")

T = TypeVar("T")


def _initialise_thread() -> None:
    comtypes.CoInitialize()
    enable_dpi_awareness()
    log.debug("desktop worker thread ready")


class ComWorker:
    def __init__(self, name: str = "desktop") -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=name,
            initializer=_initialise_thread,
        )
        self._shutdown = False

    async def run(self, func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
        if self._shutdown:
            raise RuntimeError("desktop worker has been shut down")
        loop = asyncio.get_running_loop()
        call = functools.partial(func, *args, **kwargs)
        return await loop.run_in_executor(self._executor, call)

    def shutdown(self) -> None:
        if not self._shutdown:
            self._shutdown = True
            self._executor.shutdown(wait=False, cancel_futures=True)


__all__ = ["ComWorker"]
