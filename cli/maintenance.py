"""Startup maintenance: keep the screenshot directory bounded.

Screenshots are regenerated on demand, so retention is deliberately simple:
delete anything older than ``SCREENSHOT_RETENTION_HOURS`` (0 disables the age
rule), then, if the directory is still above the hard byte cap, delete the
oldest files until it fits.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from config.settings import Settings

log = logging.getLogger("agent.cli.maintenance")

#: Hard ceiling for all retained screenshots (200 MB).
MAX_SCREENSHOT_BYTES = 200 * 1024 * 1024


@dataclass(slots=True)
class PurgeResult:
    deleted: int = 0
    bytes_freed: int = 0

    @property
    def touched_anything(self) -> bool:
        return self.deleted > 0


def _delete(path: Path, size: int, result: PurgeResult) -> None:
    try:
        path.unlink()
    except OSError as exc:  # pragma: no cover - permission races
        log.warning("could not delete screenshot %s: %s", path, exc)
        return
    result.deleted += 1
    result.bytes_freed += size


def purge_screenshots(settings: Settings, *, now: float | None = None) -> PurgeResult:
    """Apply the age and size limits. Never raises for a missing directory."""
    directory = settings.screenshot_dir
    result = PurgeResult()
    if not directory.exists():
        return result

    instant = time.time() if now is None else now
    max_age_s = max(0.0, settings.screenshot_retention_hours) * 3600.0
    survivors: list[tuple[Path, int, float]] = []

    for path in directory.iterdir():
        if not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:  # pragma: no cover - file removed concurrently
            continue
        if max_age_s > 0 and instant - stat.st_mtime > max_age_s:
            _delete(path, stat.st_size, result)
            continue
        survivors.append((path, stat.st_size, stat.st_mtime))

    total = sum(size for _, size, _ in survivors)
    if total <= MAX_SCREENSHOT_BYTES:
        return result

    for path, size, _ in sorted(survivors, key=lambda item: item[2]):
        if total <= MAX_SCREENSHOT_BYTES:
            break
        _delete(path, size, result)
        total -= size
    return result


__all__ = ["MAX_SCREENSHOT_BYTES", "PurgeResult", "purge_screenshots"]
