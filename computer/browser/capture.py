"""Turn Playwright screenshots into the project's ``ScreenCapture`` model."""

from __future__ import annotations

import base64
import io
import logging
import secrets
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from computer.types import BackendError, BackendErrorKind, Rect, ScreenCapture
from config.settings import Settings

log = logging.getLogger("agent.browser.capture")


def capture_from_jpeg(
    payload: bytes,
    settings: Settings,
    *,
    save: bool = True,
    prefix: str = "browser",
    region: Rect | None = None,
) -> ScreenCapture:
    """Downscale *payload* to the configured max edge and store it on disk."""
    if not payload:
        raise BackendError(BackendErrorKind.FAILED, "Chrome returned an empty screenshot")
    try:
        image = Image.open(io.BytesIO(payload))
        image.load()
        image = image.convert("RGB")
    except Exception as exc:
        raise BackendError(
            BackendErrorKind.FAILED, f"cannot decode the browser screenshot: {exc}"
        ) from exc

    original_width, original_height = image.size
    if original_width == 0 or original_height == 0:
        raise BackendError(BackendErrorKind.FAILED, "browser screenshot is empty")

    max_edge = settings.screenshot_max_edge
    if max(original_width, original_height) > max_edge:
        ratio = max_edge / max(original_width, original_height)
        resized = (
            max(1, round(original_width * ratio)),
            max(1, round(original_height * ratio)),
        )
        image = image.resize(resized, Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=settings.screenshot_jpeg_quality, optimize=True)
    data = buffer.getvalue()

    path: Path | None = None
    if save:
        settings.screenshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        path = settings.screenshot_dir / f"{prefix}-{stamp}-{secrets.token_hex(3)}.jpg"
        path.write_bytes(data)

    return ScreenCapture(
        path=path,
        width=image.width,
        height=image.height,
        bytes=len(data),
        base64_jpeg=base64.b64encode(data).decode("ascii"),
        scale=round(image.width / original_width, 4),
        region=region,
    )


__all__ = ["capture_from_jpeg"]
