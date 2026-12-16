"""Screenshot capture with mss + Pillow, downscaled for vision models."""

from __future__ import annotations

import base64
import io
import logging
import secrets
from datetime import UTC, datetime
from pathlib import Path

import mss
from PIL import Image

from computer.types import BackendError, BackendErrorKind, Rect, ScreenCapture
from config.settings import Settings

log = logging.getLogger("agent.desktop.screenshot")


def grab_screen(
    settings: Settings,
    *,
    region: Rect | None = None,
    save: bool = True,
) -> ScreenCapture:
    try:
        with mss.MSS() as grabber:
            monitors = grabber.monitors
            if region is not None:
                target = {
                    "left": region.left,
                    "top": region.top,
                    "width": max(1, region.width),
                    "height": max(1, region.height),
                }
            else:
                target = monitors[0] if len(monitors) > 2 else monitors[1]
            raw = grabber.grab(target)
    except (mss.ScreenShotError, OSError) as exc:
        raise BackendError(
            BackendErrorKind.FAILED, f"screen capture failed: {exc}", retryable=True
        ) from exc

    original_width, original_height = raw.size
    if original_width == 0 or original_height == 0:
        raise BackendError(BackendErrorKind.FAILED, "screen capture returned an empty image")

    image = Image.frombytes("RGB", raw.size, raw.rgb)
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
    payload = buffer.getvalue()

    path: Path | None = None
    if save:
        settings.screenshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        path = settings.screenshot_dir / f"screen-{stamp}-{secrets.token_hex(3)}.jpg"
        path.write_bytes(payload)

    return ScreenCapture(
        path=path,
        width=image.width,
        height=image.height,
        bytes=len(payload),
        base64_jpeg=base64.b64encode(payload).decode("ascii"),
        scale=round(image.width / original_width, 4),
        region=region,
    )


def image_from_base64(payload: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(payload)))


__all__ = ["grab_screen", "image_from_base64"]
