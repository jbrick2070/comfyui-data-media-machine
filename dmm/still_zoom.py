"""A slow camera move over a picture. Nothing in the picture is invented.

Used where a video model would replace the subject: it turned real satellite
clouds into land that does not exist, and drew houses on an empty sea.
"""
from __future__ import annotations

import math
from pathlib import Path

ZOOM_PER_S = 0.03


def write_zoom(still: Path, out: Path, size: tuple[int, int], frames: int, fps: float, inward: bool = True) -> int:
    """Write ``frames`` frames of ``still`` to ``out``; returns the frame count."""
    from PIL import Image

    from .globe import _write_clip

    w, h = size
    most = 1.0 + ZOOM_PER_S * frames / fps
    with Image.open(still) as src:
        img = src.convert("RGB")
    fit = max(w * most / img.width, h * most / img.height)
    img = img.resize((math.ceil(img.width * fit), math.ceil(img.height * fit)), Image.Resampling.LANCZOS)

    def pictures():
        for i in range(frames):
            t = i / max(1, frames - 1)
            zoom = most ** (t if inward else 1.0 - t)
            half_w, half_h = w * most / zoom / 2, h * most / zoom / 2
            cx, cy = img.width / 2, img.height / 2
            yield img.transform(size, Image.Transform.EXTENT, (cx - half_w, cy - half_h, cx + half_w, cy + half_h),
                                Image.Resampling.BICUBIC)

    return _write_clip(pictures(), size, fps, 1, out)
