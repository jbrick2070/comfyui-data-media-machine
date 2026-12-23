"""Did a camera clip stay on the scene the camera saw?

A small video model can tilt the view or grow a new skyline while the cars drive
on, and a shot labelled as a live camera must not show that. Two numbers decide:
how much of the background has clearly changed by the end, and how much of the
picture anything moves across.
"""
from __future__ import annotations

from pathlib import Path

SIZE = (384, 224)
#: From 41 clips compared with their stills on the RTX 4060: the ones that kept
#: the scene changed 13% or less, the ones that did not changed 28% or more.
MAX_CHANGED = 0.20
MIN_MOVING = 0.01


def measure(clip: str | Path, still: str | Path, canvas: tuple[int, int]) -> tuple[float, float]:
    """``(changed, moving)``, each a share of the picture from 0 to 1."""
    import numpy as np
    from PIL import Image, ImageFilter

    def soft(pixels):
        return np.asarray(Image.fromarray(pixels.astype("uint8")).filter(ImageFilter.GaussianBlur(2)), np.float32)

    frames = _frames(clip)
    with Image.open(still) as src:
        seen = np.asarray(_crop_to(src.convert("RGB"), canvas).resize(SIZE, Image.Resampling.LANCZOS))
    # Cars pass, so the middle value of the last second is the background. Only the
    # top third counts: roads fill the rest.
    last = np.median(frames[-25:], axis=0)
    top = SIZE[1] // 3
    changed = (np.abs(soft(last) - soft(seen)).mean(axis=2)[:top] > 25).mean()
    grey = frames.mean(axis=3, dtype=np.float32)
    step = min(12, len(grey) - 1)
    moving = (np.abs(grey[step:] - grey[:-step]) > 25).any(axis=0).mean() if step > 0 else 0.0
    return float(changed), float(moving)


def verdict(changed: float, moving: float) -> str:
    """Why the clip cannot be used, or ``""``."""
    if changed > MAX_CHANGED:
        return "the model changed %d%% of the background" % round(changed * 100)
    if moving < MIN_MOVING:
        return "nothing moves"
    return ""


def _crop_to(img, canvas: tuple[int, int]):
    """The centre crop the lane makes of a still before it animates it."""
    scale = max(canvas[0] / img.width, canvas[1] / img.height)
    w, h = canvas[0] / scale, canvas[1] / scale
    x, y = (img.width - w) / 2, (img.height - h) / 2
    return img.crop((round(x), round(y), round(x + w), round(y + h)))


def _frames(clip: str | Path):
    import numpy as np

    from .._shared import proc
    from ..assemble.mux import _ffmpeg

    argv = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(clip), "-vf", "scale=%d:%d:flags=area" % SIZE,
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    done = proc.run(argv, stdout=proc.PIPE, stderr=proc.DEVNULL, timeout=120)
    frames = np.frombuffer(done.stdout, np.uint8)
    size = SIZE[0] * SIZE[1] * 3
    if done.returncode != 0 or frames.size < size:
        raise RuntimeError("could not read the clip back to check it")
    return frames[: frames.size // size * size].reshape(-1, SIZE[1], SIZE[0], 3)
