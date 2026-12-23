"""Health checks a camera frame must pass before it may drive a shot.

A frame is rejected when it:
  * does not decode as an image, or is absurdly large;
  * is dark (mean luminance below DARK_MEAN): night or a dead camera;
  * is a placeholder card (almost no detail, or one flat colour);
  * is too old by the provider's own timestamp (MAX_AGE_S);
  * is frozen: structurally the same as the last frame we saw from this camera
    more than FROZEN_AFTER_S ago (SSIM above FROZEN_SSIM).

Rejection is always a short reason; the scene chooser then tries the next
camera, and finally a labelled synthetic scene.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass

import numpy as np

from . import paths

DARK_MEAN = 22.0
PLACEHOLDER_STD = 9.0
PLACEHOLDER_FLAT_FRACTION = 0.6
MAX_AGE_S = 20 * 60
FROZEN_SSIM = 0.995
FROZEN_AFTER_S = 15 * 60
MAX_PIXELS = 25_000_000
MIN_SIDE = 160


@dataclass
class Health:
    ok: bool
    reason: str
    mean: float = 0.0
    std: float = 0.0
    width: int = 0
    height: int = 0


def _gray_small(img) -> np.ndarray:
    g = img.convert("L")
    g.thumbnail((256, 256))
    return np.asarray(g, dtype=np.float64)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Global SSIM of two grey images (resized to the smaller shape)."""
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = ((a - ma) * (b - mb)).mean()
    return float(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2)))


def decode(jpeg: bytes):
    from PIL import Image

    img = Image.open(io.BytesIO(jpeg))
    if img.width * img.height > MAX_PIXELS:
        raise ValueError("image too large")
    img.load()
    return img.convert("RGB")


def check_frame(jpeg: bytes, observed_at: float | None, now: float, camera_key: str = "") -> Health:
    try:
        img = decode(jpeg)
    except Exception:
        return Health(False, "not a readable image")
    if min(img.width, img.height) < MIN_SIDE:
        return Health(False, "image too small", width=img.width, height=img.height)
    g = _gray_small(img)
    mean, std = float(g.mean()), float(g.std())
    base = dict(mean=round(mean, 1), std=round(std, 1), width=img.width, height=img.height)
    if mean < DARK_MEAN:
        return Health(False, "too dark (night or camera off)", **base)
    hist, _ = np.histogram(g, bins=32, range=(0, 256))
    if std < PLACEHOLDER_STD or hist.max() / g.size > PLACEHOLDER_FLAT_FRACTION:
        return Health(False, "looks like a placeholder card", **base)
    if observed_at is not None and now - observed_at > MAX_AGE_S:
        return Health(False, f"frame is {int((now - observed_at) / 60)} minutes old", **base)
    if camera_key and _is_frozen(camera_key, g, now):
        return Health(False, "frozen: same picture as earlier", **base)
    return Health(True, "", **base)


def _is_frozen(camera_key: str, g: np.ndarray, now: float) -> bool:
    """Compare with the last frame seen from this camera, then remember this one."""
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in camera_key)[:96]
    folder = paths.sub_dir("cache", "frame_memory")
    npy, meta = folder / f"{safe}.npy", folder / f"{safe}.json"
    frozen = False
    if npy.exists() and meta.exists():
        try:
            with open(meta, encoding="utf-8") as fh:
                seen_at = float(json.load(fh)["seen_at"])
            prev = np.load(npy, allow_pickle=False)
            if now - seen_at >= FROZEN_AFTER_S and ssim(prev, g) >= FROZEN_SSIM:
                frozen = True
        except (OSError, ValueError, KeyError):
            frozen = False
    if not frozen:
        np.save(npy, g.astype(np.uint8), allow_pickle=False)
        with open(meta, "w", encoding="utf-8") as fh:
            json.dump({"seen_at": now}, fh)
    return frozen
