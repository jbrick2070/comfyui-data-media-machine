"""A still drawn from the data, for shots with no usable camera.

CPU-only and deterministic: a sky gradient for the time of day and cloud
cover, a horizon, and weather marks (rain, snow, fog). It is deliberately
illustrative, never photographic, so it cannot pass for a real camera; the
on-screen label says so as well. (A Z-Image Turbo backend can replace this
renderer on GPUs; the label rule is the same.)
"""
from __future__ import annotations

import random

from PIL import Image, ImageDraw, ImageFilter

WIDTH, HEIGHT = 1664, 960

_SKIES = {  # (top, horizon) colours
    "day_clear": ((52, 118, 196), (170, 206, 236)),
    "day_cloudy": ((112, 124, 138), (182, 188, 196)),
    "day_storm": ((52, 58, 70), (104, 110, 120)),
    "dusk": ((40, 48, 104), (236, 140, 84)),
    "night": ((6, 10, 28), (30, 40, 74)),
}


def _sky_key(is_day: bool | None, cloud_pct, condition: str, golden: bool) -> str:
    cond = (condition or "").lower()
    if is_day is False:
        return "night"
    if golden:
        return "dusk"
    if any(w in cond for w in ("thunder", "heavy")):
        return "day_storm"
    if (cloud_pct or 0) >= 70 or any(w in cond for w in ("overcast", "rain", "drizzle", "snow", "fog", "shower")):
        return "day_cloudy"
    return "day_clear"


def render(weather: dict, seed: int = 0, golden_hour: bool = False, marine: dict | None = None) -> Image.Image:
    rng = random.Random(seed)  # noqa: S311 -- drawing, not security
    cond = (weather.get("condition") or "").lower()
    key = _sky_key(weather.get("is_day"), weather.get("cloud_pct"), cond, golden_hour)
    top, hor = _SKIES[key]
    img = Image.new("RGB", (WIDTH, HEIGHT))
    px = ImageDraw.Draw(img)
    horizon = int(HEIGHT * 0.68)
    for y in range(horizon):
        t = y / max(1, horizon - 1)
        px.line([(0, y), (WIDTH, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, hor)))
    # ground or sea
    at_sea = bool(marine and marine.get("wave_m") is not None and not weather.get("station"))
    ground = (24, 54, 86) if at_sea else ((22, 26, 30) if key == "night" else (54, 62, 58))
    px.rectangle([0, horizon, WIDTH, HEIGHT], fill=ground)
    if at_sea:
        for _ in range(140):
            y = rng.randint(horizon + 4, HEIGHT - 2)
            x = rng.randint(0, WIDTH)
            px.line([(x, y), (x + rng.randint(20, 90), y)], fill=(70, 110, 150), width=2)
    else:  # a low skyline silhouette
        x = 0
        while x < WIDTH:
            w = rng.randint(40, 140)
            h = rng.randint(30, 190)
            px.rectangle([x, horizon - h, x + w, horizon], fill=tuple(max(0, c - 18) for c in ground))
            if key == "night":
                for _ in range(rng.randint(0, 6)):
                    wx, wy = rng.randint(x + 4, x + w - 6), rng.randint(horizon - h + 4, horizon - 6)
                    px.rectangle([wx, wy, wx + 4, wy + 5], fill=(230, 200, 120))
            x += w + rng.randint(0, 24)
    # clouds
    clouds = Image.new("L", (WIDTH, HEIGHT), 0)
    cd = ImageDraw.Draw(clouds)
    for _ in range(int((weather.get("cloud_pct") or 20) / 4)):
        cx, cy = rng.randint(-100, WIDTH), rng.randint(0, int(horizon * 0.7))
        r = rng.randint(60, 220)
        cd.ellipse([cx - r, cy - r // 3, cx + r, cy + r // 3], fill=rng.randint(60, 160))
    clouds = clouds.filter(ImageFilter.GaussianBlur(28))
    tint = (70, 74, 86) if key in ("night", "day_storm") else (236, 238, 242)
    img = Image.composite(Image.new("RGB", img.size, tint), img, clouds)
    px = ImageDraw.Draw(img)
    # precipitation and fog
    if any(w in cond for w in ("rain", "drizzle", "shower", "thunder")):
        n = 900 if "heavy" in cond else 450
        for _ in range(n):
            x, y = rng.randint(0, WIDTH), rng.randint(0, HEIGHT)
            px.line([(x, y), (x - 6, y + 22)], fill=(190, 200, 215), width=1)
    if "snow" in cond:
        for _ in range(700):
            x, y, r = rng.randint(0, WIDTH), rng.randint(0, HEIGHT), rng.randint(1, 3)
            px.ellipse([x - r, y - r, x + r, y + r], fill=(245, 245, 250))
    if "fog" in cond:
        img = Image.blend(img, Image.new("RGB", img.size, (196, 198, 202)), 0.45)
    return img
