"""A still drawn from the data, for shots with no usable camera.

CPU-only and deterministic: a sky gradient for the time of day and cloud
cover, a horizon, and weather marks (rain, snow, fog). It is deliberately
illustrative, never photographic, so it cannot pass for a real camera; the
on-screen label says so as well. (A Z-Image Turbo backend can replace this
renderer on GPUs; the label rule is the same.)
"""
from __future__ import annotations

import math
import random

from PIL import Image, ImageDraw, ImageFilter

from .geo import LAND, TOWN, WATER
from .providers.feeds import rain_falls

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


def _clouds(img: Image.Image, weather: dict, key: str, horizon: int, rng: random.Random,
            drift: float | None = None) -> Image.Image:
    """Clouds for the measured cover. With ``drift`` (in widths of the sky) they
    keep their shapes from picture to picture, move, and fade in and out."""
    w, h = img.size
    s = w / WIDTH
    layer = Image.new("L", img.size, 0)
    cd = ImageDraw.Draw(layer)
    cover = weather.get("cloud_pct")
    if drift is not None:
        rng = random.Random(5)  # noqa: S311 -- drawing, not security
        for i in range(26):
            cx, cy, r = rng.random(), rng.random(), rng.randint(60, 220) * s
            depth, speed = rng.randint(60, 160), rng.uniform(0.8, 1.3)
            shown = min(1.0, (20 if cover is None else cover) / 4 - i)
            if shown <= 0:
                break
            x, y = ((cx + drift * speed) % 1.3 - 0.15) * w, cy * max(1, horizon * 0.7)
            cd.ellipse([x - r, y - r / 3, x + r, y + r / 3], fill=int(depth * shown))
        cover = 0
    for _ in range(int((20 if cover is None else cover) / 4)):
        cx, cy = rng.randint(int(-100 * s), w), rng.randint(0, max(1, int(horizon * 0.7)))
        r = rng.randint(int(60 * s), int(220 * s))
        cd.ellipse([cx - r, cy - r // 3, cx + r, cy + r // 3], fill=rng.randint(60, 160))
    layer = layer.filter(ImageFilter.GaussianBlur(28 * s))
    tint = (70, 74, 86) if key in ("night", "day_storm") else (236, 238, 242)
    return Image.composite(Image.new("RGB", img.size, tint), img, layer)


def _weather_marks(img: Image.Image, weather: dict, rng: random.Random, phase: float = 0.0) -> Image.Image:
    """Rain, snow and fog over the picture. Rain leans with the measured wind;
    ``phase`` (seconds) moves the drops for an animated scene."""
    cond = (weather.get("condition") or "").lower()
    w, h = img.size
    s = w / WIDTH
    px = ImageDraw.Draw(img)
    if rain_falls(cond):
        lean = min(20.0, 3 + (weather.get("wind_kmh") or 0) * 0.3)
        for _ in range(900 if "heavy" in cond else 450):
            x, y = rng.randint(0, w), rng.randint(0, h)
            y = (y + phase * 1100 * s) % h
            x = (x - phase * 1100 * s * lean / 22) % w
            px.line([(x, y), (x - lean * s, y + 22 * s)], fill=(190, 200, 215), width=max(1, round(s)))
    if "snow" in cond:
        drift = (weather.get("wind_kmh") or 0) * 4 * s
        for _ in range(700):
            x, y, r = rng.randint(0, w), rng.randint(0, h), rng.randint(1, 3) * s
            x, y = (x + phase * drift) % w, (y + phase * 130 * s) % h
            px.ellipse([x - r, y - r, x + r, y + r], fill=(245, 245, 250))
    if "fog" in cond:
        img = Image.blend(img, Image.new("RGB", img.size, (196, 198, 202)), 0.45)
    return img


def _sea(size: tuple[int, int], horizon: int, sky: tuple, light: float, wave_m: float, phase: float, glint):
    """Open water below the horizon: a few swells crossing, seen in perspective.
    ``glint`` is the sun's (x, strength) on the picture, or None."""
    import numpy as np

    w, h = size[0] // 2, (size[1] - horizon) // 2
    down = (np.arange(h) + 0.7)[:, None] / h
    far = 26.0 / down                                   # metres from the eye, near the horizon first
    x, z = (np.arange(w)[None, :] / w - 0.5) * far * 1.6, np.broadcast_to(far, (h, w))
    slope = np.zeros((h, w))
    for length, angle, share in ((46, 0.35, 1.0), (27, -0.5, 0.7), (15, 1.1, 0.45), (8, 0.1, 0.3), (4.6, -1.0, 0.2)):
        k = 2 * math.pi / length
        ripple = np.cos(k * (x * math.sin(angle) + z * math.cos(angle)) + math.sqrt(9.81 * k) * phase)
        slope += share * ripple * np.clip(length / (far * 0.09), 0, 1)   # too fine to see far away
    slope *= 0.35 + 0.3 * min(4.0, wave_m)
    top, hor = (np.array(c, float) for c in sky)
    water = np.array((24, 66, 104), float) * light * 0.75 + top * 0.25
    mirror = np.clip(0.75 * (1 - down) ** 3 + 0.10 * slope, 0, 0.9)[..., None]
    img = water + (hor - water) * mirror + (slope * 9 * light)[..., None]
    if glint is not None:
        gx, strength = glint
        spread = 0.03 + 0.10 * down
        beam = np.exp(-(((np.arange(w)[None, :] / w) - gx) / spread) ** 2) * np.clip(slope + 0.35, 0, 1)
        img += (beam * strength)[..., None] * np.array((255, 214, 150), float)
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    return out.resize((size[0], size[1] - horizon), Image.Resampling.BICUBIC)


def snow_cover(weather: dict) -> float:
    """How white the ground is, 0 to 1: from the depth of the snow, or where nobody
    reports it, white while snow falls. Four centimetres hide the ground."""
    depth = weather.get("snow_m")
    if depth is None:
        return 1.0 if "snow" in (weather.get("condition") or "").lower() else 0.0
    return min(1.0, max(0.0, depth / 0.04))


def _whiter(ground: tuple, weather: dict) -> tuple:
    cover, night = snow_cover(weather), max(ground) < 60
    return tuple(int(g + (s - g) * cover) for g, s in zip(ground, (92, 98, 112) if night else (216, 222, 230)))


def _hills(px, w: int, h: int, horizon: int, ground: tuple, seed: int) -> None:
    """Low, bare hills in three rows, for land where nobody lives."""
    rng = random.Random(seed)  # noqa: S311 -- drawing, not security
    for row, shade in enumerate((0.72, 0.86, 1.0)):
        waves = [(rng.uniform(0.8, 3.2) * (k + 1), rng.uniform(0, 6.3), 1 / (k + 1)) for k in range(4)]
        base, high = horizon + row * h * 0.07, h * (0.055 - 0.012 * row)
        line = [(x, base - high * (1 + sum(a * math.sin(f * 2 * math.pi * x / w + at) for f, at, a in waves) / 2.1))
                for x in range(0, w + 8, 8)]
        px.polygon([*line, (w + 8, h), (0, h)], fill=tuple(int(c * shade) for c in ground))


def scene(weather: dict, key: str, lat: float, lon: float, unix: float, size: tuple[int, int], seed: int = 0,
          marine: dict | None = None, drift: float = 0.0, phase: float = 0.0, setting: str = TOWN) -> Image.Image:
    """Where there is no map to draw: the sky of one moment over open water, over bare
    hills far from any town, or over a plain skyline (``setting``, see dmm.geo). The view
    faces the sun's side of the sky."""
    from .sun import sun_position

    w, h = size
    rng = random.Random(seed)  # noqa: S311 -- drawing, not security
    top, hor = _SKIES[key]
    horizon = int(h * 0.56)
    img = Image.new("RGB", size)
    px = ImageDraw.Draw(img)
    for y in range(horizon):
        t = y / max(1, horizon - 1)
        px.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, hor)))
    cloud = weather.get("cloud_pct") or 0
    if key == "night" and cloud < 70:
        for _ in range(160):
            x, y, b = rng.randint(0, w), rng.randint(0, horizon), rng.randint(90, 200)
            px.ellipse([x, y, x + w // 1000, y + w // 1000], fill=(b, b, min(255, b + 20)))
    alt, az = sun_position(lat, lon, unix)
    aside = (az - (180 if lat >= 0 else 0) + 540) % 360 - 180       # degrees from the middle of the picture
    sun_x, sun_y, r = w * (0.5 + aside / 180), horizon * (1 - alt / 75), w * 0.018
    glint = None
    if alt > -1 and cloud < 85:
        px.ellipse([sun_x - r, sun_y - r, sun_x + r, sun_y + r], fill=(255, 240, 200) if alt > 7 else (255, 196, 120))
        glint = (sun_x / w, 0.85 * (1 - cloud / 100) * max(0.25, 1 - alt / 90))
    img = _clouds(img, weather, key, horizon, rng, drift)
    light = {"night": 0.5, "dusk": 0.6, "day_storm": 0.6, "day_cloudy": 0.8}.get(key, 1.0)
    wave_m = (marine or {}).get("wave_m")
    ground = tuple(int(c * light) for c in (54, 62, 58))
    if setting == WATER or (setting == TOWN and wave_m is not None):
        img.paste(_sea(size, horizon, (top, hor), light, 1.0 if wave_m is None else float(wave_m), phase, glint), (0, horizon))
    elif setting == LAND:
        bare = _whiter((112, 108, 92), weather)
        _hills(ImageDraw.Draw(img), w, h, horizon, tuple(int(c * light) for c in bare), seed)
    else:
        px = ImageDraw.Draw(img)
        px.rectangle([0, horizon, w, h], fill=ground)
        towers, x = random.Random(seed), 0  # noqa: S311 -- drawing, not security
        while x < w:
            tw, th = towers.randint(w // 42, w // 12), towers.randint(h // 32, h // 5)
            px.rectangle([x, horizon - th, x + tw, horizon], fill=tuple(int(c * 0.7) for c in ground))
            x += tw + towers.randint(0, w // 70)
    return _weather_marks(img, weather, random.Random(seed + 1), phase)  # noqa: S311 -- drawing


def render(weather: dict, seed: int = 0, golden_hour: bool = False, marine: dict | None = None, setting: str = TOWN) -> Image.Image:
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
    at_sea = setting == WATER or bool(setting == TOWN and marine and marine.get("wave_m") is not None and not weather.get("station"))
    ground = (24, 54, 86) if at_sea else ((22, 26, 30) if key == "night" else (54, 62, 58))
    px.rectangle([0, horizon, WIDTH, HEIGHT], fill=ground)
    if at_sea:
        for _ in range(140):
            y = rng.randint(horizon + 4, HEIGHT - 2)
            x = rng.randint(0, WIDTH)
            px.line([(x, y), (x + rng.randint(20, 90), y)], fill=(70, 110, 150), width=2)
    elif setting == LAND:
        _hills(px, WIDTH, HEIGHT, horizon, _whiter((40, 42, 44) if key == "night" else (112, 108, 92), weather), seed)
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
    img = _clouds(img, weather, key, horizon, rng)
    return _weather_marks(img, weather, rng)
