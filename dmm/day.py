"""The last 24 hours of a place, drawn from data: the sun's real path, the weather
hour by hour, and the real streets where the map has them. Nothing is generated.

A drawing job is a plain dict, so a helper process can draw its share of the
pictures (:mod:`dmm.drawing`). ``painter(job)`` returns a function that draws
picture ``i``. Jobs are ``town_day``, ``sky_day`` (open sea, or no map),
``inset`` (a live camera still over the town), ``flyover``, ``slice`` and ``opener``.
"""
from __future__ import annotations

from . import paths
from .contracts import DAY_MAP_LABEL, DAY_MAP_SANTA_LABEL, DAY_SKY_LABEL, DAY_SKY_SANTA_LABEL
from .geo import TOWN

DAY_S = 86400.0
#: Pictures in a drawn day, shared between the shots that show it.
DAY_PICTURES = 125
#: How far the camera swings around the town during one shot, in degrees.
SWING = 50.0
#: Cloud drift over the whole day, in widths of the sky.
DRIFT = 1.6

#: The hourly values a drawing uses.
SERIES = ("temp_c", "humidity_pct", "code", "cloud_pct", "wind_kmh")
LABELS = {"town_day": DAY_MAP_LABEL, "sky_day": DAY_SKY_LABEL}
SANTA_LABELS = {"town_day": DAY_MAP_SANTA_LABEL, "sky_day": DAY_SKY_SANTA_LABEL}


def covers(hours: dict | None, start: float, end: float) -> bool:
    """True when the hourly weather reaches over the whole span."""
    times = (hours or {}).get("time") or []
    return len(times) > 1 and times[0] <= start and times[-1] >= end - 3600


def weather_at(hours: dict, t: float) -> dict:
    """The weather at one moment, between the hourly values."""
    import numpy as np

    from .providers.feeds import WMO_CODES

    times = hours.get("time") or []
    if not times:
        return {}

    def value(name, digits=1):
        pairs = [(a, b) for a, b in zip(times, hours.get(name) or []) if b is not None]
        return round(float(np.interp(t, *zip(*pairs))), digits) if pairs else None

    codes = hours.get("code") or []
    nearest = min(range(len(times)), key=lambda i: (abs(times[i] - t), -times[i]))      # at half past, the hour to come
    code = codes[nearest] if nearest < len(codes) else None
    out = {name: value(name) for name in ("temp_c", "humidity_pct", "cloud_pct", "wind_kmh")}
    return dict(out, snow_m=value("snow_m", 3), code=code, condition=WMO_CODES.get(code, ""))


def _skies(lat: float, lon: float, hours: dict, t: float) -> dict[str, float]:
    """How much of each kind of sky to show, so dusk and dawn fade instead of jump."""
    from .sun import sun_position
    from .synthetic_still import _sky_key

    seen: dict[str, float] = {}
    for step in range(-3, 4):
        when = t + step * 600
        alt, _ = sun_position(lat, lon, when)
        w = weather_at(hours, when)
        key = _sky_key(alt > -6, w["cloud_pct"], w["condition"], -6 < alt < 7 and (w["cloud_pct"] or 0) < 85)
        seen[key] = seen.get(key, 0.0) + 1 / 7
    return seen


def _blend(skies: dict[str, float], draw):
    """The same picture under each sky, mixed by weight."""
    import numpy as np
    from PIL import Image

    if len(skies) == 1:
        return draw(next(iter(skies))).convert("RGB")
    total = sum(np.asarray(draw(key).convert("RGB"), np.float32) * share for key, share in skies.items())
    return Image.fromarray(np.clip(total + 0.5, 0, 255).astype(np.uint8), "RGB")


def town(lat: float, lon: float):
    """The map around a point, or None where there is nothing to draw."""
    from . import place_scene
    from .maptiles import MapUnavailable

    try:
        return place_scene.load(lat, lon)
    except MapUnavailable:
        return None


def _day_painter(job: dict):
    from . import place_scene, synthetic_still

    lat, lon, hours, size = job["lat"], job["lon"], job["hours"], tuple(job["size"])
    first, last = job["part"]
    place = town(lat, lon) if job["kind"] == "town_day" else None
    if job["kind"] == "town_day" and place is None:
        raise RuntimeError("the map went away between choosing the shot and drawing it")
    add = None
    if job.get("santa"):
        from . import visitor
        add = visitor.over_town(job, times(job), 25 / 2)

    def picture(i: int):
        view = place_scene.view_for(place, job["role"], job["index"], turn=SWING * (i / max(1, job["count"] - 1) - 0.5)) if place else None
        img = drawn(i, view)
        if add:
            add(img, i, view)
        return img

    def drawn(i: int, view):
        v = i / max(1, job["count"] - 1)
        u = first + (last - first) * v              # how much of the day has passed
        t = job["start"] + (job["end"] - job["start"]) * u
        weather, phase, drift = weather_at(hours, t), i * 0.08, u * DRIFT
        if place is None:
            return _blend(_skies(lat, lon, hours, t), lambda key: synthetic_still.scene(
                weather, key, lat, lon, t, size, seed=job["seed"], marine=job.get("marine"), drift=drift, phase=phase,
                setting=job.get("setting", TOWN)))
        return _blend(_skies(lat, lon, hours, t), lambda key: place_scene.draw(
            place, view, weather, t, size, seed=job["seed"], phase=phase, supersample=1.0, key=key, drift=drift))

    return picture


def _inset_painter(job: dict):
    """The camera's own picture, whole and still, while the drawn town turns behind it."""
    from PIL import Image, ImageDraw, ImageEnhance

    from . import place_scene, synthetic_still
    from .sun import sun_position

    size, weather, now = tuple(job["size"]), job["weather"], job["now"]
    W, H = size
    place = town(job["lat"], job["lon"])
    with Image.open(paths.from_rel(job["still_path"])) as src:
        photo = src.convert("RGB")
    fit = min(W * 0.60 / photo.width, H * 0.70 / photo.height)
    photo = photo.resize((round(photo.width * fit), round(photo.height * fit)), Image.Resampling.LANCZOS)
    x, y, edge = round(W * 0.03), round(H * 0.10), max(2, H // 240)     # the credits go on the right
    pass_by = light = None
    if job.get("santa") and job["santa"]["way"] != "street":
        from . import sleigh, visitor
        light = sleigh.MOONLIGHT if sun_position(job["lat"], job["lon"], now)[0] < visitor.DUSK else sleigh.DAYLIGHT
        pass_by = visitor.Crossing(job["santa"], size, job["count"] / 12.5 * 0.9, 0.13 * H, lambda u: H * (0.34 - 0.10 * u), 0.45, 1.15)

    def picture(i: int):
        v, phase = i / max(1, job["count"] - 1), i * 0.08
        if place is None:
            alt, _ = sun_position(job["lat"], job["lon"], now)
            key = synthetic_still._sky_key(alt > -6, weather.get("cloud_pct"), weather.get("condition") or "", -6 < alt < 7)
            img = synthetic_still.scene(weather, key, job["lat"], job["lon"], now, size, seed=job["seed"],
                                        marine=job.get("marine"), drift=phase * 0.02, phase=phase, setting=job.get("setting", TOWN))
        else:
            view = place_scene.view_for(place, "wide", job["index"], turn=SWING * (v - 0.5))
            img = place_scene.draw(place, view, weather, now, size, seed=job["seed"], phase=phase, supersample=1.0,
                                   max_buildings=1200)
        img = ImageEnhance.Brightness(img.convert("RGB")).enhance(0.9)
        if pass_by:                      # comes out from behind the photo
            pass_by.paint(img, i / 12.5, (0.0, 0.0), light)
        ImageDraw.Draw(img).rectangle([x - edge, y - edge, x + photo.width + edge - 1, y + photo.height + edge - 1],
                                      fill=(255, 220, 120))
        img.paste(photo, (x, y))
        return img

    return picture


def painter(job: dict):
    """A function that draws picture ``i`` of a job."""
    if job["kind"] in LABELS:
        return _day_painter(job)
    if job["kind"] == "inset":
        return _inset_painter(job)
    from . import flight, globe, ground

    return {"flyover": globe.flyover_painter, "opener": globe.opener_painter, "slice": ground.painter,
            "flight": flight.painter}[job["kind"]](job)


def times(job: dict) -> list[float]:
    """The moment each picture of a drawn day shows."""
    first, last = job["part"]
    span = job["end"] - job["start"]
    return [job["start"] + span * (first + (last - first) * i / max(1, job["count"] - 1)) for i in range(job["count"])]
