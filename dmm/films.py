"""Time-lapse films from real pictures: satellite views and roadside cameras.

Each picture keeps the time it was taken, and the overlay shows that time while
the picture is up. Where pictures are far apart, one dissolves into the next;
no picture is altered otherwise, apart from a marker on the satellite views.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import math
import time
from pathlib import Path

from . import net, paths
from .contracts import CAMERA_FILM_LABEL, CAMERA_FILM_SANTA_LABEL, DUSK_NOTE, SATELLITE_LABEL, TRAIL_NOTE
from .geo import haversine_km
from .providers.cameras import CAMERA_PROVIDERS, GIBS_HOSTS, GIBS_LAYERS, gibs_passes, gibs_urls

FPS = 25.0
#: About how long a film runs, and the longest one picture stays up.
FILM_S, LONGEST_SHOW = 11.5, 24     # seconds, video frames
#: NASA's 10-minute colour pictures: layer prefix -> longitude under the satellite.
GOES = {"GOES-East": -75.2, "GOES-West": -137.2}
#: Beyond this angle from the point under the satellite the view is too slanted.
GOES_REACH_DEG = 62.0
GOES_STEPS, GOES_LAG_S = 144, 7200
GEOCOLOR_CREDIT = "GeoColor: CIRA / NOAA"
DAYS = 10
HALF_KM, WIDE_HALF_KM, DAILY_HALF_KM = 520.0, 1700.0, 300.0
#: Asked from NASA at this size: finer than the satellites see at these widths.
ASK = (1280, 736)
#: A camera film needs this many different pictures.
FEWEST_CAMERA = 8


class NoFilm(RuntimeError):
    """There are not enough pictures for a film; the message says why."""


def _fetch(urls: list, hosts: tuple, headers: dict | None = None, workers: int = 12) -> list:
    """Every response, in order; None where a picture could not be had."""
    def one(url):
        try:
            return net.fetch(url, allowed_hosts=hosts, timeout=25, max_bytes=6 * 1024 * 1024, headers=headers)
        except net.FetchError:
            return None

    with cf.ThreadPoolExecutor(workers, thread_name_prefix="dmm-film") as pool:
        return list(pool.map(one, urls))


def _picture(body: bytes):
    """A decoded picture, or None when it is broken, empty or one flat colour."""
    import numpy as np
    from PIL import Image

    try:
        img = Image.open(io.BytesIO(body)).convert("RGB")
    except (OSError, ValueError):
        return None
    small = np.asarray(img.resize((64, 36)).convert("L"), float)
    return img if small.max() >= 30 and small.std() >= 3 else None


def show_for(count: int, seconds: float = FILM_S) -> int:
    """How many video frames each of ``count`` pictures stays up."""
    return max(2, min(LONGEST_SHOW, math.ceil(seconds * FPS / count)))


def write_film(pictures: list, size: tuple[int, int], out: Path, prepare=None, seconds: float = FILM_S, over=None) -> dict:
    """Join ``(time, image bytes)`` rows into a silent clip of at least ``seconds``,
    unless there are too few pictures; returns the film record. ``over(picture, n)``
    may draw on the finished video frame ``n``, after one picture has faded into the next."""
    from PIL import Image

    from .globe import _write_clip
    from .scene import _fit

    show = show_for(len(pictures), seconds)
    fade = show // 2 if show >= 4 else 0

    def joined():
        last = None
        for _t, body in pictures:
            with Image.open(io.BytesIO(body)) as src:
                now = _fit(src.convert("RGB"), *size)
            if prepare:
                now = prepare(now)
            for k in range(show):
                yield Image.blend(last, now, (k + 1) / (fade + 1)) if last is not None and k < fade else now
            last = now

    frames = joined() if over is None else (over(img, n) for n, img in enumerate(joined()))
    count = _write_clip(frames, size, FPS, 1, out)
    return {"clip": paths.to_rel(out), "frames": count, "fps": FPS, "times": [float(t) for t, _ in pictures],
            "show": show, "clock": "minute"}


# ---------------- satellites ----------------
def side_by_side(bodies: list) -> bytes:
    """The parts of one satellite picture (see ``gibs_urls``) as one; empty when a part is missing."""
    from PIL import Image

    if not all(bodies):
        return b""
    if len(bodies) == 1:
        return bodies[0]
    try:
        parts = [Image.open(io.BytesIO(body)).convert("RGB") for body in bodies]
    except (OSError, ValueError):
        return b""
    whole, x = Image.new("RGB", (sum(p.width for p in parts), parts[0].height)), 0
    for part in parts:
        whole.paste(part, (x, 0))
        for edge, beside in ((x, x + 2), (x + part.width - 2, x + part.width - 3)):
            if part.width > 4 and 0 < edge < whole.width - 2:         # NASA darkens two columns at the line
                whole.paste(whole.crop((beside, 0, beside + 1, whole.height)).resize((2, whole.height)), (edge, 0))
        x += part.width
    out = io.BytesIO()
    whole.save(out, "JPEG", quality=95, subsampling=0)
    return out.getvalue()


def _from_above(loc: dict, moments: list, layer: str, half_km: float) -> list:
    """``(time, image bytes)`` for every ``(time, NASA's name for it)`` whose picture
    arrived and shows something."""
    asked = [gibs_urls(loc["lat"], loc["lon"], name, half_km=half_km, width=ASK[0], height=ASK[1], layer=layer)
             for _t, name in moments]
    answers = iter(_fetch([url for urls in asked for url in urls], GIBS_HOSTS))
    rows = []
    for (t, _name), urls in zip(moments, asked):
        body = side_by_side([r.body if r else b"" for r in (next(answers) for _ in urls)])
        if _picture(body):
            rows.append((t, body))
    return rows


def goes_for(lat: float, lon: float) -> str | None:
    """The 10-minute satellite that sees a place well, or None (Europe, Africa, most of Asia)."""
    best = min((haversine_km(lat, lon, 0.0, lon0) / 111.2, name) for name, lon0 in GOES.items())
    return best[1] if best[0] < GOES_REACH_DEG else None


def _marker(name: str):
    """Puts a ring and the name on the middle of the picture, where the place is."""
    from PIL import ImageDraw

    from .hud import _font

    def draw(img):
        d, s = ImageDraw.Draw(img), img.height / 960
        x, y, r, line = img.width / 2, img.height / 2, 9 * s, max(1, round(3 * s))
        d.ellipse([x - r - line, y - r - line, x + r + line, y + r + line], outline=(0, 0, 0), width=3 * line)
        d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 220, 120), width=line)
        d.text((x + 16 * s, y - 16 * s), name, font=_font(max(10, int(26 * s))), fill=(255, 255, 255),
               stroke_width=max(1, round(2 * s)), stroke_fill=(0, 0, 0))
        return img

    return draw


def satellite_day(loc: dict, now: float, size: tuple[int, int], out: Path, half_km: float = HALF_KM,
                  seconds: float = FILM_S, trail=None) -> tuple[dict, str, object]:
    """24 hours in 10-minute pictures: (film, label, last picture). Raises NoFilm.
    ``trail`` is Santa mode's gold line (see dmm.visitor.trail)."""
    layer = goes_for(loc["lat"], loc["lon"])
    if layer is None:
        raise NoFilm("no 10-minute satellite covers this place")
    end = int((now - GOES_LAG_S) // 600) * 600       # the newest pictures arrive late
    stamps = [end - (GOES_STEPS - 1 - k) * 600 for k in range(GOES_STEPS)]
    got = _from_above(loc, [(t, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))) for t in stamps],
                      layer + "_ABI_GeoColor", half_km)
    if len(got) < GOES_STEPS // 2:
        raise NoFilm("only %d of %d %s pictures arrived" % (len(got), GOES_STEPS, layer))
    add = trail([t for t, _body in got]) if trail else None
    show = show_for(len(got), seconds)

    def over(img, n: int):
        img = img.copy()
        add(img, n / show)
        return img

    film = write_film(got, size, out, _marker(loc["name"]), seconds, over if add else None)
    label = f"{SATELLITE_LABEL}, {layer}, 24 hours (city lights are a fixed map)"
    return film, label + (TRAIL_NOTE if add else ""), _picture(got[-1][1])


def satellite_days(loc: dict, now: float, size: tuple[int, int], out: Path) -> tuple[dict, str, object]:
    """One picture a day for the last days, anywhere with daylight: like satellite_day."""
    got: list = []
    for layer in GIBS_LAYERS:
        got = _from_above(loc, gibs_passes(loc["lon"], DAYS, now), layer, DAILY_HALF_KM)
        if len(got) >= DAYS // 2:
            break
    else:
        raise NoFilm("only %d of %d daily satellite pictures show anything" % (len(got), DAYS))
    film = dict(write_film(got, size, out, _marker(loc["name"])), clock="day")
    last = _picture(got[-1][1])
    note = DUSK_NOTE if _reaches_the_dusk(last, loc["lat"], got[-1][0]) else ""
    span = days_shown(film["times"])
    days = f"{span} days" if span == len(got) else f"{len(got)} of {span} days"
    return film, f"{SATELLITE_LABEL}, one picture a day, {days}{note}", last


def days_shown(times: list) -> int:
    """From the first to the last picture of a film with one a day; a cloudy pass may be missing."""
    return round((times[-1] - times[0]) / 86400) + 1


def _reaches_the_dusk(img, lat: float, when: float) -> bool:
    """True when the side towards the pole is black because the winter sun stays too low there for
    NASA's daily pictures."""
    import numpy as np

    from .sun import subsolar_point

    away = 1 if lat >= 0 else -1
    noon = 90 - abs(lat + away * DAILY_HALF_KM * ASK[1] / ASK[0] / 111 - subsolar_point(when)[0])
    rows = np.asarray(img.convert("L").resize((64, 64))).max(axis=1) < 10
    return noon < 12 and bool((rows[:4] if away > 0 else rows[-4:]).all())


# ---------------- cameras ----------------
def _fitted(rows: list, size: tuple[int, int]) -> list:
    """The pictures of a film as it shows them, at a quarter of its size."""
    from .scene import _fit

    return [_fit(_picture(body), size[0] // 4, size[1] // 4) for _t, body in rows]


def camera_film(camera: dict, now: float, zone, size: tuple[int, int], out: Path, visitor=None) -> tuple[dict, str]:
    """The camera's own older pictures as a film: (film, label). Raises NoFilm.
    ``visitor`` may send Santa mode's traveller through the sky (see dmm.visitor)."""
    from datetime import datetime
    from email.utils import parsedate_to_datetime

    prov = CAMERA_PROVIDERS[camera["provider"]]
    older = prov.history(camera["id"], now)
    if not older:
        raise NoFilm(f"{prov.name} keeps no older pictures")
    for _t, url in older:
        prov.check_image_url(url)
    rows: dict[float, bytes] = {}
    for (t, _url), resp in zip(older, _fetch([u for _, u in older], prov.hosts, dict(prov.headers), workers=6)):
        if resp is None:
            continue
        if t is None:
            try:
                t = parsedate_to_datetime(resp.headers.get("Last-Modified") or "").timestamp()
            except (TypeError, ValueError):
                continue
        if now - 25 * 3600 <= t <= now + 600 and resp.body not in rows.values() and _picture(resp.body):
            rows[t] = resp.body
    if len(rows) < FEWEST_CAMERA:
        raise NoFilm("only %d different pictures from %s" % (len(rows), prov.name))
    got = sorted(rows.items())
    over = visitor([t for t, _body in got], _fitted(got, size), show_for(len(got))) if visitor else None
    film = write_film(got, size, out, over=over)
    first, last = (datetime.fromtimestamp(t, zone).strftime("%H:%M") for t in (got[0][0], got[-1][0]))
    span = "24 hours" if got[-1][0] - got[0][0] > 20 * 3600 else f"{first} to {last}"
    return film, f"{CAMERA_FILM_SANTA_LABEL if over else CAMERA_FILM_LABEL} {camera['name']}, {prov.name}, {span}"
