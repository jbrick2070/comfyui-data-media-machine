"""Santa mode in the other pictures of a report: the traveller small over the drawn town,
a gold trail on the satellite film, and a pass through the sky of a real camera film.

Real pictures are only touched where the figure is, never on a guess: a camera whose sky
cannot be found for certain is left as it is. Every picture that is touched says so.
"""
from __future__ import annotations

import math

from .flight import Figure, _soften, add_light
from .sleigh import DAYLIGHT, LAMPLIGHT, MOONLIGHT
from .sun import sun_position

NIGHT, DUSK = -6.0, -2.0        # how high the sun stands, in degrees
PASS_S, SHORTEST_PASS_S = 4.6, 2.0
GOLD = (255, 214, 120)
#: Sizes the sky of a camera is looked for at, and the pictures by day this needs.
SMALL, BY_DAY = (208, 120), 5


def longest_run(wanted: list) -> tuple[int, int]:
    """(first, end) of the longest stretch of true values; (0, 0) when there is none."""
    best, start = (0, 0), None
    for i, on in enumerate([*wanted, False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def _dark(times: list, lat: float, lon: float, below: float = NIGHT) -> list[bool]:
    return [sun_position(lat, lon, t)[0] < below for t in times]
#: Where the caption of a finished report begins, as a share of the height.
CAPTION = 0.885


class FlatLens:
    """A camera that looks straight ahead over a flat picture."""

    def __init__(self, W: int, H: int):
        import numpy as np

        self.eye, self.basis = np.zeros(3), np.array([[1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
        self.f, self.cx, self.cy = W * 0.82, W / 2, H / 2

    def spot(self, x: float, y: float, z: float, near: float = 1.0):
        if y < near:
            return None
        return self.cx + self.f * x / y, self.cy - self.f * z / y, float(y)


class Crossing:
    """The team on its way across a picture. ``path(u)`` is the height of its middle in
    pixels at ``u``, the share of the way; ``tall`` is its height in pixels."""

    def __init__(self, santa: dict, size: tuple, seconds: float, tall: float, path, start: float = -0.12, end: float = 1.12):
        import numpy as np

        from . import sleigh

        self.team, self.look, self.way, self.seconds = santa["team"], santa["look"], santa["way"], seconds
        points = sleigh.build(self.team, self.look, None).points
        self.long, self.tall = float(np.ptp(points[:, 0])), float(points[:, 2].max())
        self.lens, self.size, self.path = FlatLens(*size), size, path
        tall = min(tall, 0.24 * size[0] * self.tall / self.long)
        self.away = self.lens.f * self.tall / tall
        self.start, self.end, self.unpacked = start * size[0], end * size[0], False

    def scene(self, _t: float) -> tuple:
        return "crossing", 0.0, self.seconds

    def opened(self, _t: float) -> bool:
        return self.unpacked

    def _at(self, u: float) -> tuple[float, float]:
        d = self.away / self.lens.f
        return (self.start + (self.end - self.start) * u - self.lens.cx) * d, (self.lens.cy - self.path(u)) * d - self.tall / 2

    def pose(self, t: float, _scene: str) -> tuple:
        u = t / self.seconds
        (x, z), (x2, z2) = self._at(u), self._at(u + 0.02)
        turn = 0.22 if x2 > x else math.pi - 0.22           # a little towards us, so the faces show
        return x, self.away, z, turn, math.atan2(z2 - z, abs(x2 - x)), 0.0

    def paint(self, img, t: float, wind: tuple, light, ink: float = 0.6) -> None:
        if -0.6 <= t <= self.seconds + 0.6:
            Figure(self, t, wind, light, ink=ink).paint(img, self.lens)

    def box(self, t: float) -> tuple:
        """The part of the picture the traveller and the star dust can be in, inside its edges."""
        u, (W, H) = t / self.seconds, self.size
        x, y = self.start + (self.end - self.start) * u, self.path(u)
        half = self.long * self.lens.f / self.away * 0.6 + 30
        trail = (self.end - self.start) / self.seconds * 2.6
        high = self.tall * self.lens.f / self.away * 1.6 + 30
        return (max(0, int(min(x - half, x - half - trail))), max(0, int(y - high)), min(W, int(max(x + half, x + half - trail))), min(H, int(y + high)))


# ---------------- the drawn town ----------------
def over_town(job: dict, times: list, fps: float):
    """``add(img, i, view)`` for a drawn day (see dmm.day), or None when no night is long enough
    in this part of it. ``fps`` counts drawings, not video frames."""
    santa, size = job["santa"], tuple(job["size"])
    first, end = longest_run(_dark(times, job["lat"], job["lon"]))
    seconds = min(PASS_S, (end - first) / fps)
    if seconds < SHORTEST_PASS_S:
        return None
    begin = (first + end) / 2 - seconds * fps / 2
    wind = (0.0, 0.0)
    if santa["way"] == "street":
        return _lamp_in_the_street(job, first, end)
    H = size[1]
    pass_by = Crossing(santa, size, seconds, 0.085 * H, lambda u: H * (0.225 - 0.045 * math.sin(math.pi * max(0.0, min(1.0, u)))))
    return lambda img, i, _view: pass_by.paint(img, (i - begin) / fps, wind, MOONLIGHT)


def _lamp_in_the_street(job: dict, first: int, end: int):
    """Who comes by land is only a lantern from up here."""
    from . import day, flight, place_scene

    place = day.town(job["lat"], job["lon"]) if job["kind"] == "town_day" else None
    if place is None:
        return None
    way = flight.find_route(place).points

    def add(img, i: int, view) -> None:
        if not first <= i < end:
            return
        lens, u, s = place_scene._Lens(view, *img.size), (i - first) / max(1, end - 1 - first), img.height / 960
        for back in range(7, -1, -1):
            k = int(u * (len(way) - 1)) - back * 9
            seen = lens.spot(float(way[k][0]), float(way[k][1]), 3.0) if k >= 0 else None
            if seen and 0 <= seen[0] < img.width and 0 <= seen[1] < img.height:
                add_light(img, seen[0], seen[1], (30 if back == 0 else 9) * s, GOLD, 0.95 if back == 0 else 0.6 - 0.07 * back)

    return add


# ---------------- the satellite film ----------------
def trail(loc: dict, comes_from: float):
    """For ``films.satellite_day``: a gold line that reaches the place during the dark hours.
    Takes the picture times, returns ``add(img, n)`` for the n-th picture, or None."""
    def start(times: list):
        import numpy as np

        first, end = longest_run(_dark(times, loc["lat"], loc["lon"]))
        if end - first < 12:
            return None
        a = math.radians(comes_from)
        ahead, side = np.array((math.sin(a), -math.cos(a))), np.array((math.cos(a), math.sin(a)))

        def add(img, n: float) -> None:
            if not first <= n < end + 8:
                return
            W, H = img.size
            reach = min(W / 2 / max(abs(ahead[0]), 1e-6), H / 2 / max(abs(ahead[1]), 1e-6)) * 1.03
            u = min(1.0, (n - first) / max(1, 0.86 * (end - first)))
            fade = min(1.0, max(0.0, (end + 8 - n) / 8))
            for k in range(46):
                v = u - 0.012 * k
                if v < 0:
                    break
                p = np.array((W / 2, H / 2)) + ahead * reach * (1 - v) + side * H * 0.09 * math.sin(math.pi * v * 1.5) * (1 - v)
                glint = 0.75 + 0.25 * math.sin(k * 2.1 + n)
                add_light(img, p[0], p[1], H * (0.026 if k == 0 else 0.010 * (1 - k / 60)), GOLD, fade * (1.0 if k == 0 else (1 - k / 46) * glint))

        return add

    return start


# ---------------- a real camera ----------------
def skyline(pictures: list) -> tuple | None:
    """Where the sky of a fixed camera ends, from its pictures by day: (top row, rows of sky
    in every column, both as shares of the height). None when it is not certain: too little
    sky, or a camera that turns."""
    import numpy as np

    if len(pictures) < BY_DAY:
        return None
    W, H = SMALL
    top = round(H * 0.11)                   # many cameras write their name and the time above this
    found = []
    for img in pictures:
        rgb = np.asarray(img.resize(SMALL).convert("RGB"), np.float32)
        grey = rgb.mean(axis=2)
        step = np.abs(np.diff(grey, axis=0))
        start = np.median(grey[top:top + 4], axis=0)
        ends = (step > 13) | (np.abs(grey[1:] - start) > 46) | (rgb[1:, :, 2] < rgb[1:, :, 1] - 9) | (grey[1:] < 84)
        ends[:top] = False
        ends[-1] = True
        found.append(ends.argmax(axis=0))
    found = np.sort(np.array(found), axis=0)
    n = len(found)
    line, spread = found[int(0.3 * n)], found[min(n - 1, int(0.75 * n))] - found[int(0.25 * n)]
    middle = slice(round(W * 0.08), round(W * 0.92))
    if np.median(spread[middle]) > 0.07 * H or np.median(line[middle]) - top < 0.15 * H or (line[middle] - top > 0.08 * H).mean() < 0.7:
        return None
    return top / H, line / H


def through_the_sky(santa: dict, lat: float, lon: float, size: tuple, fps: float, wind: tuple = (0.0, 0.0)):
    """For ``films.write_film`` on a camera's pictures: ``start(times, pictures, show)`` returns
    ``add(img, n)`` for video frame ``n``, or None when it is too short. Who flies crosses the sky
    where there surely is one. Everyone else passes close in front, where nothing can hide
    them: flying at half height, or walking along the edge of the caption."""
    import numpy as np
    from PIL import Image, ImageFilter

    W, H = size

    def start(times: list, pictures: list, show: int):
        heights = [sun_position(lat, lon, t)[0] for t in times]
        line = skyline([p for p, h in zip(pictures, heights) if h > 5][:40]) if santa["way"] != "street" else None
        rate = fps / show
        dark, light = longest_run([h < DUSK for h in heights]), longest_run([h > 2 for h in heights])
        by_night = (dark[1] - dark[0]) / rate >= SHORTEST_PASS_S
        first, end = dark if by_night else light
        if (end - first) / rate < SHORTEST_PASS_S:
            return None
        seconds = min(PASS_S, (end - first) / rate)
        begin = ((first + end) / 2 - seconds * rate / 2) * show
        if line is None:
            tall, back = 0.24 * H, santa.get("turn", 0) % 2 == 1            # every other film the other way

            def low(u: float) -> float:
                if santa["way"] == "street":
                    return CAPTION * H - tall / 2
                return H * (0.60 - 0.10 * u - 0.03 * math.sin(2 * math.pi * u))

            pass_by = Crossing(santa, size, seconds, tall, low, *((1.2, -0.2) if back else (-0.2, 1.2)))
            return _overlay(pass_by, begin, fps, wind, LAMPLIGHT if by_night else DAYLIGHT, None)
        top, ends = line
        across = np.linspace(0, 1, len(ends))
        band = float(np.median(ends)) - top
        lowest = _soften(ends, 9.0)
        tall = min(0.10, 0.62 * band) * H

        def path(u: float) -> float:
            if santa["way"] == "roofs":
                return float(np.interp(-0.12 + 1.24 * u, across, lowest)) * H - 0.52 * tall
            return (top + 0.52 * band) * H - 0.02 * H * math.sin(math.pi * u)

        pass_by = Crossing(santa, size, seconds, tall, path)
        rows = (np.arange(H)[:, None] + 0.5) / H
        sky = (rows < np.interp((np.arange(W) + 0.5) / W, across, ends)[None]) & (rows > top * 0.4)
        sky = Image.fromarray((sky * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))

        return _overlay(pass_by, begin, fps, wind, LAMPLIGHT if by_night else DAYLIGHT, sky)

    return start


def _overlay(pass_by: Crossing, begin: float, fps: float, wind: tuple, light, sky):
    """``add(img, n)`` for a crossing that starts at video frame ``begin``. With ``sky``, a mask,
    it stays inside that and behind whatever sticks up into it."""
    import numpy as np
    from PIL import Image, ImageChops, ImageFilter

    from . import globe

    held, kept = globe._held(fps), [-1]

    def add(img, n: int):
        """Drawn anew every ``held`` frames, like all the drawings; in between only the picture changes."""
        if n // held != kept[0]:
            kept[:] = [n // held, *(drawn_into(img, (n // held * held - begin) / fps) or ())]
        if len(kept) < 2:
            return img
        _n, corner, change, where = kept
        before = img.crop((*corner, corner[0] + where.width, corner[1] + where.height))
        after = Image.fromarray(np.clip(np.asarray(before, np.int16) + change, 0, 255).astype(np.uint8))
        out = img.copy()
        out.paste(after, corner, where)
        return out

    def drawn_into(img, t: float):
        """(corner, change of the colours, where it may show) at second ``t``, or None."""
        if not -0.5 <= t <= pass_by.seconds + 0.5:
            return None
        drawn = img.copy()
        pass_by.paint(drawn, t, wind, light, ink=0.35 if sky else 0.6)
        box = pass_by.box(t)
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            return None
        before, after = img.crop(box), drawn.crop(box)
        changed = ImageChops.difference(after, before).convert("L").point(lambda v: 255 if v else 0)
        where, soft = changed.filter(ImageFilter.MaxFilter(3)), 0.9
        if sky is None:
            soft = 0.6
        else:
            grey = np.asarray(before.convert("L").filter(ImageFilter.GaussianBlur(1.5)), np.float32)
            busy = np.hypot(*np.gradient(grey)) > 15          # something else is in front of the sky here
            free = Image.fromarray((~busy * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))
            where = ImageChops.multiply(ImageChops.multiply(where, sky.crop(box)), free)
        return box[:2], np.asarray(after.filter(ImageFilter.GaussianBlur(soft)), np.int16) - np.asarray(before, np.int16), where

    return add
