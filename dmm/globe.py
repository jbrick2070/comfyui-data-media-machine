"""The opener every report shares, and the closing flyover.

Opener: the same globe, from the same starting view, turns to face the place
and zooms through region and city down to a pinpoint. Coast, borders and lakes
are Natural Earth outlines shipped with the pack; the day and night sides are
where the sun really puts them; the last part of the zoom uses OpenStreetMap
tiles. Offline, the zoom stops at the region and still ends on the pin.

Flyover: a slow turn around the real buildings, long enough to cover narration
that outlasts the shots, so the report never sits on a frozen frame.

All CPU drawing: no video model, no VRAM.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from . import maptiles, paths
from .contracts import MAP_LABEL, MAP_SANTA_LABEL, SRC_MAP, Clip
from .geo import FEET, IN_FEET, MILE_KM
from .maptiles import MapUnavailable

log = logging.getLogger("data_media_machine.globe")

#: Where the height of the place is read, the second only when the first has none. Coarser
#: levels hold rooftops: New Orleans is at 0 m in level 12 and at 20 m in level 10.
HEIGHT_LEVELS = (12, 9)
#: North of this latitude only the coarse level counts from the sea. The finer ones come from
#: ArcticDEM, which counts from the ellipsoid: Reykjavik would stand at 105 m instead of 22 m.
FINE_HEIGHTS_UP_TO = 60.0

EARTH_M = 6371008.8
START_LAT, START_LON = 12.0, -30.0     # every report opens on this view
GLOBE_VIEW_M = 2.75 * 2 * EARTH_M      # width of the picture on the first frame
REGION_VIEW_M = 420_000.0              # where the zoom stops with no map tiles
PIN_VIEW_M = 1700.0
LEVELS = (5, 8, 11, 14)
OPENER_S, TURN_S, HOLD_S = 7.0, 1.7, 1.4
SPACE, SEA, LAND = (7, 10, 22), (18, 44, 76), (52, 84, 88)
COAST, BORDER, STATE, GRID = (126, 214, 220), (150, 160, 168), (84, 112, 118), (34, 66, 100)
PIN = (255, 112, 84)
TILE_LAYERS = ("water", "transportation", "boundary", "building", "landcover", "park")
MAX_FLYOVER_S = 45.0
TRAIL_S = 3.6                          # Santa mode: the gold trail is at the place when the pin drops
TRAIL_LEAST_KM = 300.0


# ---------------- outlines ----------------
class _Rings:
    """Many outlines as unit vectors, each with a bounding cap for culling."""

    def __init__(self, parts: list):
        import numpy as np

        self.lonlat = parts
        self.vec = [_unit(p[:, 1], p[:, 0]) for p in parts]
        mid = np.array([v.mean(axis=0) for v in self.vec])
        self.mid = mid / np.maximum(np.linalg.norm(mid, axis=1), 1e-9)[:, None]
        self.cap = np.array([math.acos(max(-1.0, min(1.0, float((v @ m).min()))))
                             for v, m in zip(self.vec, self.mid)])

    def near(self, centre, angle: float):
        """Indices of outlines that reach within ``angle`` radians of centre."""
        import numpy as np

        gap = np.arccos(np.clip(self.mid @ centre, -1, 1))
        return np.nonzero(gap - self.cap < angle)[0]


def _unit(lat, lon):
    import numpy as np

    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def _world() -> dict:
    import numpy as np

    out = {}
    with np.load(Path(__file__).resolve().parent / "data" / "globe.npz", allow_pickle=False) as doc:
        for key in ("land110", "land50", "lakes", "borders", "states"):
            pts = doc[key].astype(np.float64) / 32767 * [180.0, 90.0]
            out[key] = _Rings(np.split(pts, np.cumsum(doc[key + "_n"])[:-1]))
    return out


def _inside(lon: float, lat: float, ring) -> bool:
    import numpy as np

    x, y = ring[:, 0], ring[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = (y > lat) != (y1 > lat)
    if not cross.any():
        return False
    at = x[cross] + (lat - y[cross]) / (y1[cross] - y[cross]) * (x1[cross] - x[cross])
    return bool((at > lon).sum() % 2)


def _round_the_edge(x, y, far):
    """Outline points on the unit circle, joined along it. A coast close to the
    middle of the far side jumps from one edge of the globe to the other; a
    straight line there filled open ocean with land."""
    import numpy as np

    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    turn = np.arctan2(x * y1 - y * x1, x * x1 + y * y1)
    at, xs, ys = [], [], []
    for i in np.nonzero(far & np.roll(far, -1) & (np.abs(turn) > 0.05))[0]:
        steps = math.atan2(y[i], x[i]) + np.linspace(0, turn[i], 2 + int(abs(turn[i]) / 0.05))[1:-1]
        at += [i + 1] * len(steps)
        xs.append(np.cos(steps))
        ys.append(np.sin(steps))
    if not at:
        return x, y
    return np.insert(x, at, np.concatenate(xs)), np.insert(y, at, np.concatenate(ys))


# ---------------- camera path ----------------
def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (6 * t - 15) + 10)


def camera_at(second: float, lat: float, lon: float, end_view_m: float) -> tuple[float, float, float]:
    """(centre lat, centre lon, picture width in metres) at a time. The globe turns on its axis:
    along the shortest line, the way to Sydney led over the South Pole."""
    turn = _ease(second / (TURN_S + 0.9))
    east = (lon - START_LON + 180) % 360 - 180
    zoom = _ease((second - TURN_S) / (OPENER_S - TURN_S - HOLD_S))
    width = math.exp(math.log(GLOBE_VIEW_M) + (math.log(end_view_m) - math.log(GLOBE_VIEW_M)) * zoom)
    return START_LAT + (lat - START_LAT) * turn, (START_LON + east * turn + 180) % 360 - 180, width


# ---------------- drawing the globe ----------------
class Opener:
    """``home`` (lat, lon) adds a gold trail from there to the place (Santa mode)."""

    def __init__(self, loc: dict, now: float, size: tuple[int, int], online: bool = True, home: tuple | None = None):
        self.loc, self.now, self.size = loc, now, size
        self.lat, self.lon = float(loc["lat"]), float(loc["lon"])
        self.home = home
        self.world = _world()
        self.levels: list[tuple[int, float, dict]] = []
        self.elevation: float | None = None
        self.credits = ["Globe: Natural Earth"]
        self.notes: list[str] = []
        self._last: tuple | None = None
        if online:
            self._load_tiles()
        self.end_view = min(PIN_VIEW_M, self.levels[-1][1]) if self.levels else REGION_VIEW_M

    def _load_tiles(self) -> None:
        from .geo import WATER, setting_of

        got = []
        for z in LEVELS:
            try:
                # tiles cover less ground far from the equator: take more there
                tile_w = maptiles.tile_width_m(self.lat, z)
                span = 3 if z == LEVELS[-1] and tile_w < PIN_VIEW_M else 2
                feats = maptiles.features_near(self.lat, self.lon, z, TILE_LAYERS, span=span)
            except MapUnavailable as exc:
                self.notes.append("map level %d: %s" % (z, paths.redact(str(exc))))
                break
            if not any(feats.values()):
                break                         # nothing mapped here (open sea)
            got.append((z, tile_w * (span - 1), feats))
        self.levels = got
        if got:
            self.credits.append(maptiles.MAP_CREDIT)
        levels = HEIGHT_LEVELS if self.lat < FINE_HEIGHTS_UP_TO else HEIGHT_LEVELS[-1:]
        for z in levels if setting_of(self.loc) != WATER else ():
            try:
                height = float(maptiles.Elevation(self.lat, self.lon, z=z, reach=0.01).at(self.lat, self.lon))
            except MapUnavailable as exc:
                self.notes.append("elevation: %s" % paths.redact(str(exc)))
                continue
            if math.isfinite(height):                    # the tiles end at 85 degrees
                self.elevation = height
                self.credits.append(maptiles.DEM_CREDIT)
                break

    def frame(self, second: float, supersample: float = 1.5):
        """The picture at a time: the map, then the pin and title over it. The
        map is reused while the camera holds still."""
        view = camera_at(second, self.lat, self.lon, self.end_view)
        if self._last is None or self._last[0] != (view, supersample):
            self._last = ((view, supersample), *self._map(view, supersample))
        img = self._last[1].copy()
        if self.home:
            self._trail(img, second, view)
        self._pin(img, second, self._last[2], view[2])
        return img

    def _trail(self, img, second: float, view: tuple[float, float, float]) -> None:
        """The way from home to the place, over the curve of the Earth. It fades as the streets come."""
        import numpy as np

        from .visitor import GOLD, add_light

        lat, lon, width_m = view
        fade = max(0.0, min(1.0, math.log(width_m / 2e5) / math.log(10)))
        head = _ease(second / TRAIL_S)
        a, b = _unit(*self.home), _unit(self.lat, self.lon)
        angle = math.acos(max(-1.0, min(1.0, float(a @ b))))
        if fade <= 0 or head <= 0 or angle > math.pi - 1e-3:
            return
        W, H = self.size
        t = head * (1 - np.geomspace(1e-5, 1, 600))          # close together near the head, where the camera goes
        t[-1] = 0.0
        way = (np.sin((1 - t) * angle)[:, None] * a + np.sin(t * angle)[:, None] * b) / math.sin(angle)
        way *= 1 + 0.10 * min(1.0, angle) * np.sin(math.pi * t)[:, None]
        la, lo = math.radians(lat), math.radians(lon)
        x = way @ np.array([-math.sin(lo), math.cos(lo), 0.0])
        y = way @ np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
        front = (way @ _unit(lat, lon) > 0) | (np.hypot(x, y) > 1)
        px = np.column_stack([W / 2 + W / width_m * EARTH_M * x, H / 2 - W / width_m * EARTH_M * y])
        run = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(px, axis=0).T))])
        inside = front & (np.abs(px - (W / 2, H / 2)) < (0.55 * W, 0.6 * H)).all(axis=1)
        if not inside.any():
            return
        last = run[inside].max()
        for k, s in enumerate(np.arange(run[inside].min(), last, H * 0.017)[:180]):
            i = int(np.searchsorted(run, s))
            if inside[i]:
                p = [float(np.interp(s, run, px[:, j])) for j in (0, 1)]
                add_light(img, *p, H * 0.013, GOLD, fade * (0.8 + 0.2 * math.sin(k * 2.1 - second * 9)))
        if head < 1 and front[0]:
            add_light(img, float(px[0, 0]), float(px[0, 1]), H * 0.030, GOLD, fade)

    def _map(self, view: tuple[float, float, float], supersample: float):
        import numpy as np
        from PIL import Image, ImageDraw

        lat, lon, width_m = view
        W, H = int(self.size[0] * supersample), int(self.size[1] * supersample)
        line = max(1, round(W / 1400))
        r = W / width_m * EARTH_M
        centre = _unit(lat, lon)
        la, lo = math.radians(lat), math.radians(lon)
        east = np.array([-math.sin(lo), math.cos(lo), 0.0])
        north = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
        reach = math.asin(min(1.0, math.hypot(W, H) / 2 / r)) * 1.05 if r > math.hypot(W, H) / 2 else math.pi / 2

        img = Image.new("RGB", (W, H), SPACE)
        d = ImageDraw.Draw(img)
        disc = [W / 2 - r, H / 2 - r, W / 2 + r, H / 2 + r]
        whole = r < W * 2
        if whole:
            rng = np.random.default_rng(7)
            for x, y, b in zip(rng.integers(0, W, 260), rng.integers(0, H, 260), rng.integers(60, 190, 260)):
                d.ellipse([int(x), int(y), int(x) + line, int(y) + line], fill=(int(b),) * 3)
            for k in range(8, 0, -1):         # a thin glow of air around the globe
                g = r + k * 2.2 * line
                d.ellipse([W / 2 - g, H / 2 - g, W / 2 + g, H / 2 + g],
                          fill=tuple(int(s + (c - s) * (9 - k) / 14) for s, c in zip(SPACE, (90, 170, 220))))
            d.ellipse(disc, fill=SEA)
        else:
            d.rectangle([0, 0, W, H], fill=SEA)

        def flat(vec):
            return vec @ east, vec @ north, vec @ centre

        def to_px(x, y):
            return np.column_stack([W / 2 + r * x, H / 2 - r * y])

        def fill_rings(rings, colour):
            """Fill outlines. Points past the edge slide onto it; when the far
            side's middle lies inside an outline, that flips in and out."""
            anti_lat, anti_lon = -lat, (lon + 360) % 360 - 180
            for i in rings.near(centre, reach):
                x, y, z = flat(rings.vec[i])
                far = z < 0
                if far.any():
                    n = np.maximum(np.hypot(x, y), 1e-9)
                    x, y = _round_the_edge(np.where(far, x / n, x), np.where(far, y / n, y), far)
                pts = np.clip(to_px(x, y), -40 * W, 40 * W)
                if len(pts) < 3 or np.ptp(pts[:, 0]) < 1 and np.ptp(pts[:, 1]) < 1:
                    continue
                poly = [tuple(p) for p in pts.tolist()]
                if far.any() and _inside(anti_lon, anti_lat, rings.lonlat[i]):
                    mask, hole = Image.new("1", (W, H), 0), Image.new("1", (W, H), 0)
                    ImageDraw.Draw(mask).ellipse(disc, fill=1)
                    ImageDraw.Draw(hole).polygon(poly, fill=1)
                    img.paste(colour, (0, 0), ImageChops.logical_xor(mask, hole))
                else:
                    d.polygon(poly, fill=colour)

        def stroke(rings, colour, wide):
            for i in rings.near(centre, reach):
                x, y, z = flat(rings.vec[i])
                ll = rings.lonlat[i]
                bad = (z <= 0) | (np.abs(ll[:, 0]) > 179.9) | (ll[:, 1] < -89.5)
                pts = to_px(x, y)
                for run in np.split(np.arange(len(pts)), np.nonzero(bad)[0]):
                    run = run[~bad[run]]
                    if len(run) > 1:
                        d.line([tuple(p) for p in np.clip(pts[run], -40 * W, 40 * W).tolist()], fill=colour, width=wide)

        from PIL import ImageChops

        detail = "land110" if width_m > 9e6 else "land50"
        fill_rings(self.world[detail], LAND)
        fill_rings(self.world["lakes"], SEA)
        if width_m > 60_000:
            stroke(_graticule(), GRID, line)
            if width_m < 6e6:
                stroke(self.world["states"], STATE, line)
            stroke(self.world["borders"], BORDER, line)
            stroke(self.world[detail], COAST, line)

        # the closest map level that covers the whole picture
        usable = [lv for lv in self.levels if width_m <= lv[1] * 1.001]     # the zoom ends on a rounded value
        if usable:
            self._draw_tiles(d, usable[-1], width_m, W, H, line, lat, lon)

        # day and night, from where the sun is now
        from .sun import subsolar_point

        sun = _unit(*subsolar_point(self.now))
        gw, gh = 208, max(2, round(208 * H / W))
        xs = (np.arange(gw) + 0.5) / gw * W - W / 2
        ys = H / 2 - (np.arange(gh) + 0.5) / gh * H
        gx, gy = np.meshgrid(xs / r, ys / r)
        rho2 = gx ** 2 + gy ** 2
        gz = np.sqrt(np.clip(1 - rho2, 0, 1))
        up = (gx[..., None] * east + gy[..., None] * north + gz[..., None] * centre) @ sun
        # full night on the globe, a lighter tint over streets so they stay readable
        close = max(0.0, min(1.0, math.log(2e6 / width_m) / math.log(2e6 / 2e5)))
        dark = np.clip((0.06 - up) / 0.24, 0, 1) * (150 - 85 * close)
        shade = Image.fromarray(dark.astype(np.uint8), "L").resize((W, H), Image.BILINEAR)
        if whole:
            edge = Image.new("L", (W, H), 0)
            ImageDraw.Draw(edge).ellipse(disc, fill=255)
            shade = ImageChops.multiply(shade, edge)
        img.paste((4, 6, 20), (0, 0), shade)

        img = img.resize(self.size, Image.LANCZOS)
        here = _unit(self.lat, self.lon)
        return img, to_px(*flat(here)[:2]) / supersample if float(here @ centre) > 0 else None

    def _draw_tiles(self, d, level, width_m, W, H, line, lat, lon) -> None:
        import numpy as np

        z, _tile_w, feats = level
        k = W / width_m
        kx, ky = 111320.0 * math.cos(math.radians(lat)) * k, 111195.0 * k

        def shapes(name, want, keep=None):
            """(properties, pixels) of the parts of a layer that are in the picture."""
            rows = [(props, p) for kind, props, parts in feats[name] if kind == want and (not keep or keep(props))
                    for p in parts if len(p) > 1]
            if not rows:
                return
            sizes = np.array([len(p) for _, p in rows])
            every = np.concatenate([p for _, p in rows])
            q = np.column_stack([W / 2 + ((every[:, 0] - lon + 540) % 360 - 180) * kx,
                                 H / 2 - (every[:, 1] - lat) * ky])
            starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            lo, hi = np.minimum.reduceat(q, starts), np.maximum.reduceat(q, starts)
            on = (hi[:, 0] > 0) & (lo[:, 0] < W) & (hi[:, 1] > 0) & (lo[:, 1] < H)
            for i in np.nonzero(on)[0]:
                yield rows[i][0], q[starts[i]:starts[i] + sizes[i]]

        d.rectangle([0, 0, W, H], fill=LAND)
        for name, colour in (("landcover", (58, 98, 86)), ("park", (58, 104, 82)), ("water", SEA)):
            for _props, q in shapes(name, 3):
                # tile outlines wind one way, holes the other
                hole = float((q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]).sum()) < 0
                d.polygon(q.ravel().tolist(), fill=LAND if hole else colour)
        if width_m < 6000:
            for _props, q in shapes("building", 3):
                d.polygon(q.ravel().tolist(), fill=(96, 132, 136), outline=COAST)
        big = {"motorway": 3, "trunk": 3, "primary": 2, "secondary": 2, "tertiary": 1, "minor": 1}
        least = 3 if width_m > 90_000 else 2 if width_m > 9000 else 1
        for props, q in shapes("transportation", 2, lambda pr: big.get(str(pr.get("class")), 0) >= least):
            w = big[str(props["class"])]
            d.line(q.ravel().tolist(), fill=(214, 186, 128) if w == 3 else (150, 168, 166), width=w * line)
        if width_m > 20_000:
            for _props, q in shapes("boundary", 2, lambda pr: (pr.get("admin_level") or 9) <= 4):
                d.line(q.ravel().tolist(), fill=BORDER, width=line)

    def _pin(self, img, second: float, at, width_m: float) -> None:
        from PIL import ImageDraw

        from .geo import country_name
        from .hud import _font
        from .sun import _zone

        w, h = self.size
        d = ImageDraw.Draw(img, "RGBA")
        s = h / 960
        if at is not None:
            x, y = float(at[0][0]), float(at[0][1])
            pulse = (second * 0.9) % 1.0
            ring = (14 + 46 * pulse) * s
            d.ellipse([x - ring, y - ring, x + ring, y + ring], outline=(*PIN, int(230 * (1 - pulse))),
                      width=max(1, int(3 * s)))
            drop = 1 - _ease((second - TURN_S - 1.6) / 1.2)
            if drop < 1:
                ty = y - 46 * s - drop * 260 * s
                a = int(255 * (1 - drop))
                d.polygon([(x, ty + 46 * s), (x - 15 * s, ty + 12 * s), (x + 15 * s, ty + 12 * s)], fill=(*PIN, a))
                d.ellipse([x - 19 * s, ty - 19 * s, x + 19 * s, ty + 19 * s], fill=(*PIN, a))
                d.ellipse([x - 7 * s, ty - 7 * s, x + 7 * s, ty + 7 * s], fill=(255, 255, 255, a))
            else:
                d.ellipse([x - 5 * s, y - 5 * s, x + 5 * s, y + 5 * s], fill=(*PIN, 255))
        # title, fading in as the zoom starts
        a = int(255 * _ease((second - 0.9) / 1.0))
        if a <= 0:
            return
        name = str(self.loc["name"])
        where = ", ".join(v for v in (self.loc.get("admin1"), country_name(self.loc.get("country", ""))) if v and v != name)
        local = datetime.fromtimestamp(self.now, timezone.utc).astimezone(_zone(self.loc.get("timezone", "UTC")))
        facts = "%.2f°%s  %.2f°%s   %s" % (abs(self.lat), "N" if self.lat >= 0 else "S", abs(self.lon),
                                          "E" if self.lon >= 0 else "W", local.strftime("%a %d %b %H:%M"))
        in_feet = self.loc.get("country") in IN_FEET
        if self.elevation is not None:
            below = self.elevation <= -2                 # nearer to the sea the heights are not that exact
            height = round(abs(self.elevation if below else max(0, self.elevation)) * (FEET if in_feet else 1))
            facts += f"   {height:,} {'FT' if in_feet else 'M'} {'BELOW' if below else 'ABOVE'} SEA LEVEL"
        size = max(16, int(64 * s))
        while size > 16 and d.textlength(name, font=_font(size)) > w * 0.8:
            size -= 2
        x0, y0 = int(44 * s), int(40 * s)
        box = max(d.textlength(name, font=_font(size)), d.textlength(where, font=_font(max(11, int(30 * s)))),
                  d.textlength(facts, font=_font(max(10, int(24 * s)))))
        d.rectangle([x0 - 16 * s, y0 - 12 * s, x0 + box + 20 * s, y0 + size + 92 * s], fill=(6, 10, 22, int(a * 0.6)))
        d.text((x0, y0), name, font=_font(size), fill=(255, 255, 255, a))
        d.text((x0, y0 + size + 10 * s), where, font=_font(max(11, int(30 * s))), fill=(*COAST, a))
        d.text((x0, y0 + size + 50 * s), facts, font=_font(max(10, int(24 * s))), fill=(210, 220, 228, a))
        # scale bar, so the zoom has a size
        goal = width_m * 0.16
        metres, sign = (1000 * MILE_KM, "mi") if in_feet and goal >= 1000 * MILE_KM else (1 / FEET, "ft") if in_feet else (1000, "km") if goal >= 1000 else (1, "m")
        unit = 10 ** math.floor(math.log10(goal / metres))
        bar = max(m * unit for m in (1, 2, 5) if m * unit <= goal / metres)
        px_len = bar * metres / width_m * w
        bx, by = w - 50 * s - px_len, h - 110 * s
        text = "%d %s" % (bar, sign)
        d.line([(bx, by), (bx + px_len, by)], fill=(230, 236, 240, a), width=max(1, int(4 * s)))
        d.text((bx, by - 34 * s), text, font=_font(max(10, int(24 * s))), fill=(230, 236, 240, a))


_GRATICULE = None


def _graticule() -> _Rings:
    global _GRATICULE
    if _GRATICULE is None:
        import numpy as np

        lats, lons = np.linspace(-88, 88, 89), np.linspace(-179.5, 179.5, 181)
        lines = [np.column_stack([np.full(len(lats), float(x)), lats]) for x in range(-165, 180, 15)]
        lines += [np.column_stack([lons, np.full(len(lons), float(y))]) for y in range(-75, 90, 15)]
        _GRATICULE = _Rings(lines)
    return _GRATICULE


# ---------------- writing clips ----------------
def _write_clip(frames, size: tuple[int, int], fps: float, held: int, out: Path) -> int:
    """Pipe pictures (or their raw RGB bytes) to ffmpeg, each shown for ``held`` video frames."""
    from .assemble.mux import _ffmpeg, _run_fed

    rate = Fraction(fps).limit_denominator(1001)
    argv = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "%dx%d" % size, "-r", str(rate), "-i", "-", "-an", "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium",
            "-crf", "17", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", str(out)]
    count = 0

    def data():
        nonlocal count
        for img in frames:
            pixels = img if isinstance(img, bytes) else img.tobytes()
            for _ in range(held):
                yield pixels
                count += 1

    _run_fed(argv, data(), "drawing the clip")
    return count


def _clip(shot_id: str, out: Path, frames: int, fps: float, started: float, label: str = MAP_LABEL) -> Clip:
    import time

    return Clip(shot_id=shot_id, mp4_path=paths.to_rel(out), frames=frames, fps=fps, source_kind=SRC_MAP,
                label=label, seconds_to_render=round(time.perf_counter() - started, 3), peak_vram_gib=0.0)


def _held(fps: float) -> int:
    """Draw at 10 to 15 pictures a second and hold each, as hand animation does."""
    return max(1, round(fps / 12.5))


def opener_painter(job: dict):
    op = Opener(job["loc"], job["now"], tuple(job["size"]), home=job.get("home"))
    return lambda i: op.frame(i / job["fps"])


def render_opener(loc: dict, now: float, size: tuple[int, int], fps: float,
                  run_id: str = "", home: tuple | None = None) -> tuple[Clip, list[str]]:
    """``home``: where the traveller of Santa mode lives, (name, lat, lon), for a trail on the globe."""
    import time

    from . import drawing
    from .geo import haversine_km

    started = time.perf_counter()
    op = Opener(loc, now, size)               # fetches the map; the helpers read the saved copy
    for note in op.notes:
        log.info("[DMM.globe] %s", note)
    out = paths.sub_dir("clips", run_id) / "opener.mp4" if run_id else paths.sub_dir("clips") / "opener.mp4"
    job = {"kind": "opener", "loc": dict(loc), "now": now, "fps": fps, "size": list(size), "count": round(OPENER_S * fps)}
    if home and haversine_km(op.lat, op.lon, *home[1:]) >= TRAIL_LEAST_KM:
        job["home"] = [float(v) for v in home[1:]]
    n = _write_clip(drawing.pictures(job), size, fps, 1, out)
    return _clip("opener", out, n, fps, started, MAP_SANTA_LABEL if "home" in job else MAP_LABEL), op.credits


def flyover_painter(job: dict):
    from . import place_scene
    from .hud import _font

    size, steps, seconds = tuple(job["size"]), job["count"], job["seconds"]
    place = place_scene.load(float(job["loc"]["lat"]), float(job["loc"]["lon"]))
    legs = place_scene.tour(place, seconds)
    font = _font(max(12, int(size[1] * 0.026)))
    names = [place_scene.sights_in(place, leg(0.5), size, font) for leg in legs]

    def picture(i: int):
        k = i * len(legs) // steps
        first = math.ceil(k * steps / len(legs))
        last = math.ceil((k + 1) * steps / len(legs)) - 1
        view = legs[k]((i - first) / max(1, last - first))
        img = place_scene.draw(place, view, job["weather"], job["now"], size, seed=3, phase=i * job["held"] / job["fps"],
                               supersample=1.0 if size[1] > 700 else 1.6, max_buildings=1200)
        place_scene.name_sights(img, place, view, names[k], font)
        return img

    return picture


def render_flyover(loc: dict, weather: dict, now: float, seconds: float, size: tuple[int, int], fps: float,
                   run_id: str = "") -> tuple[Clip, list[str]] | None:
    """A tour of the real place with its sights named, or None where the map has
    nothing to show."""
    import time

    from . import drawing, place_scene

    started = time.perf_counter()
    try:
        place = place_scene.load(float(loc["lat"]), float(loc["lon"]))
    except MapUnavailable as exc:
        log.info("[DMM.globe] no flyover: %s", paths.redact(str(exc)))
        return None
    seconds, held = min(MAX_FLYOVER_S, max(2.0, seconds)), _held(fps)
    out = paths.sub_dir("clips", run_id) / "flyover.mp4" if run_id else paths.sub_dir("clips") / "flyover.mp4"
    job = {"kind": "flyover", "loc": dict(loc), "weather": weather, "now": now, "seconds": seconds, "held": held,
           "fps": fps, "size": list(size), "count": math.ceil(seconds * fps / held)}
    n = _write_clip(drawing.pictures(job), size, fps, held, out)
    return _clip("flyover", out, n, fps, started), place.credits
