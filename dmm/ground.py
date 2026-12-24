"""Beneath your feet: the land and the sea floor around a place, cut open.

A round block of real heights, 80 km across. The cut comes in from the near edge
to the place and turns below it, so the face shows every hill and every drop.
Heights come from the open elevation tiles, which include the sea floor; the map
says what is sea, because Death Valley and the Dead Sea are below sea level too.
The tiles have the bed of some great lakes as well; the map says where those are,
and they are filled up to their shore.
Only heights are known, so the rock is plain: no layers are invented.
"""
from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from . import maptiles, paths
from .contracts import SLICE_LABEL, Clip
from .geo import FEET, IN_FEET, MILE_KM
from .maptiles import MapUnavailable

log = logging.getLogger("DMM.ground")

REACH_KM = 40.0
CELLS = 481                  # heights along each side of the block
EARTH_KM = 6371.0
MAX_LAT = 84.0               # the tiles end at 85 degrees
#: Two zoom levels finer than the water map, never above 10: from 11 on, the deep sea reads 0 m.
FINER = 2
#: A height this far outside the next coarser level is bad data, or less where the land is
#: flat. Bermuda (79 m) had a needle of 482 m that the coarser level puts at 34; real peaks,
#: the Matterhorn too, differ by under 100.
BAD_M, BAD_ON_FLAT_M = 200.0, 40.0
MAST_M = 25.0                # a lone point this far above flat land is not ground
LOW_COAST_M = 60             # under this the heights show rooftops: 50 m in Male, whose ground is 2 m high

SLICE_S, LEAST_S = 9.0, 5.0  # how long the slice is shown, and the shortest time worth it
TILT = math.radians(24.0)    # how far the camera looks down
CAMERA_KM = 170.0
ROWS = 320
TURN = math.radians(65.0)    # how far the cut turns
STRETCHES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)
STEPS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)          # metres or feet between the lines

ROCK_TOP, ROCK_DEEP = (124, 98, 82), (40, 33, 42)
WATER_TOP, WATER_DEEP = (58, 146, 182), (12, 38, 84)
#: Land by height in metres. Muted, because the colour says how high, not what grows there.
LAND_TINTS = ((-500, (70, 92, 88)), (0, (84, 116, 104)), (300, (122, 140, 108)), (1000, (164, 152, 112)),
              (2200, (170, 146, 124)), (3500, (206, 200, 196)), (5000, (244, 246, 250)))


@dataclass
class Block:
    """Heights on a square of ``CELLS`` x ``CELLS`` points around the place, from the
    south-west corner: metres above sea level, down to the bed where ``sea`` is true, and
    the surface of the water where ``lake`` is. ``dry`` is land with no river on it either."""
    ground: object
    sea: object
    lake: object
    dry: object


def load(lat: float, lon: float) -> Block:
    """Fetch the block. Raises MapUnavailable without heights or a map."""
    import numpy as np
    from PIL import Image, ImageDraw

    from .globe import _unit

    if abs(lat) > MAX_LAT:
        raise MapUnavailable("no height data this close to the pole")
    round_km = 2 * math.pi * EARTH_KM * math.cos(math.radians(lat))
    if (180 - abs(lon)) / 360 * round_km < REACH_KM:
        raise MapUnavailable("the two sides of the height data do not meet at 180 degrees")
    z = int(math.log2(round_km / (2.2 * REACH_KM)))          # half a tile reaches past the block
    water = maptiles.features_near(lat, lon, z, ("water",), 2)["water"]

    def level(zoom: int):
        return maptiles.Elevation(lat, lon, zoom, 1.1 * REACH_KM / round_km * 2 ** zoom)

    with ThreadPoolExecutor(2) as pool:
        heights, coarse = pool.map(level, (z + FINER, z + FINER - 1))
    _mend(heights, coarse)

    # a flat plane that touches the Earth at the place
    up = _unit(lat, lon)
    east = np.array([-math.sin(math.radians(lon)), math.cos(math.radians(lon)), 0.0])
    north = np.cross(up, east)
    axis = np.linspace(-REACH_KM, REACH_KM, CELLS) / EARTH_KM
    p = up + axis[None, :, None] * east + axis[:, None, None] * north
    ground = heights.at(np.degrees(np.arctan2(p[..., 2], np.hypot(p[..., 0], p[..., 1]))),
                        np.degrees(np.arctan2(p[..., 1], p[..., 0])), smooth=True).astype(np.float32)
    if not np.isfinite(ground).all():
        raise MapUnavailable("the height data does not reach around this place")

    mask, rivers, lakes = Image.new("L", (CELLS, CELLS), 0), Image.new("L", (CELLS, CELLS), 0), []
    k = (CELLS - 1) / 2 / REACH_KM * EARTH_KM
    for kind, props, parts in water:
        if kind != 3:
            continue
        for part in parts:
            if len(part) < 4:
                continue
            v = _unit(part[:, 1], part[:, 0])
            q = np.column_stack([v @ east, v @ north]) / (v @ up)[:, None] * k + (CELLS - 1) / 2
            hole = float((q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]).sum()) > 0       # islands wind the other way
            if props.get("class") != "lake":
                ImageDraw.Draw(mask if props.get("class") == "ocean" else rivers).polygon(q.ravel().tolist(), fill=0 if hole else 255)
            elif not hole:
                lakes.append([q])
            elif lakes:
                lakes[-1].append(q)
    sea = np.asarray(mask) > 0
    ground, lake = _fill_lakes(ground, lakes, sea)
    ground = np.where(sea, ground, _without_masts(ground, sea))
    # The coast on the map and in the heights differ a little, so land at the shore may not
    # drop below the sea, nor any land below what a hundredth of it reaches.
    if not sea.all():
        lowest = min(0.0, float(np.percentile(ground[~sea], 1)))
        ground = np.where(sea, ground, np.maximum(ground, np.where(_highest_near(sea, 3), 0, lowest)))
    # A single point off Rio is 1,086 m deep in a sea of 95 m.
    if sea.any():
        ground = np.where(sea, np.maximum(ground, np.percentile(ground[sea], 0.1)), ground)
    dry = ~sea & ~_highest_near(lake | (np.asarray(rivers) > 0), 1)
    return Block(np.where(sea, np.minimum(ground, 0), ground).astype(np.float32), sea, lake, dry)


def _fill_lakes(ground, lakes: list, sea) -> tuple:
    """The heights with every lake filled up to its shore, and where the lakes are. Of Lake
    Superior, Baikal and a few others the tiles have the bed, up to 100 m too low for land.
    ``lakes`` holds outlines in cells, each with its islands after it; a lake that crosses
    a tile comes in pieces."""
    import numpy as np
    from PIL import Image, ImageDraw

    pieces, everywhere = [], np.zeros_like(sea)
    for rings in lakes:
        x0, y0 = np.clip(np.floor(rings[0].min(axis=0)).astype(int) - 3, 0, CELLS)
        x1, y1 = np.clip(np.ceil(rings[0].max(axis=0)).astype(int) + 4, 0, CELLS)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        mask = Image.new("L", (int(x1 - x0), int(y1 - y0)), 0)
        for n, ring in enumerate(rings):
            ImageDraw.Draw(mask).polygon((ring - (x0, y0)).ravel().tolist(), fill=0 if n else 255)
        window, wet = (slice(y0, y1), slice(x0, x1)), np.asarray(mask) > 0
        wet = wet & ~sea[window]
        everywhere[window] |= wet
        if wet.any():
            pieces.append((int(wet.sum()), window, wet))
    pieces.sort(key=lambda piece: -piece[0])

    # The water stands as high as the lower part of its own edge: the steep shores beside it,
    # which the outline cuts a little, are higher.
    level = np.full(ground.shape, np.nan, dtype=np.float32)
    for size, window, wet in pieces:
        edge = wet & _highest_near(~everywhere[window], 1)
        known = level[window][_highest_near(wet, 1) & np.isfinite(level[window])]        # a piece of the same lake touches it
        if known.size:
            level[window][wet] = np.median(known)
        elif edge.sum() >= min(8, size):
            level[window][wet] = np.percentile(ground[window][edge], 25)
    near = level.copy()                                       # the shore cells the outline misses by a little
    for shift in (1, 1, 1):
        for axis, step in ((0, shift), (0, -shift), (1, shift), (1, -shift)):
            near = np.where(np.isfinite(near), near, np.roll(near, step, axis=axis))
    return np.where(np.isfinite(near) & ~sea, np.fmax(ground, near), ground).astype(np.float32), everywhere


def _mend(fine, coarse) -> None:
    """Replace needles and pits in ``fine``, with what surrounds them, by the coarser level."""
    import numpy as np

    rows, columns = (np.arange(n) + first * 256 for n, first in zip(fine.grid.shape, (fine.y0, fine.x0)))
    check = coarse.grid[np.clip(rows // 2 - coarse.y0 * 256, 0, coarse.grid.shape[0] - 1)[:, None],
                        np.clip(columns // 2 - coarse.x0 * 256, 0, coarse.grid.shape[1] - 1)]
    high, low = _highest_near(check, 3), -_highest_near(-check, 3)
    allowed = np.minimum(BAD_M, BAD_ON_FLAT_M + high - low)
    bad = (fine.grid > high + allowed) | (fine.grid < low - allowed)
    if bad.any():
        fine.grid = np.where(_highest_near(bad, 6), check, fine.grid)


def _without_masts(ground, sea):
    """Take lone points off flat land: near Astrakhan, 29 m below the sea, one stood at
    117 m, and near New Orleans one at 96 m. Flat means that two rings around the point
    agree, which no hill's do. A point with much sea around it may be a real rock, as tall
    as Ball's Pyramid, so it only goes where nearly all the land is flat."""
    import numpy as np

    def rings(values):
        wide = np.pad(values, 10, mode="edge")
        return np.stack([wide[10 + j:10 + j + CELLS, 10 + i:10 + i + CELLS]
                         for far in (5, 10) for j in (-far, 0, far) for i in (-far, 0, far) if i or j])
    around = np.sort(rings(np.where(sea, 0, ground)), axis=0)          # a low island is no mast on the sea floor
    low, middle, high = around[1], around[8], around[14]         # one of the sixteen may be bad as well
    lone = (ground > high + MAST_M) & (high - low < MAST_M)
    if not sea.all() and np.percentile(ground[~sea], 99) > MAST_M:
        lone &= rings(sea).sum(axis=0) <= 4
    return np.where(_highest_near(lone, 3), middle, ground) if lone.any() else ground


def _highest_near(values, reach: int):
    """The highest value within ``reach`` cells, along each axis in turn."""
    import numpy as np

    for axis in (0, 1):
        padded = np.pad(values, [(reach, reach) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
        values = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1, axis=axis).max(axis=-1)
    return values


def _disc():
    import numpy as np

    axis = np.linspace(-1, 1, CELLS)
    return np.hypot(axis[None, :], axis[:, None]) <= 0.98


def facts(block: Block) -> dict:
    """What the slice shows, in metres; None where there is no land or no sea."""
    import numpy as np

    dry = block.dry if (_disc() & block.dry).any() else ~block.sea          # the bed of a river is not land
    land, wet = block.ground[_disc() & dry], block.ground[_disc() & block.sea]
    return {"radius_km": round(REACH_KM), "here_m": round(float(block.ground[CELLS // 2, CELLS // 2])),
            "highest_m": round(float(land.max())) if land.size else None,
            "lowest_m": round(float(np.percentile(land, 0.1))) if land.size else None,       # not a single bad cell
            "deepest_m": round(float(-wet.min())) if wet.size else None}


def about(metres: float) -> int:
    """Rounded the way the data deserves: known peaks read up to 5% low."""
    step = 5 if abs(metres) < 100 else 10 if abs(metres) < 1000 else 100
    return int(round(metres / step) * step)


# ---------------- drawing ----------------
def _tint(values, stops):
    import numpy as np

    at = [s[0] for s in stops]
    return np.stack([np.interp(values, at, [s[1][c] for s in stops]) for c in range(3)], axis=-1)


class Slice:
    """Draws the block with everything in front of the cut taken away."""

    def __init__(self, loc: dict, size: tuple[int, int], supersample: float = 1.25):
        import numpy as np

        self.block = block = load(float(loc["lat"]), float(loc["lon"]))
        self.name, self.facts, self.size, self.ss = str(loc["name"]), facts(block), size, supersample
        self.top = np.where(block.sea, 0, block.ground).astype(np.float32)
        disc, axis = _disc(), np.linspace(-REACH_KM, REACH_KM, CELLS)
        self.low, self.high = float(block.ground[disc].min()), float(self.top[disc].max())
        self.floor = self.low - max(4.0, 0.14 * (self.high - self.low))

        # the last cut runs through the place and the farthest point from sea level
        def point(where):
            j, i = np.unravel_index(int(np.argmax(np.where(disc, where, -np.inf))), where.shape)
            return float(axis[i]), float(axis[j])

        deep = self.facts["deepest_m"] or 0
        self.peak = point(np.where(block.sea, -np.inf, block.ground)) if self.facts["highest_m"] is not None else None
        self.pit = point(np.where(block.sea, -block.ground, -np.inf)) if deep >= 20 else None
        e, n = self.pit if self.pit and deep >= abs(self.facts["highest_m"] or 0) else self.peak or self.pit or (1.0, 0.0)
        self.bearing = math.atan2(e, n) - math.pi / 2                    # the way the camera looks
        far = axis[None, :] * math.sin(self.bearing) + axis[:, None] * math.cos(self.bearing)
        behind = far > 1.0
        if self.pit and self.peak and (e, n) == self.pit:
            turn_round = self.peak[0] * math.sin(self.bearing) + self.peak[1] * math.cos(self.bearing) < 0
        else:
            turn_round = self.top[disc & behind].mean() < self.top[disc & (far < -1.0)].mean()
        if turn_round:                                                   # the higher side stays as the backdrop
            self.bearing += math.pi

        # as tall as fits between the credits and the label, in a round number of times
        W, H = size
        hills = self.high - (self.facts["lowest_m"] or 0)
        for self.stretch in reversed(STRETCHES):
            self.middle = 0.0
            tops, floor = self._extent()
            times = self.stretch * self._scale(1.0) / 1000 / H
            if floor - tops <= 0.58 * H and (self.high - self.low) * times <= 0.34 and hills * times <= 0.17:
                break
        self.middle = 0.54 * H - (tops + floor) / 2
        self.colours = self._colours()
        spread = self.high - self.floor
        apart = 0.032 * H / (self.stretch * self._scale(1.0) / 1000)          # room for a line of text
        self.unit, self.sign = (1 / FEET, "ft") if loc.get("country") in IN_FEET else (1.0, "m")
        steps = [s * self.unit for s in STEPS]
        self.step = next((s for s in steps if spread / s <= 6 and s >= apart), steps[-1])

    def _scale(self, u: float) -> float:
        """Pixels for a kilometre at the place; the camera comes a little closer."""
        return self.size[0] * (0.35 + 0.06 * _ease(u / 0.6)) / REACH_KM

    def _extent(self) -> tuple[float, float]:
        """The highest and lowest pixel of the block once the cut has reached the place."""
        import numpy as np

        d, x = np.meshgrid(np.linspace(0, REACH_KM * 0.98, 60), np.linspace(-1, 1, 121), indexing="ij")
        x = x * np.sqrt(np.maximum(REACH_KM ** 2 - d ** 2, 0)) * 0.98
        tops = self._y(d, self._sample(self.top, x, d, self.bearing), 1.0)
        return float(tops.min()), float(self._y(0.0, self.floor, 1.0))

    def _middle(self, u: float) -> float:
        """Screen row of the place at sea level; the uncut block hangs lower, so it starts higher."""
        return self.middle - 0.12 * self.size[1] * (1 - _ease(u / 0.6))

    def _y(self, d, metres, u: float):
        """Screen row of a point ``d`` km behind the place, at a height."""
        lift = d * math.sin(TILT) + metres / 1000 * self.stretch * math.cos(TILT)
        return self._middle(u) - self._scale(u) * CAMERA_KM * lift / (CAMERA_KM + d * math.cos(TILT))

    def _x(self, x: float, d: float, u: float) -> float:
        return self.size[0] / 2 + self._scale(u) * CAMERA_KM * x / (CAMERA_KM + d * math.cos(TILT))

    @staticmethod
    def _sample(grid, x, d, bearing: float):
        """Grid values ``x`` km to the right of the place and ``d`` km behind it."""
        s, c = math.sin(bearing), math.cos(bearing)
        k, mid = (CELLS - 1) / 2 / REACH_KM, (CELLS - 1) / 2
        return maptiles.blend(grid, (x * c + d * s) * k + mid, (d * c - x * s) * k + mid)

    def _colours(self):
        """The surface seen from above: tinted by height, lit from the north-west."""
        import numpy as np

        ground = self.block.ground
        cell_m = 2000 * REACH_KM / (CELLS - 1)
        dy, dx = np.gradient(ground * min(self.stretch, 12) / cell_m)
        light = (0.55 * dx - 0.55 * dy + 0.63) / np.sqrt(dx ** 2 + dy ** 2 + 1)
        depth = np.sqrt(np.clip(-ground / max(1.0, -self.low), 0, 1))
        land = _tint(ground, LAND_TINTS) * np.clip(0.45 + 0.85 * light, 0.25, 1.35)[..., None]
        sea = _tint(depth, ((0, WATER_TOP), (1, WATER_DEEP))) * np.clip(0.8 + 0.32 * light, 0.6, 1.2)[..., None]
        lake = np.array(WATER_TOP, float) * np.clip(0.8 + 0.32 * light, 0.6, 1.2)[..., None]
        land = np.where(self.block.lake[..., None], lake, land)
        return np.clip(np.where(self.block.sea[..., None], sea, land), 0, 255).astype(np.float32)

    def _place(self, u: float) -> tuple[float, float]:
        """Where the cut is, in km behind the place, and which way the camera looks."""
        return -0.97 * REACH_KM * (1 - _ease(u / 0.55)), self.bearing - TURN * (1 - _ease(u))

    def frame(self, u: float):
        """The picture at ``u``, from 0 to 1."""
        import numpy as np
        from PIL import Image

        W, H = (round(v * self.ss) for v in self.size)
        cut, bearing = self._place(u)
        d = np.linspace(cut, REACH_KM, ROWS, dtype=np.float32)[:, None]
        away = CAMERA_KM + d * math.cos(TILT)
        focal = self._scale(u) * CAMERA_KM
        x = ((np.arange(W, dtype=np.float32) + 0.5) / self.ss - self.size[0] / 2)[None, :] * away / focal
        inside = x ** 2 + d ** 2 <= (0.98 * REACH_KM) ** 2
        near = np.argmax(inside, axis=0)                 # the first part of the block in each column
        column, has = np.arange(W), inside.any(axis=0)

        # which row of the ground each pixel shows: the nearest one that reaches this high
        rows = np.where(inside, self._y(d, self._sample(self.top, x, d, bearing), u) * self.ss, H)
        reach = np.clip(np.ceil(np.minimum.accumulate(rows, axis=0)), 0, H).astype(np.int64)
        hits = np.bincount((reach * W + column[None, :]).ravel(), minlength=(H + 1) * W).reshape(H + 1, W)[:H]
        shown = ROWS - np.cumsum(hits, axis=0)

        y = (np.arange(H, dtype=np.float32) + 0.5)[:, None] / self.ss
        img = _tint(y[:, 0] / self.size[1], ((0, (12, 16, 32)), (1, (4, 6, 14)))).astype(np.float32)[:, None, :].repeat(W, axis=1)
        py, px = np.nonzero((shown < ROWS) & (shown > near) & has)
        r = shown[py, px]
        img[py, px] = self._sample(self.colours, x[r, px], d[r, 0], bearing)

        # the face of the cut, and the rim of the block beside it
        fy, fx = np.nonzero((shown == near) & has)
        row = near[fx]
        x0 = x[row, fx]
        d0 = np.maximum(cut, -np.sqrt(np.maximum((0.98 * REACH_KM) ** 2 - x0 ** 2, 0)))        # between two rows
        metre = away[row, 0] / focal / (self.stretch * math.cos(TILT)) * 1000
        height = (self._middle(u) - y[fy, 0]) * metre - d0 * math.tan(TILT) / self.stretch * 1000
        keep = height > self.floor
        fy, fx, row, d0, x0, metre, height = (v[keep] for v in (fy, fx, row, d0, x0, metre, height))
        bed = self._sample(self.block.ground, x0, d0, bearing)
        rock = _tint((self.high - height) / (self.high - self.floor), ((0, ROCK_TOP), (1, ROCK_DEEP)))
        water = _tint(np.sqrt(np.clip(height / min(self.low, -1.0), 0, 1)), ((0, WATER_TOP), (1, WATER_DEEP)))
        wall = np.where((height > bed)[:, None], water, rock)
        lines = np.abs((height + self.step / 2) % self.step - self.step / 2) < 0.6 * metre
        wall[lines] = wall[lines] * 0.8 + 44
        wall[np.abs(height - bed) < 1.6 * metre] = (236, 206, 160)
        img[fy, fx] = wall * np.where(row == 0, 1.0, 0.72)[:, None]

        out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
        out = out.resize(self.size, Image.Resampling.LANCZOS) if self.ss != 1 else out
        self._words(out, u, cut, bearing)
        return out

    def _words(self, img, u: float, cut: float, bearing: float) -> None:
        from PIL import Image, ImageDraw

        from .distill import COMPASS
        from .globe import PIN
        from .hud import _font

        W, H = self.size
        d, font, small = ImageDraw.Draw(img), _font(max(12, int(H * 0.030))), _font(max(10, int(H * 0.023)))
        ink, white = (232, 236, 240), (255, 255, 255)
        px, py = self._x(0, 0, u), self._y(0, float(self.top[CELLS // 2, CELLS // 2]), u)
        tip, r = py - H * 0.085, H * 0.009
        name = d.textbbox((px + 2 * r, tip), self.name, font=font, anchor="lm")
        half = math.sqrt(max(0.0, (0.98 * REACH_KM) ** 2 - cut ** 2))
        left, right = self._x(-half, cut, u), self._x(half, cut, u)

        def write(d, x, y, text, anchor, use=small, fill=ink):
            d.text((x, y), text, font=use, fill=fill, anchor=anchor, stroke_width=max(1, H // 360), stroke_fill=(6, 8, 16))

        def scale(d):
            level = math.ceil(self.floor / self.step) * self.step
            while level <= self.high:
                write(d, left - W * 0.008, self._y(cut, level, u), "sea level" if abs(level) < 0.1 else f"{round(level / self.unit):,} {self.sign}", "rm")
                level += self.step
            y = self._y(cut, self.floor, u) + H * 0.012
            for x, side in ((left, -math.pi / 2), (right, math.pi / 2)):
                write(d, x, y, COMPASS[round((bearing + side) / (math.pi / 4)) % 8], "ma")
            times = "heights to scale" if self.stretch == 1 else f"heights drawn {self.stretch} times taller"
            wide = f"{2 * REACH_KM:.0f} km" if self.sign == "m" else f"{2 * REACH_KM / MILE_KM:.0f} miles"
            write(d, W / 2, y, f"{wide} across, {times}", "ma")

        def extremes(d):
            s, c = math.sin(bearing), math.cos(bearing)
            for spot, metres in ((self.peak, self.facts["highest_m"]), (self.pit, -(self.facts["deepest_m"] or 0))):
                if spot is None or math.hypot(*spot) < 3 or (spot is self.peak and self.pit and metres < LOW_COAST_M):
                    continue
                across, behind = spot[0] * c - spot[1] * s, spot[0] * s + spot[1] * c
                # a peak shows wherever it is left standing, the sea floor only where the cut meets it
                if behind < cut - 0.5 or (spot is self.pit and behind > cut + 1.5):
                    continue
                x, y = self._x(across, behind, u), self._y(behind, metres, u)
                below = spot is self.pit
                text = f"about {about(abs(metres) / self.unit):,} {self.sign}" + (" deep" if below else " below sea level" if metres < 0 else "")
                side = "l" if x < left + W * 0.05 else "r" if x > right - W * 0.05 or px - W * 0.1 < x < px else "m"
                at, anchor = (x, y + (H * 0.012 if below else -H * 0.012)), side + ("a" if below else "d")
                box = d.textbbox(at, text, font=small, anchor=anchor)
                if box[0] < name[2] and box[2] > px and box[1] < name[3] and box[3] > name[1]:
                    continue                                              # the name of the place comes first
                d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=ink)
                write(d, *at, text, anchor)

        # the numbers come in with the cut, the highest and deepest points once the block has nearly come to rest
        for words, shown in ((scale, _ease((u - 0.35) / 0.2)), (extremes, _ease((u - 0.7) / 0.12))):
            if shown >= 1:
                words(d)
            elif shown > 0:              # Pillow draws outlined text at full strength, so a layer fades instead
                layer = Image.new("RGBA", self.size, (0, 0, 0, 0))
                words(ImageDraw.Draw(layer))
                img.paste(layer, (0, 0), layer.getchannel("A").point([round(v * shown) for v in range(256)]))
        d.line([px, py, px, tip], fill=PIN, width=max(2, H // 300))
        d.ellipse([px - r, tip - r, px + r, tip + r], fill=PIN, outline=white, width=max(1, H // 480))
        write(d, px + 2 * r, tip, self.name, "lm", font, white)


def _ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def painter(job: dict):
    view = Slice(job["loc"], tuple(job["size"]), 1.0 if job["size"][1] > 1000 else 1.25)
    return lambda i: view.frame(i / max(1, job["count"] - 1))


def render_slice(loc: dict, seconds: float, size: tuple[int, int], fps: float,
                 run_id: str = "") -> tuple[Clip, list[str]] | None:
    """The slice as a clip, or None where the heights or the map are missing."""
    import time

    from . import drawing, globe

    started = time.perf_counter()
    try:
        load(float(loc["lat"]), float(loc["lon"]))           # the helpers read the saved tiles
    except MapUnavailable as exc:
        log.info("[DMM.ground] no slice: %s", paths.redact(str(exc)))
        return None
    held = globe._held(fps)
    out = (paths.sub_dir("clips", run_id) if run_id else paths.sub_dir("clips")) / "slice.mp4"
    job = {"kind": "slice", "loc": dict(loc), "size": list(size), "count": math.ceil(seconds * fps / held)}
    n = globe._write_clip(drawing.pictures(job), size, fps, held, out)
    return globe._clip("slice", out, n, fps, started, SLICE_LABEL), [maptiles.MAP_CREDIT, maptiles.DEM_CREDIT]
