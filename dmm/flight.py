"""Santa mode: the gift-bringer's way through the real streets.

The route follows the roads of the map, the height comes from the houses beside it, and
the camera keeps to the same way, so neither of them ever goes through a wall. Four
scenes: the chase down the street, a view from the corner, the stop, and the farewell.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache

from . import geo, sleigh

#: The scenes and when each one ends, as a share of the whole flight.
SCENES = (("chase", 0.36), ("corner", 0.55), ("stop", 0.84), ("farewell", 1.0))
#: The last present is opened this far into the stop.
OPENED = 0.42
#: Metres a second, and how the traveller goes: through the air, over the roofs, in the street.
SPEED = {"air": 15.0, "roofs": 10.0, "street": 6.5}
STRIDES_S = {"air": 1.7, "roofs": 1.6, "street": 1.25}
ROUTE_M, STEP_M, SHORTEST_M = 460.0, 1.0, 120.0
TURN_MOST = math.radians(55)
BESIDE_M = 120.0
DUST = (255, 224, 150)
#: How long a flight lasts at least, and the length from which other views come before it.
SHORTEST_S, LONGEST_S = 20.0, 45.0
#: The stop with the last present comes within this part of the flight.
STOP_FROM, STOP_UNTIL = 0.34, 0.72
#: The credits stay up for this long at the end, not over the whole flight.
CREDITS_S = 6.0
#: The camera looks straight at the traveller, however little sky that leaves.
SKY = -9.0


@dataclass
class Route:
    points: object          # (n, 2), one metre apart
    roof: object            # (n,) tallest roof within reach of the traveller, 0 where there is none
    around: object          # (n,) the usual height of the houses beside the way
    street: bool = True     # whether it follows one


# ---------------- the way ----------------
def _spread(line, step: float):
    """Points every ``step`` metres along a line."""
    import numpy as np

    run = np.hypot(*np.diff(line, axis=0).T)
    along = np.concatenate([[0], np.cumsum(run)])
    at = np.arange(0, max(step, along[-1]), step)
    return np.column_stack([np.interp(at, along, line[:, 0]), np.interp(at, along, line[:, 1])])


def _soften(values, width: float):
    """A running average with soft edges; the ends stay where they are."""
    import numpy as np

    half = int(width * 3)
    if len(values) < 3 or half < 1:
        return values
    bell = np.exp(-0.5 * (np.arange(-half, half + 1) / width) ** 2)
    flat = np.asarray(values, float).reshape(len(values), -1)
    first, last = 2 * flat[:1] - flat[half:0:-1] if len(flat) > half else np.repeat(flat[:1], half, 0), None
    last = 2 * flat[-1:] - flat[-2:-half - 2:-1] if len(flat) > half else np.repeat(flat[-1:], half, 0)
    wide = np.concatenate([first, flat, last])
    out = np.stack([np.convolve(wide[:, k], bell / bell.sum(), "valid") for k in range(flat.shape[1])], axis=1)
    return out.reshape(np.shape(values))


def _highest_near(values, reach: int):
    import numpy as np

    padded = np.pad(values, reach, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1).max(axis=1)


def roofs_near(buildings: list, points, reach: float):
    """For every point the tallest roof within ``reach`` metres, 0 where the way is free."""
    import numpy as np

    points = np.asarray(points, float)
    out = np.zeros(len(points))
    if not len(points):
        return out
    x, y = points.T
    (west, south), (east, north) = (points.min(axis=0) - reach).tolist(), (points.max(axis=0) + reach).tolist()
    for b in buildings:
        x0, y0, x1, y1 = b.box
        if x1 < west or y1 < south or x0 > east or y0 > north:
            continue
        close = np.nonzero((x > x0 - reach) & (x < x1 + reach) & (y > y0 - reach) & (y < y1 + reach) & (out < b.height))[0]
        if not len(close):
            continue
        p, a, e = points[close][:, None], b.xy[None], np.roll(b.xy, -1, axis=0)[None]
        run = e - a
        t = np.clip(((p - a) * run).sum(axis=2) / np.maximum((run ** 2).sum(axis=2), 1e-9), 0, 1)
        gap = np.sqrt((((p - a) - run * t[..., None]) ** 2).sum(axis=2)).min(axis=1)
        crossed = ((a[..., 1] > p[..., 1]) != (e[..., 1] > p[..., 1])) & (
            p[..., 0] < (e[..., 0] - a[..., 0]) * (p[..., 1] - a[..., 1]) / np.where(e[..., 1] == a[..., 1], 1e-9, e[..., 1] - a[..., 1]) + a[..., 0])
        out[close[(gap < reach) | (crossed.sum(axis=1) % 2 == 1)]] = b.height
    return out


def _follow(ways: list, start: int, forward: bool, length: float):
    """The way ahead from one road: straight on at every end, as long as one goes on."""
    import numpy as np

    line = ways[start][1] if forward else ways[start][1][::-1]
    path, used, total = [line], {start}, len(line) * 5.0
    while total < length:
        end, before = path[-1][-1], path[-1][-min(4, len(path[-1]))]
        heading = math.atan2(end[1] - before[1], end[0] - before[0])
        best = None
        for k, (_width, points) in enumerate(ways):
            if k in used:
                continue
            gap = np.hypot(points[:, 0] - end[0], points[:, 1] - end[1])
            i = int(gap.argmin())
            if gap[i] > 9:
                continue
            for on in (points[i:], points[i::-1]):
                if len(on) < 5:
                    continue
                turn = abs((math.atan2(on[4][1] - on[0][1], on[4][0] - on[0][0]) - heading + math.pi) % (2 * math.pi) - math.pi)
                if turn < TURN_MOST and (best is None or turn < best[0]):
                    best = (turn, k, on)
        if best is None:
            break
        used.add(best[1])
        path.append(best[2])
        total += len(best[2]) * 5.0
    return np.concatenate(path)


def find_route(place, length: float = ROUTE_M) -> Route:
    """The best street of the place: wide, near the middle, with houses along it and few
    bends. With no street long enough, a straight line with as few houses in the way as can be."""
    import numpy as np

    houses = np.array([b.centre for b in place.buildings]) if place.buildings else np.zeros((0, 2))
    best = None
    for least in (8, 6, 4):
        ways = [(w, _spread(q, 5.0)) for w, q in place.roads if w >= least and w < 14 and len(q) > 1]
        ways = [(w, q) for w, q in ways if len(q) >= 4 and np.hypot(*q.T).min() < 900]
        first = sorted(range(len(ways)), key=lambda k: -len(ways[k][1]) * ways[k][0] / (150 + float(np.hypot(*ways[k][1].T).min())))[:36]
        for k in first:
            for forward in (True, False):
                line = _follow(ways, k, forward, length)[:int(length / 5) + 1]
                long = len(line) * 5.0
                if long < SHORTEST_M:
                    continue
                mids = line[::4]
                gap = np.hypot(houses[:, None, 0] - mids[None, :, 0], houses[:, None, 1] - mids[None, :, 1]) if len(houses) else np.full((1, len(mids)), 1e9)
                lined = float(np.minimum((gap < 45).sum(axis=0), 4).mean() / 4)
                turns = np.unwrap(np.arctan2(*np.diff(line[::3], axis=0).T[::-1])) if len(line) > 9 else np.zeros(2)
                bends = float(np.abs(np.diff(turns)).sum())
                seen = mids[2:-4] if len(mids) > 8 else mids         # nobody travels the very ends
                beside = [np.hypot(seen[:, 0] - x, seen[:, 1] - y).min() < BESIDE_M for _n, x, y in place.landmarks]
                sights = 0.12 * min(sum(beside), 4) + 0.35 * min(sum(beside[:5]), 2)          # the first five are the best known
                score = 2.2 * lined + 1.6 * long / length + 0.05 * ways[k][0] + sights - 0.18 * bends - float(np.hypot(*mids.T).mean()) / 1500
                if best is None or score > best[0]:
                    best = (score, line)
        if best is not None and best[0] > 2.4:
            break
    line = best[1] if best else _open_line(place, length)
    points = _soften(_spread(line, STEP_M), 11.0)
    roof = roofs_near(place.buildings, points, 5.0)
    near = [np.sort(np.array([b.height for b in place.buildings if math.hypot(b.centre[0] - x, b.centre[1] - y) < 60]) if place.buildings else np.zeros(0))
            for x, y in points[::20]]
    usual = np.array([float(h[len(h) // 2]) if len(h) else 0.0 for h in near])
    return Route(points, roof, np.interp(np.arange(len(points)), np.arange(len(usual)) * 20, usual), best is not None)


def _open_line(place, length: float):
    """The straight line near the middle with the fewest houses in the way, the nearest of equals."""
    import numpy as np

    lines = []
    for off in (0.0, 60.0, -60.0, 130.0, -130.0, 220.0, -220.0):
        for turn in np.arange(12) * math.pi / 12 + 0.13:
            ahead = np.array((math.cos(turn), math.sin(turn)))
            middle = np.array((-ahead[1], ahead[0])) * off
            lines.append(np.array([middle - ahead * length / 2, middle + ahead * length / 2]))
    if not place.buildings:
        return lines[0]
    return min(lines, key=lambda line: int((roofs_near(place.buildings, _spread(line, 4.0), 6.0) > 0).sum()))      # the first of equals


def _pace(team: str, look: dict, way: str) -> tuple[float, float, float]:
    """(metres a second, length, height) of a team."""
    import numpy as np

    points = sleigh.build(team, look, None).points
    long = float(np.ptp(points[:, 0]))
    return SPEED[way] * (0.62 if way == "street" and long < 2.5 else 1.0), long, float(points[:, 2].max())


def _beside(place, route: Route) -> list[tuple[float, int, str]]:
    """(distance, metres along the way, name) of every named sight near the way, the best known first."""
    import numpy as np

    rows = []
    for name, x, y in place.landmarks:
        gap = np.hypot(route.points[:, 0] - x, route.points[:, 1] - y)
        if gap.min() < BESIDE_M:
            rows.append((float(gap.min()), int(gap.argmin()), name))
    return rows


def sights_on_the_way(place, team: str, look: dict, way: str, route: Route | None = None) -> list[str]:
    """Up to two named sights that a flight of any length passes before its stop, in that
    order. Only names a voice for English can try, so Latin letters."""
    route = route or find_route(place)
    speed, long, _tall = _pace(team, look, way)
    first, last = _start(route, long), len(route.points) - 2 * speed - long - 20      # the ends of a route are never travelled
    rows = [(at, name) for _gap, at, name in _beside(place, route) if first <= at <= last and all(ord(c) < 0x250 for c in name) and len(name) <= 40]
    sure = speed * STOP_FROM * SHORTEST_S
    return [name for _at, name in sorted([*rows[:1], *[row for row in rows[1:] if abs(row[0] - rows[0][0]) <= sure][:1]])]


def _start(route: Route, long: float) -> float:
    """Metres along the way where a team of that length begins: the camera needs room behind it."""
    return min(_room(long) + long, len(route.points) * 0.25)


def _room(long: float) -> float:
    """How far behind a team of that length the camera stays."""
    return 11.0 + 1.15 * long


def _landing(place, route: Route, long: float) -> tuple:
    """A roof near the end of the way that is wide enough to stand on: (x, y, z, heading), and
    how steeply to climb when leaving it."""
    import numpy as np

    def steep(x: float, y: float, z: float, heading: float) -> float:
        """How steeply to climb from there to clear the houses ahead."""
        gone = np.arange(6.0, 100.0, 6.0)
        roofs = roofs_near(place.buildings, np.column_stack([x + gone * math.cos(heading), y + gone * math.sin(heading)]), 4.0)
        return float(np.where(roofs > z + 0.3, (roofs + 2.5 - z) / (gone - 4.0), 0.0).max())      # its own roof is no obstacle

    end = route.points[int(len(route.points) * 0.7):]
    rows = []
    for b in place.buildings:
        if not 5 <= b.height <= 70:
            continue
        gap = float(np.hypot(end[:, 0] - b.centre[0], end[:, 1] - b.centre[1]).min())
        if gap > 140:
            continue
        run = np.roll(b.xy, -1, axis=0) - b.xy
        size = np.hypot(*run.T)
        k = int(size.argmax())
        ahead = run[k] / max(size[k], 1e-6)
        along, across = b.xy @ ahead, b.xy @ (-ahead[1], ahead[0])
        reach, deep = float(np.ptp(along)), float(np.ptp(across))
        middle = ahead * (along.max() + along.min()) / 2 + np.array((-ahead[1], ahead[0])) * (across.max() + across.min()) / 2
        rows.append((min(reach / long, 1.2) + min(deep / 6, 1.2) + (0.3 if b.mapped_height else 0) - (0.8 if b.roof else 0) - gap / 200 - abs(b.height - 18) / 90,
                     float(middle[0]), float(middle[1]), b.height, math.atan2(ahead[1], ahead[0])))
    best = None
    for score, x, y, z, heading in sorted(rows, reverse=True)[:14]:
        spots = [(x + k * long * 0.5 * math.cos(heading), y + k * long * 0.5 * math.sin(heading)) for k in (-1, 0, 1)]
        spots += [(x + long * math.cos(a), y + long * math.sin(a)) for a in (0, 1.57, 3.14, 4.71)]
        over = np.maximum(roofs_near(place.buildings, spots, 2.0) - z, 0)
        score -= 0.9 * (over[:3].max() > 0.5) + 0.05 * min(12, over[3:].mean())
        climb, heading = min((steep(x, y, z, h), h) for h in (heading, heading + math.pi))
        score -= 1.5 * max(0.0, climb - 0.4)
        if best is None or score > best[0]:
            best = (score, x, y, z, heading, climb)
    if best and best[0] > 0.5:
        return best[1:5], best[5]
    x, y = route.points[-1]
    step = route.points[-1] - route.points[-min(8, len(route.points))]
    stop = float(x), float(y), max(16.0, float(route.roof[-1]) + 5), math.atan2(step[1], step[0])
    return stop, steep(*stop)


def neighbourhood(place, route: Route, ask: bool = False):
    """The place as a flight needs it: every house beside the way, the tall ones further off,
    roofs as the map describes them, and chimneys (drawn in, like the windows)."""
    from dataclasses import replace

    import numpy as np

    from . import roofs
    from .place_scene import Building

    way = route.points[::12]
    rows = []
    for b in place.buildings:
        gap = float(np.hypot(way[:, 0] - b.centre[0], way[:, 1] - b.centre[1]).min())
        if gap < 240 or b.height * 32 > gap:
            rows.append((gap, b))
    rows.sort(key=lambda row: row[0])
    houses = [replace(b, roof=[], eaves=None) for _gap, b in rows[:1700]]
    near = replace(place, buildings=houses)
    reach = min(900.0, float(np.hypot(*way.T).max()) + 160.0)
    roofs.put_on(near, roofs.fetch(place.lat, place.lon, reach, ask=ask))
    more = []
    for (gap, _b), b in zip(rows[:1700], houses):
        size = np.ptp(b.xy, axis=0)
        if gap > 150 or not 4 <= b.height <= 34 or min(size) < 7 or b.roof and len(b.roof) > 4:
            continue
        rng = random.Random(int(abs(b.centre[0]) * 97 + abs(b.centre[1]) * 31))  # noqa: S311 -- drawing
        for k in rng.sample(range(len(b.xy)), min(len(b.xy), rng.randint(1, 2))):
            at = b.xy[k] + (np.array(b.centre) - b.xy[k]) * 0.17
            if not roofs_near([b], [at], 0.01)[0]:
                continue
            w, z = rng.uniform(0.45, 0.7), b.walls if b.roof else b.height
            top = z + rng.uniform(1.3, 2.0) + (1.6 if b.roof else 0)
            ring = np.array([(at[0] - w, at[1] - w), (at[0] - w, at[1] + w), (at[0] + w, at[1] + w), (at[0] + w, at[1] - w)])
            more.append(Building(ring, top, z, (138, 92, 78), True, (float(at[0]), float(at[1]))))
    near.buildings = houses + more
    return near


# ---------------- who is where, and who looks ----------------
class Flight:
    """Positions of the traveller and the camera at every moment of a flight of ``seconds``."""

    #: What takes long to work out. The helper processes get it with their job.
    WORKED_OUT = ("track", "height", "eye_height", "stop", "climb", "corner", "side")

    def __init__(self, place, team: str, look: dict, way: str, seconds: float, reveal: float | None = None, ask: bool = False,
                 worked_out: dict | None = None, sights: list | tuple = ()):
        import numpy as np

        self.place, self.team, self.look, self.way, self.seconds = place, team, look, way, seconds
        self.speed, self.long, self.tall = _pace(team, look, way)
        self.back = _room(self.long)
        ends = [share * seconds for _name, share in SCENES]
        if reveal is not None:                         # the stop fits the words
            stop = min(max(reveal, STOP_FROM * seconds), STOP_UNTIL * seconds)
            ends[1], ends[0] = stop, stop * 0.62
            ends[2] = max(stop + 5.0, seconds - max(3.5, 0.16 * seconds))
        self.scenes = [(name, a, b) for (name, _), a, b in zip(SCENES, [0.0, *ends], [*ends[:-1], seconds])]
        need = self.speed * (ends[1] + 2) + self.back + 2 * self.long + 20
        self.route = Route(*(np.array(v) for v in worked_out["route"])) if worked_out else self._from_the_sights(find_route(place), need, sights)
        self.speed *= min(1.0, (len(self.route.points) - 1) / need)
        self.place = neighbourhood(place, self.route, ask)
        self.first = _start(self.route, self.long)
        if worked_out:
            for name in self.WORKED_OUT:
                value = worked_out[name]
                setattr(self, name, np.array(value) if name in ("track", "height", "eye_height") else value)
        else:
            self._work_out(ends)

    def _from_the_sights(self, route: Route, need: float, sights) -> Route:
        """The part of the way that begins at the sights the story names, as far as that leaves
        a way long enough. Who walks sees only a quarter of it."""
        at = [metres for _gap, metres, name in _beside(self.place, route) if name in sights]
        skip = int(max(0, min(min(at, default=0) - self.back - self.long, len(route.points) - 1 - need)))
        return Route(route.points[skip:], route.roof[skip:], route.around[skip:], route.street)

    def worked_out(self) -> dict:
        def plain(value):
            return value.tolist() if hasattr(value, "tolist") else [plain(v) for v in value] if isinstance(value, (list, tuple)) else value

        route = [self.route.points, self.route.roof, self.route.around]
        return {"route": plain(route), **{name: plain(getattr(self, name)) for name in self.WORKED_OUT}}

    def _work_out(self, ends: list) -> None:
        import numpy as np

        place, way, n = self.place, self.way, len(self.route.points)
        roof, usual = self.route.roof, self.route.around
        self.track = self.route.points
        if way == "roofs":                             # over the row of houses beside the street
            step = np.gradient(self.track, axis=0)
            step /= np.maximum(np.hypot(*step.T), 1e-9)[:, None]
            side = np.column_stack([-step[:, 1], step[:, 0]]) * 15.0
            both = [roofs_near(place.buildings, self.track + s * side, 3.0) for s in (1, -1)]
            left = (both[0] > 0).mean() >= (both[1] > 0).mean()
            self.track, roof = self.track + (side if left else -side), both[0 if left else 1]
            floor = np.where(roof > 0, roof, 0)
            high = _soften(_highest_near(floor, 9), 5.0)
            self.height = np.maximum(high, np.where(roof > 0, roof, 0)) + 0.15
        elif way == "street":
            self.height = np.zeros(n)
        else:
            cruise = np.clip(0.62 * usual, 8.0, 24.0)
            need_z = np.where(roof > 0, roof + 3.0, 0.0)
            high = _soften(_highest_near(np.maximum(cruise, need_z), 16), 9.0)
            self.height = np.maximum(high, need_z)
        blocked = roofs_near(place.buildings, self.route.points, 7.0)
        eyes = np.maximum(self.height if way != "roofs" else 0, 0) + 0.30 * self.back + (3.0 if way == "street" else 0.0)
        self.eye_height = _soften(_highest_near(np.maximum(eyes, np.where(blocked > 0, blocked + 4.0, 0.0)), 14), 8.0)
        self.eye_height = np.maximum(self.eye_height, np.where(blocked > 0, blocked + 3.0, 0.0))
        self.climb = 0.0
        if way == "street":
            k = int(min(n - 1, self.first + self.speed * (ends[1] + 1.5)))
            step = self.track[min(n - 1, k + 4)] - self.track[max(0, k - 4)]
            self.stop = (float(self.track[k][0]), float(self.track[k][1]), 0.0, math.atan2(step[1], step[0]))
        else:
            self.stop, steep = _landing(place, self.route, self.long)
            self.climb = max(0.34, min(1.1, steep))
        self._keep_in_sight(ends[0])
        self.corner = self._corner_eye()
        self.side = self._stop_side()

    def _keep_in_sight(self, until: float) -> None:
        """Raise the camera wherever a house would stand between it and the traveller."""
        import numpy as np

        from .place_scene import _hides

        n = len(self.eye_height)
        wanted = self.eye_height.copy()
        mids = np.array([b.centre for b in self.place.buildings]) if self.place.buildings else np.zeros((0, 2))
        for t in np.arange(0, until + 0.5, 0.4):
            s = self.first + self.speed * float(t)
            i = int(max(0, min(n - 1, s - self.back)))
            p, z = self._along(self.track, s), self._along(self.height, s) + self.tall * 0.5
            eye = np.array([*self.route.points[i], wanted[i]])
            close = np.nonzero(np.hypot(*(mids - (p + eye[:2]) / 2).T) < self.back)[0] if len(mids) else []
            for _try in range(6):
                if not any(_hides(self.place.buildings[k], eye, [(p[0], p[1], z)]) for k in close):
                    break
                eye[2] += 5.0
            wanted[i] = max(wanted[i], eye[2])
        raised = _soften(_highest_near(wanted, 9), 8.0)
        self.eye_height = np.maximum(self.eye_height, raised)

    def _along(self, values, s: float):
        import numpy as np

        i = np.arange(len(values))
        return np.array([np.interp(s, i, values[:, k]) for k in range(2)]) if values.ndim == 2 else float(np.interp(s, i, values))

    def scene(self, t: float) -> tuple:
        for name, a, b in self.scenes:
            if t < b:
                return name, a, b
        return self.scenes[-1]

    def pose(self, t: float, scene: str) -> tuple:
        """(x, y, z, heading, nose up, roll) at ``t``; ``scene`` keeps a trail on its own scene."""
        if scene in ("chase", "corner"):
            s = self.first + self.speed * t
            p = self._along(self.track, s)
            a, b = self._along(self.track, s - 6), self._along(self.track, s + 6)
            c = self._along(self.track, s + 18)
            heading = math.atan2(*(b - a)[::-1])
            later = math.atan2(*(c - b)[::-1]) if (c != b).any() else heading
            bend = (later - heading + math.pi) % (2 * math.pi) - math.pi
            rise = self._along(self.height, s + 5) - self._along(self.height, s - 5)
            z = self._along(self.height, s)
            if self.way == "air":
                z += 0.35 * math.sin(1.9 * t)
            roll = -max(-0.42, min(0.42, bend * 1.1)) if self.way == "air" else 0.0
            return float(p[0]), float(p[1]), z, heading, math.atan2(rise, 10.0), roll
        x, y, z, heading = self.stop
        _name, a, b = next(row for row in self.scenes if row[0] == scene)
        if scene == "stop":
            u = max(0.0, 1 - (t - a) / 1.6)            # the last metres down
            lift = 0.0 if self.way == "street" else 2.6 * u * u
            back = 5.0 * u * u
            return x - back * math.cos(heading), y - back * math.sin(heading), z + lift, heading, 0.10 * u, 0.0
        u = max(0.0, t - a)
        gone = 0.6 * u + (2.7 if self.way != "street" else 1.1) * u * u
        rise = self.climb * gone * min(1.0, (0.35 + u) / 1.2)
        nose = min(0.6, 0.9 * math.atan(self.climb)) * min(1.0, u / 1.0)
        return x + gone * math.cos(heading), y + gone * math.sin(heading), z + rise, heading, nose, 0.0

    def _clear_eye(self, x: float, y: float, z: float, over: float = 2.5) -> float:
        roof = roofs_near(self.place.buildings, [(x, y)], 3.0)[0]
        return max(z, roof + over) if roof else z

    def _corner_eye(self) -> tuple:
        """Beside the way, a little ahead: the traveller comes up and passes."""
        import numpy as np

        _name, a, b = self.scenes[1]
        moments = np.linspace(a + 0.05, b - 0.3, 6)
        where = [self.pose(float(m), "corner")[:3] for m in moments]
        rows = []
        for share in (0.66, 0.5, 0.82, 1.0):
            s = min(len(self.track) - 6, self.first + self.speed * (a + share * (b - a)))
            at, step = self._along(self.track, s), self._along(self.track, s + 4) - self._along(self.track, s - 4)
            side = np.array([-step[1], step[0]]) / max(1e-6, math.hypot(*step))
            z = self._along(self.height, s)
            if self.way == "street":                      # in the street itself, seen coming
                spots = [(*(at + side * off), self.tall * 0.62) for off in (2.6, -2.6, 5.0, -5.0)] if share == 1.0 else []
            else:
                off = 5.5 + 0.55 * self.long
                spots = [(*(at + side * sign * off), max(2.2, z - 1.5 if self.way == "air" else z + 1.6)) for sign in (1, -1)]
            for x, y, low in spots:
                eye = (float(x), float(y), self._clear_eye(x, y, low))
                hidden = self._hidden(eye, [(p, q, r + self.tall * 0.5) for p, q, r in where])
                near = min(math.dist(eye, w) for w in where)
                rows.append((hidden + 0.06 * max(0.0, eye[2] - low) + max(0.0, 4.0 - near) + abs(share - 0.66), eye))
        return min(rows)[1]

    def _hidden(self, eye: tuple, spots: list) -> int:
        """How many of the spots a house stands in front of, as seen from ``eye``."""
        import numpy as np

        from .place_scene import _hides

        if not self.place.buildings:
            return 0
        eye, far = np.array(eye, float), max(math.hypot(s[0] - eye[0], s[1] - eye[1]) for s in spots)
        close = [b for b in self.place.buildings
                 if b.box[0] - far < eye[0] < b.box[2] + far and b.box[1] - far < eye[1] < b.box[3] + far]
        return sum(any(_hides(b, eye, [spot]) for b in close) for spot in spots)

    def _stop_side(self) -> float:
        """The side of the stop with the freest view, as an angle from the heading: nothing
        between the camera and the team, there or on its way out, and the camera not above a
        roof if it can be helped."""
        x, y, z, heading = self.stop
        half, up = self.long * 0.42, z + self.tall * 0.5
        team = [(x + k * half * math.cos(heading), y + k * half * math.sin(heading), up) for k in (-1, 0, 1)]
        _name, a, b = self.scenes[3]
        leaving = [self.pose(a + share * (b - a), "farewell")[:3] for share in (0.35, 0.6, 0.8, 1.0)]
        rows = []
        for size in (0.95, 1.35, 0.6, 1.8, 0.32, 0.18):
            for turn in (size, -size):
                hidden = over = 0.0
                for part, grow in ((-0.11, 1.16), (0.11, 0.9), (0.11, 1.2)):
                    eye = self._stop_eye(turn + math.copysign(1, turn) * part, grow)
                    hidden += self._hidden(eye, team)
                    over = max(over, eye[2] - z - self.tall)
                lost = self._hidden(eye, leaving)
                rows.append((2.0 * min(hidden, 6) + 0.8 * lost + 0.25 * over + abs(size - 0.95), turn))
        return min(rows)[1]

    def _reach(self) -> float:
        return 6.0 + 1.05 * self.long

    def _stop_eye(self, turn: float, grow: float) -> tuple:
        x, y, z, heading = self.stop
        near = self._reach() * grow
        ex, ey = x + near * math.cos(heading + turn), y + near * math.sin(heading + turn)
        return ex, ey, self._clear_eye(ex, ey, z + self.tall * 0.75 + 0.6)

    def view(self, t: float):
        """The camera at ``t``."""
        from .place_scene import View

        scene, a, b = self.scene(t)
        u = (t - a) / max(1e-6, b - a)
        x, y, z, heading, _nose, _roll = self.pose(t, scene)
        middle = z + self.tall * 0.45
        if scene == "chase":
            s = self.first + self.speed * t
            behind = self.back * (1.0 + 0.55 * max(0.0, 1 - t / 2.6) ** 2)
            p, eye_z = self._along(self.route.points, s - behind), self._along(self.eye_height, s - behind)
            eye_z += 12.0 * max(0.0, 1 - t / 2.6) ** 2
            q = self._along(self.track, s + self.long * 0.35)
            return View((float(p[0]), float(p[1]), eye_z), (float(q[0]), float(q[1]), middle + 0.10 * self.back), SKY)
        if scene == "corner":
            ex, ey, ez = self.corner
            return View((ex, ey, ez), (x, y, middle), SKY)
        x, y, z, heading = self.stop
        turn = self.side + (0.22 if self.side > 0 else -0.22) * (u - 0.5) * (1 if scene == "stop" else 0) + (0.11 if self.side > 0 else -0.11) * (scene != "stop")
        ex, ey, ez = self._stop_eye(turn, 1.16 - 0.26 * _ease(min(1.0, u / OPENED)) if scene == "stop" else 0.90 + 0.30 * _ease(u * 2))
        front = 0.22 * self.long * (_ease(min(1.0, u / OPENED)) if scene == "stop" else 1.0)
        aim = (x + front * math.cos(heading), y + front * math.sin(heading), z + self.tall * 0.48)
        if scene == "farewell":
            gx, gy, gz, *_rest = self.pose(t, scene)
            k = _ease((t - a) / 0.7)
            aim = tuple(p + (q - p) * k for p, q in zip(aim, (gx, gy, gz + self.tall * 0.3)))
            ez += 5.0 * _ease(u) if self.way == "street" else 0.0
        return View((ex, ey, ez), aim, SKY)

    def opened(self, t: float) -> bool:
        """Whether the last present has been opened."""
        name, a, b = self.scene(t)
        return name == "farewell" or (name == "stop" and t - a >= OPENED * (b - a))


def _ease(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


# ---------------- light in the picture ----------------
@lru_cache(maxsize=128)
def _glow(size: int):
    import numpy as np

    d = np.hypot(*np.mgrid[-1:1:complex(0, size), -1:1:complex(0, size)])
    return np.clip(1 - d, 0, 1) ** 2.4


def add_light(img, x: float, y: float, radius: float, colour, strength: float) -> None:
    """Add a soft light to the picture, as light adds up on film."""
    import numpy as np
    from PIL import Image

    size = max(3, int(radius * 2))
    left, top = int(x - size / 2), int(y - size / 2)
    x0, y0, x1, y1 = max(0, left), max(0, top), min(img.width, left + size), min(img.height, top + size)
    if x1 <= x0 or y1 <= y0 or strength <= 0:
        return
    spot = _glow(size)[y0 - top:y1 - top, x0 - left:x1 - left, None] * strength
    under = np.asarray(img.crop((x0, y0, x1, y1)).convert("RGB"), np.float32)
    lit = under + (255 - under) * spot * np.asarray(colour, np.float32) / 255
    img.paste(Image.fromarray(lit.clip(0, 255).astype(np.uint8)), (x0, y0))


def star_dust(img, lens, spots: list, scale: float) -> None:
    """Glints at (x, y, z, size in metres, strength)."""
    from PIL import ImageDraw

    d = ImageDraw.Draw(img, "RGBA")
    for x, y, z, size, strength in spots:
        seen = lens.spot(x, y, z, 1.5)
        if seen is None:
            continue
        px, py, far = seen
        r = min(9 * scale, max(0.8 * scale, lens.f * size / far))
        if not (-r < px < img.width + r and -r < py < img.height + r):
            continue
        a = int(255 * min(1.0, strength))
        if r > 1.6 * scale:
            w = r * 0.22
            for p in ([(px, py - r), (px + w, py), (px, py + r), (px - w, py)], [(px - r, py), (px, py - w), (px + r, py), (px, py + w)]):
                d.polygon(p, fill=(255, 244, 214, a))
        else:
            d.ellipse([px - r * 0.6, py - r * 0.6, px + r * 0.6, py + r * 0.6], fill=(*DUST, a))


def wind_of(weather: dict) -> tuple:
    """Where the air goes, in metres a second east and north."""
    speed = min(14.0, (weather.get("wind_kmh") or 0) / 3.6)
    to = math.radians((weather.get("wind_dir_deg") or 0) + 180)
    return speed * math.sin(to), speed * math.cos(to)


class Figure:
    """The team at one moment, for ``place_scene.draw`` to paint between the houses."""

    def __init__(self, flight: Flight, t: float, wind: tuple, light=sleigh.MOONLIGHT, ink: float = 1.0):
        self.flight, self.t, self.wind, self.light, self.ink = flight, t, wind, light, ink
        scene, a, b = flight.scene(t)
        self.scene, self.start = scene, a
        x, y, z, heading, nose, roll = flight.pose(t, scene)
        still = scene == "stop"
        stride = None if still and t - a > 1.6 else (t * STRIDES_S[flight.way]) % 1.0
        arms = 1.0 if (scene == "stop" and t - a > OPENED * (b - a) + 1.0) or scene == "farewell" else 0.0
        look = dict(flight.look, unpacked=True) if flight.opened(t) else flight.look
        self.mesh = sleigh.moved(sleigh.build(flight.team, look, stride, 1.0, arms), (x, y, z), turn=heading, pitch=nose, roll=roll)
        half = flight.long * 0.42
        up = z + flight.tall * 0.4
        self.at = [(x + k * half * math.cos(heading), y + k * half * math.sin(heading), up) for k in (-1, 0, 1)]
        self.lamps = sleigh.lamps(self.mesh)
        self.opened_at = None
        if scene == "stop" and flight.opened(t):
            self.opened_at = t - (a + OPENED * (b - a))

    def _dust(self) -> list:
        """The trail: every glint left the runners at some moment and drifts with the wind."""
        out, f = [], self.flight
        rate, life = 34, 2.3
        last = int(self.t * rate)
        for k in range(last - int(life * rate), last + 1):
            born = k / rate
            age = self.t - born
            if age < 0.02 or born < self.start - (3.0 if self.scene == "chase" else 0):
                continue
            if self.scene == "stop" and born > self.start + 1.6:
                continue
            rng = random.Random(k)  # noqa: S311 -- drawing, not security
            x, y, z, heading, *_ = f.pose(born, self.scene)
            back = -f.long * rng.uniform(0.30, 0.52)
            side, up = rng.gauss(0, 0.45), rng.uniform(0.0, 0.7)
            out.append((x + back * math.cos(heading) - side * math.sin(heading) + self.wind[0] * age * 0.35,
                        y + back * math.sin(heading) + side * math.cos(heading) + self.wind[1] * age * 0.35,
                        z + up - 0.35 * age, rng.uniform(0.05, 0.13), (1 - age / life) * rng.uniform(0.45, 1.0) * (0.7 + 0.3 * math.sin(age * 9 + k))))
        if self.opened_at is not None and self.opened_at < 1.8:       # the present opens
            at = self.mesh.points[self.mesh.points[:, 2] > self.at[1][2]].max(axis=0)
            x, y = self.at[2][0], self.at[2][1]
            for k in range(70):
                rng = random.Random(9000 + k)  # noqa: S311 -- drawing
                a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.3, 1.0) * (0.4 + 1.9 * _ease(self.opened_at / 1.2))
                out.append((x + r * math.cos(a), y + r * math.sin(a), min(at[2], self.at[2][2] + 0.6) + rng.uniform(-0.6, 1.4) * self.opened_at,
                            rng.uniform(0.06, 0.15), (1 - self.opened_at / 1.8) * rng.uniform(0.5, 1.0)))
        return out

    def paint(self, img, lens) -> None:
        """Dust, figure and lantern light, onto ``img``."""
        scale = img.height / 960
        dust = self._dust()
        far = lambda s: math.dist(s[:3], lens.eye)  # noqa: E731
        here = math.dist(self.at[1], lens.eye)
        star_dust(img, lens, [s for s in dust if far(s) >= here], scale)
        for lamp in self.lamps[:1]:
            seen = lens.spot(*lamp, 0.5)
            if seen:
                add_light(img, seen[0], seen[1], min(260 * scale, lens.f * 2.6 / seen[2]), (255, 196, 104), 0.42 * (self.light.lantern or 0.25))
        made = sleigh.paint(self.mesh, lens.eye, lens.basis, lens.f, (lens.cx, lens.cy), img.size, self.light,
                            lamp=self.lamps[0] if self.lamps else None, fine=2.0 if img.height <= 1000 else 1.4, ink=self.ink)
        if made:
            img.paste(made[0], made[1:], made[0])
        for lamp in self.lamps[:12]:
            seen = lens.spot(*lamp, 0.5)
            if seen:
                add_light(img, seen[0], seen[1], min(70 * scale, max(3 * scale, lens.f * 0.42 / seen[2])), (255, 222, 150), 0.55)
        star_dust(img, lens, [s for s in dust if far(s) < here], scale)


# ---------------- the film ----------------
def painter(job: dict):
    """Draws picture ``i`` of a flight (see ``dmm.day.painter``)."""
    from . import day, place_scene
    from .hud import _font

    size, fps, held, santa = tuple(job["size"]), job["fps"], job["held"], job["santa"]
    place = day.town(float(job["loc"]["lat"]), float(job["loc"]["lon"])) if job.get("worked_out") else None
    wind = wind_of(santa["weather"])
    if place is None:
        return _sea_painter(job, wind)
    flight = Flight(place, santa["team"], santa["look"], santa["way"], job["seconds"], job.get("reveal"),
                    worked_out=job.get("worked_out"))
    font, fine = _font(max(12, int(size[1] * 0.026))), 1.5 if size[1] > 700 else 2.0

    def picture(i: int):
        t = i * held / fps
        view = flight.view(t)
        img = place_scene.draw(flight.place, view, santa["weather"], santa["at"], size, seed=3, phase=t, supersample=fine,
                               figure=Figure(flight, t, wind, light_at(job)), drift=0.02 * t)
        if flight.scene(t)[0] == "chase":
            place_scene.name_sights(img, place, view, place_scene.sights_in(place, view, size, font), font)
        return img

    return picture


def light_at(job: dict):
    from .sun import sun_position

    return sleigh.MOONLIGHT if sun_position(job["loc"]["lat"], job["loc"]["lon"], job["santa"]["at"])[0] < -2 else sleigh.DAYLIGHT


def _sea_turn(seconds: float, reveal: float | None) -> float:
    """When the second pass in front of the sky begins: early enough that the traveller is in
    the middle of the picture, for the postcard, before the credits come up."""
    first = 0.35 * seconds
    return min(max(reveal or 0.45 * seconds, first), max(first, min(0.6 * seconds, seconds - CREDITS_S - 5.0)))


def _sea_painter(job: dict, wind: tuple):
    """Where there is no map: two passes in front of the sky, far and then close, the second
    with the last present opened."""
    from . import synthetic_still, visitor
    from .sun import sun_position

    size, santa, loc, seconds = tuple(job["size"]), job["santa"], job["loc"], job["seconds"]
    weather, H = santa["weather"], size[1]
    alt = sun_position(loc["lat"], loc["lon"], santa["at"])[0]
    key, light = synthetic_still._sky_key(alt > -6, weather.get("cloud_pct"), weather.get("condition") or "", -6 < alt < 7), light_at(job)
    turn = _sea_turn(seconds, job.get("reveal"))
    ground = santa["way"] == "street"                 # who does not fly stays on the ground
    first = visitor.Crossing(santa, size, turn, 0.11 * H, lambda u: H * (0.60 if ground else 0.30 + 0.05 * math.sin(6 * u)))
    then = visitor.Crossing(santa, size, seconds - turn, 0.27 * H, lambda u: H * (0.62 if ground else 0.42 - 0.12 * u), 1.2, -0.2)
    then.unpacked = True

    def picture(i: int):
        t = i * job["held"] / job["fps"]
        img = synthetic_still.scene(weather, key, loc["lat"], loc["lon"], santa["at"], size, seed=3, marine=job.get("marine"),
                                    drift=0.01 * t, phase=t, setting=geo.setting_of(loc)).convert("RGB")
        now, moment = (first, t) if t < turn else (then, t - turn)
        now.paint(img, moment, wind, light, ink=1.0)
        return img

    return picture


def render_flight(bundle: dict, now: float, seconds: float, size: tuple, fps: float, reveal: float | None) -> tuple[dict, list]:
    """The clip that ends a report in Santa mode, and the credits it owes. ``reveal`` is the
    second of the clip at which the voice comes to the last present. Where the
    story was told without a map, the flight is in front of a plain sky."""
    import time

    from . import day, drawing, globe, paths
    from .contracts import SANTA_LABEL, SANTA_SKY_LABEL

    started, loc, santa, run_id = time.perf_counter(), bundle["location"], bundle["santa"], bundle.get("run_id", "")
    seconds, held = max(SHORTEST_S, seconds), globe._held(fps)
    place = day.town(loc["lat"], loc["lon"]) if santa.get("mapped") else None
    turn, ready = _sea_turn(seconds, reveal), None
    stop = turn + 0.5 * (seconds - turn)             # without a map: the middle of the second pass
    if place:                                        # asks for the roofs once, so the helpers find them kept
        flight = Flight(place, santa["team"], santa["look"], santa["way"], seconds, reveal, ask=True, sights=santa.get("sights") or ())
        _name, a, b = flight.scenes[2]
        stop = a + 0.75 * (b - a)
        ready = flight.worked_out()
    out = paths.sub_dir("clips", run_id) / "santa.mp4" if run_id else paths.sub_dir("clips") / "santa.mp4"
    job = {"kind": "flight", "loc": dict(loc), "santa": {k: santa[k] for k in ("team", "look", "way", "weather", "at")},
           "seconds": seconds, "reveal": reveal, "worked_out": ready, "held": held, "fps": fps, "size": list(size), "count": math.ceil(seconds * fps / held),
           "marine": ((bundle.get("lanes") or {}).get("marine") or {}).get("data")}
    frames = globe._write_clip(drawing.pictures(job), size, fps, held, out)
    clip = globe._clip("santa", out, frames, fps, started, SANTA_LABEL if place else SANTA_SKY_LABEL)
    clip["film"] = {"times": [santa["at"] + k for k in range(math.ceil(frames / round(fps)))], "show": round(fps), "clock": "minute"}
    clip["credits_s"] = CREDITS_S
    clip["postcard_s"] = round(min(stop, seconds - 1), 2)
    return clip, place.credits if place else []
