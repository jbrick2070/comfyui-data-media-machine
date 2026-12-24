"""The real place, drawn as vector art from open map data.

Building footprints, roads, water and parks come from OpenStreetMap; the
mountains on the horizon from elevation tiles; the light from the sun's real
position; clouds, rain, snow, fog and wind lean from the weather lane.

What is mapped and what is guessed stays visible: a building whose height is
in the map gets solid edges, one with no height on record is drawn at the
map's default height with dashed edges.
"""
from __future__ import annotations

import math
import re
import random
from dataclasses import dataclass, field
from functools import cached_property

from . import maptiles, synthetic_still
from .maptiles import DEFAULT_HEIGHT_M, MapUnavailable

LAYERS = ("building", "transportation", "water", "landcover", "landuse", "park", "poi")
#: Map classes worth a name on screen, best first. Shops, clinics, schools and
#: bus stops are left out on purpose.
LANDMARKS = ("castle", "museum", "monument", "stadium", "theatre", "town_hall", "railway", "harbor", "library",
             "college", "zoo", "aquarium", "place_of_worship", "park", "attraction")
#: Kinds inside those classes that are not sights: book shops, offices, look-outs, stops, all that lies underground.
NOT_SIGHTS = ("books", "public_building", "community_centre", "viewpoint", "subway", "subway_entrance", "tram_stop", "halt")
#: A station is often named like its town or street; these words tell that it is one.
_STATION = re.compile(r"station|depot|terminal|bahnhof|gare\b|nádraží|banegård|stazione|estaci|estação|train", re.I)
#: A sight that the map names in this many languages is one that people know.
FAMOUS_FROM = 5
#: So many named sights are kept, the best first.
SIGHTS = 24
LEG_S = 9.0
VIEW_RADIUS_M = 1500.0
MAX_BUILDINGS = 5000
ROAD_WIDTH_M = {"motorway": 16, "trunk": 14, "primary": 12, "secondary": 10, "tertiary": 8, "minor": 6,
                "service": 4, "rail": 4}
GROUND = {"grass": (92, 128, 78), "wood": (58, 98, 62), "forest": (58, 98, 62), "farmland": (142, 140, 88),
          "sand": (206, 184, 134), "ice": (226, 236, 242), "wetland": (84, 116, 98), "rock": (128, 122, 114),
          "park": (88, 132, 80), "cemetery": (92, 122, 84), "residential": (124, 118, 108)}
BASE_GROUND = (116, 112, 104)
WATER = (58, 104, 140)
#: At night everything is drawn darker and bluer; these come out as pale snow in the moonlight.
SNOW, SNOW_AT_NIGHT = (236, 240, 246), (400, 370, 300)
HAZE_M, HAZE_MAX = 11000.0, 0.55
WALLS = ((196, 184, 166), (176, 164, 150), (206, 198, 186), (168, 152, 136), (186, 176, 168))


@dataclass
class Building:
    xy: object                # numpy (n, 2) metres east, north; open ring
    height: float
    base: float
    colour: tuple | None
    mapped_height: bool
    centre: tuple[float, float]
    # Known only where dmm.roofs asked for them:
    eaves: float | None = None       # where the walls end under a sloping roof
    roof: list = field(default_factory=list)      # its sides, (k, 3) metres each
    roof_colour: tuple | None = None

    @cached_property
    def box(self) -> tuple[float, float, float, float]:
        """West, south, east and north end."""
        return (*self.xy.min(axis=0).tolist(), *self.xy.max(axis=0).tolist())

    @property
    def walls(self) -> float:
        return self.height if self.eaves is None else self.eaves


@dataclass
class Place:
    lat: float
    lon: float
    buildings: list[Building] = field(default_factory=list)
    areas: list = field(default_factory=list)     # (colour, ring)
    water: list = field(default_factory=list)
    roads: list = field(default_factory=list)     # (width m, line)
    landmarks: list = field(default_factory=list)  # (name, east m, north m), best first
    elevation: object = None                      # maptiles.Elevation or None
    ground_m: float | None = None

    @property
    def credits(self) -> list[str]:
        return [maptiles.MAP_CREDIT] + ([maptiles.DEM_CREDIT] if self.elevation is not None else [])


def _rings(parts: list) -> tuple[list, object, object]:
    """(rings, twice their areas, their middles) of closed rings in metres, all in one go. North
    is up here and down in the tiles, so the outside of a shape has a negative area, a hole a positive one."""
    import numpy as np

    points = np.concatenate(parts)
    sizes = np.array([len(p) for p in parts])
    ends = np.cumsum(sizes)
    starts = ends - sizes
    x, y = points[:, 0], points[:, 1]
    cross = np.zeros(len(points))
    cross[:-1] = x[:-1] * y[1:] - x[1:] * y[:-1]
    cross[ends - 1] = 0                                      # from one ring to the next is no side
    open_points = points.copy()
    open_points[ends - 1] = 0                                # the last point repeats the first
    middles = np.add.reduceat(open_points, starts) / (sizes - 1)[:, None]
    return np.split(points, ends[:-1]), np.add.reduceat(cross, starts), middles


def _hex(value) -> tuple | None:
    text = str(value or "").lstrip("#")
    if len(text) == 3:
        text = "".join(c * 2 for c in text)
    try:
        return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4)) if len(text) == 6 else None
    except ValueError:
        return None


def _printable(name: str) -> bool:
    """Latin, Greek and Cyrillic: what the bundled font can draw."""
    return all(ord(c) < 0x530 or 0x1E00 <= ord(c) < 0x2050 for c in name)


def _landmarks(features, metres) -> list[tuple[str, float, float]]:
    """Named sights within reach, spread out, in letters the overlay font has."""
    rows = []
    for kind, props, parts in features:
        name = " ".join(str(props.get("name:latin") or props.get("name") or "").split())
        cls = str(props.get("class"))
        if name and props.get("subclass") == "station" and not _STATION.search(name):
            name += " station"
        if kind != 1 or cls not in LANDMARKS or not 3 <= len(name) <= 38 or not _printable(name):
            continue
        if props.get("subclass") in NOT_SIGHTS:
            continue
        x, y = metres(parts[0])[0]
        dist = math.hypot(x, y)
        if dist < 1100:
            # one class step is worth 60 m, so a near library beats a far museum; a famous sight beats
            # both, and each language that has a name for it is worth 30 m
            languages = sum(key.startswith("name:") and key not in ("name:latin", "name:nonlatin") for key in props)
            worth = -30 * min(languages, 40) if languages >= FAMOUS_FROM else LANDMARKS.index(cls) * 60
            rows.append((worth + dist, name, float(x), float(y)))
    out: list[tuple[str, float, float]] = []
    for _score, name, x, y in sorted(rows):
        if all(name != n and math.hypot(x - u, y - v) > 130 for n, u, v in out):
            out.append((name, x, y))
        if len(out) == SIGHTS:
            break
    return out


def load(lat: float, lon: float) -> Place:
    """Fetch and prepare the map around a point. Raises MapUnavailable when
    there is nothing on the ground to draw (open sea, no coverage)."""
    import numpy as np

    feats = maptiles.features_near(lat, lon, 14, LAYERS, span=3 if abs(lat) > 45 else 2)
    kx, ky = 111320.0 * math.cos(math.radians(lat)), 110540.0

    def metres(part):
        return np.column_stack([((part[:, 0] - lon + 540) % 360 - 180) * kx, (part[:, 1] - lat) * ky])

    def outsides(rows):
        """(properties, ring, middle) of every closed shape among polygon features, holes left out."""
        found = [(props, metres(p)) for kind, props, parts in rows if kind == 3 for p in parts if len(p) > 3]
        if not found:
            return []
        rings, areas, middles = _rings([ring for _props, ring in found])
        return [(props, ring, middle) for (props, _), ring, area, middle in zip(found, rings, areas, middles.tolist()) if area < 0]

    place = Place(lat, lon)
    for props, ring, middle in outsides(feats["building"]):
        if math.hypot(*middle) <= VIEW_RADIUS_M:
            h = float(props.get("render_height") or DEFAULT_HEIGHT_M)
            place.buildings.append(Building(ring[:-1], h, float(props.get("render_min_height") or 0), _hex(props.get("colour")),
                                            h != DEFAULT_HEIGHT_M, tuple(middle)))
    # Tall first, then near: the skyline survives the cap in a dense city.
    place.buildings.sort(key=lambda b: (b.height < 25, math.hypot(*b.centre)))
    del place.buildings[MAX_BUILDINGS:]
    for name in ("landcover", "landuse", "park"):
        for props, ring, _middle in outsides(feats[name]):
            colour = GROUND.get("park" if name == "park" else str(props.get("class")))
            if colour:
                place.areas.append((colour, ring))
    place.water = [ring for props, ring, _middle in outsides(feats["water"]) if props.get("brunnel") != "tunnel"]
    for kind, props, parts in feats["transportation"]:
        width = ROAD_WIDTH_M.get(str(props.get("class")))
        if kind == 2 and width and props.get("brunnel") != "tunnel":
            place.roads += [(width, metres(p)) for p in parts if len(p) > 1]
    place.landmarks = _landmarks(feats["poi"], metres)
    if not place.buildings and len(place.roads) < 3:
        raise MapUnavailable("the map has no buildings or roads here")
    try:
        place.elevation = maptiles.Elevation(lat, lon)
        place.ground_m = float(place.elevation.at(lat, lon))
    except MapUnavailable:
        pass
    return place


# ---------------- camera ----------------
@dataclass
class View:
    """Where the drawing is seen from: metres east/north/up of the place."""
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    sky: float = 0.27       # at least this share of the picture lies above the horizon


def _anchor(place: Place, rank: int = 0) -> tuple[float, float, float]:
    """A tall mapped building near the middle to look at, else the middle."""
    near = sorted((b for b in place.buildings if b.mapped_height and math.hypot(*b.centre) < 700),
                  key=lambda b: -b.height)
    picked: list[Building] = []
    for b in near:
        if all(math.dist(b.centre, p.centre) > 150 for p in picked):
            picked.append(b)
        if len(picked) > rank:
            return (*b.centre, b.height * 0.45)
    return (0.0, 0.0, 5.0)


def view_for(place: Place, role: str, index: int = 0, turn: float = 0.0) -> View:
    """Where a shot looks from; ``turn`` degrees further around the place."""
    ax, ay, az = _anchor(place, index)
    dist, eye_h = {"wide": (1050.0, 380.0), "street": (430.0, 95.0), "detail": (300.0, 60.0)}.get(role, (430.0, 95.0))
    dist += az * 1.6
    bearing = math.radians(205 + 70 * index + turn)
    return View((ax + dist * math.sin(bearing), ay + dist * math.cos(bearing), eye_h + az * 0.7), (ax, ay, az))


def orbit(place: Place, t: float) -> View:
    """A slow quarter turn around the place, t from 0 to 1."""
    ax, ay, az = _anchor(place)
    bearing = math.radians(200 + 100 * t)
    dist, eye_h = 950 - 330 * t + az, 420 - 190 * t + az * 0.7
    return View((ax + dist * math.sin(bearing), ay + dist * math.cos(bearing), eye_h), (ax, ay, az))


def _top(place: Place, x: float, y: float) -> float:
    """Height of the tallest building within 45 m of a spot."""
    return max((b.height for b in place.buildings if math.hypot(b.centre[0] - x, b.centre[1] - y) < 45), default=0.0)


def tour(place: Place, seconds: float) -> list:
    """Views for a flyover: functions of t (0 to 1), about LEG_S seconds each.
    The first turns around the middle; the rest circle one sight each, or one
    tall building where the map names no sights."""
    legs = [lambda t: orbit(place, t)]
    spots = [(x, y, _top(place, x, y) * 0.5) for _, x, y in place.landmarks]
    known = {(0.0, 0.0, 5.0), _anchor(place)}
    for rank in range(1, 6):
        a = _anchor(place, rank)
        if a not in known:
            known.add(a)
            spots.append(a)
    for k, (x, y, z) in enumerate(spots[:max(1, round(seconds / LEG_S)) - 1]):
        side = -1 if k % 2 == 0 else 1

        def leg(t, x=x, y=y, z=z, side=side, k=k):
            bearing = math.radians(130 + 95 * k + side * 55 * t)
            dist = 520 - 110 * t + z * 1.6
            return View((x + dist * math.sin(bearing), y + dist * math.cos(bearing), 210 - 45 * t + z), (x, y, z))

        legs.append(leg)
    return legs


class _Lens:
    """The camera of a view on a W x H picture. It slides the picture (a shift
    lens) so there is always sky for the weather."""

    def __init__(self, view: View, W: int, H: int):
        import numpy as np

        self.eye, tgt = np.array(view.eye, float), np.array(view.target, float)
        self.fwd = (tgt - self.eye) / np.linalg.norm(tgt - self.eye)
        right = np.array([self.fwd[1], -self.fwd[0], 0.0])
        right /= np.linalg.norm(right)
        self.basis = np.stack([right, np.cross(right, self.fwd), self.fwd])
        self.f = W * 0.82
        slope = self.f * self.fwd[2] / math.hypot(self.fwd[0], self.fwd[1])
        self.horizon = max(H * view.sky, H * 0.5 + slope)
        self.cx, self.cy = W / 2, self.horizon - slope

    def spot(self, x: float, y: float, z: float, near: float = 30.0) -> tuple[float, float, float] | None:
        """Pixel and distance of a point, or None behind the camera or closer than ``near``."""
        c = self.basis @ (x - self.eye[0], y - self.eye[1], z - self.eye[2])
        if c[2] < near:
            return None
        return self.cx + self.f * c[0] / c[2], self.cy - self.f * c[1] / c[2], float(c[2])


def _placed(place: Place, view: View, size: tuple[int, int], font, names: set[str] | None = None) -> list[tuple]:
    """(name, x, y of the text, y of the sight, box) that fit clear of the overlay."""
    W, H = size
    lens = _Lens(view, W, H)
    out: list[tuple] = []
    for name, x, y in place.landmarks:
        if names is not None and name not in names:
            continue
        roof = _top(place, x, y)
        low, high = lens.spot(x, y, roof), lens.spot(x, y, roof + 45)
        if low is None or high is None or low[2] > 1600:
            continue
        half = font.getlength(name) / 2 + H * 0.012
        box = (high[0] - half, high[1] - H * 0.045, high[0] + half, high[1])
        if box[0] < 0 or box[2] > W or box[1] < H * 0.24 or low[1] > H * 0.84:
            continue
        if all(box[2] < o[4][0] or box[0] > o[4][2] or box[3] < o[4][1] or box[1] > o[4][3] for o in out):
            out.append((name, high[0], high[1], low[1], box))
    return out


def sights_in(place: Place, view: View, size: tuple[int, int], font) -> set[str]:
    """Which names a view has room for. Chosen once per leg, so none flicker."""
    return {row[0] for row in _placed(place, view, size, font)[:5]}


def name_sights(img, place: Place, view: View, names: set[str], font) -> None:
    """Write the names of ``names`` over the picture, each on a thin pole."""
    from PIL import ImageDraw

    d = ImageDraw.Draw(img, "RGBA")
    line = max(1, img.height // 480)
    for name, x, y, foot, box in _placed(place, view, img.size, font, names):
        d.line([(x, y), (x, foot)], fill=(255, 255, 255, 220), width=line)
        d.rectangle(box, fill=(12, 18, 28, 190))
        d.text((x, (box[1] + box[3]) / 2), name, font=font, fill=(240, 244, 248, 255), anchor="mm")


# ---------------- drawing ----------------
def _mix(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def _dashed(draw, p, q, fill, width, dash):
    length = math.dist(p, q)
    if length < 1 or length > 20000:
        return
    n = int(length // dash) + 1
    for i in range(0, n, 2):
        a, b = i / n, min(1.0, (i + 1) / n)
        draw.line([(p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a),
                   (p[0] + (q[0] - p[0]) * b, p[1] + (q[1] - p[1]) * b)], fill=fill, width=width)


def _hides(b: Building, eye, spots) -> bool:
    """Whether a building stands between the eye and any of the ``spots``."""
    import numpy as np

    a, e = b.xy, np.roll(b.xy, -1, axis=0)
    for spot in spots:
        run = np.asarray(spot[:2], float) - eye[:2]
        side = e - a
        cross = run[0] * side[:, 1] - run[1] * side[:, 0]
        safe = np.where(np.abs(cross) < 1e-9, 1e-9, cross)
        off = a - eye[:2]
        along = (off[:, 0] * side[:, 1] - off[:, 1] * side[:, 0]) / safe        # share of the way to the spot
        on = (off[:, 0] * run[1] - off[:, 1] * run[0]) / safe
        met = (np.abs(cross) > 1e-9) & (along > 0) & (along < 1) & (on >= 0) & (on <= 1)
        level = eye[2] + (spot[2] - eye[2]) * along[met]
        if (level < b.height).any() and (level > b.base).any():
            return True
    return False


def _slopes(d, b: Building, colour, eye, cam, project, shade, sun_dir, edge, line) -> None:
    """The sides of a sloping roof, the far ones first."""
    import numpy as np

    rows = []
    for face in b.roof:
        up = np.cross(face[1] - face[0], face[2] - face[0])
        long = float(np.linalg.norm(up))
        if long < 1e-6:
            continue
        up /= long
        middle = face.mean(axis=0)
        if float(up @ (eye - middle)) > 0:
            rows.append((-math.dist(middle, eye), up, face))
    for gap, up, face in sorted(rows, key=lambda row: row[0]):
        side = max(0.0, float(up[:2] @ sun_dir)) if sun_dir is not None else 0.5 + 0.5 * float(up[0])
        p = project(cam(face[:, :2], face[:, 2]))
        if p:
            d.polygon(p, fill=shade(colour, 0.66 + 0.22 * float(up[2]) + 0.16 * side, -gap))
            if -gap < 700:
                d.line([*p, p[0]], fill=edge, width=line)


def _close_building(d, b: Building, low, high, eye, cam, project, shade, night, white, snow, line, sun_dir) -> None:
    """A building beside the camera: every wall and window is cut where it passes the eye.
    ``low`` and ``high`` are its corners as the camera sees them."""
    import numpy as np

    if max(low[:, 2].max(), high[:, 2].max()) < 2:
        return
    ident = int(abs(b.centre[0] * 7.3) + abs(b.centre[1] * 13.7))
    wall = b.colour or WALLS[ident % len(WALLS)]
    if b.colour and sum(b.colour) < 120:
        wall = _mix(b.colour, (150, 150, 150), 0.4)
    nxt = np.roll(np.arange(len(b.xy)), -1)
    run = b.xy[nxt] - b.xy
    length = np.hypot(run[:, 0], run[:, 1])
    mids = b.xy + run / 2
    normals = np.column_stack([-run[:, 1], run[:, 0]]) / np.maximum(length, 1e-6)[:, None]
    gap = np.hypot(mids[:, 0] - eye[0], mids[:, 1] - eye[1])
    seen = np.nonzero(((normals * (eye[:2] - mids)).sum(axis=1) > 0) & (length > 0.3))[0]
    floors = max(1, int((b.walls - b.base) / 3.6))
    for i in seen[np.argsort(-gap[seen])]:
        j = nxt[i]
        lit = max(0.0, float(normals[i] @ sun_dir)) if sun_dir is not None else 0.35
        p = project(np.array([low[i], low[j], high[j], high[i]]))
        if not p:
            continue
        d.polygon(p, fill=shade(wall, 0.62 + 0.42 * lit, gap[i]))
        if b.walls - b.base < 2.5 or length[i] < 1.6:       # a chimney or a corner, not a room
            continue
        cols = max(1, min(60, int(length[i] / 4.5)))
        k, m = (v.ravel() for v in np.meshgrid(np.arange(min(floors, 60)), np.arange(cols), indexing="ij"))
        on = ((ident + i * 7919 + k * 104729 + m * 1299709) * 2654435761 >> 13) % 10 < 4
        u = np.stack([m + 0.28, m + 0.72, m + 0.72, m + 0.28], axis=1)[..., None] / cols
        v = np.stack([k + 0.28, k + 0.28, k + 0.78, k + 0.78], axis=1)[..., None] / floors
        bottom, top = low[i] + (low[j] - low[i]) * u, high[i] + (high[j] - high[i]) * u
        panes = bottom + (top - bottom) * v
        glass, dark = shade(_mix(wall, (70, 92, 116), 0.55), 0.8, gap[i]), shade(_mix(wall, (40, 48, 70), 0.7), 0.7, gap[i])
        frame = shade(_mix(wall, (255, 255, 255), 0.25), 0.8, gap[i])
        for lamp, q in zip(on, panes):
            if q[:, 2].min() < 2:
                continue
            p = project(q)
            if p:
                d.polygon(p, fill=((244, 208, 128) if lamp else dark) if night else glass)
                if q[:, 2].min() < 45:
                    d.line([*p, p[0]], fill=frame, width=line)
                    across = [((p[a][0] + p[c][0]) / 2, (p[a][1] + p[c][1]) / 2) for a, c in ((0, 1), (3, 2))]
                    d.line(across, fill=frame, width=line)
    roof = _mix(b.roof_colour or _mix(wall, (255, 255, 255), 0.18), snow, white)
    edge, close = shade(wall, 0.42, float(gap.min())), float(gap.min())
    if b.roof:
        _slopes(d, b, roof, eye, cam, project, shade, sun_dir, edge, line)
    elif eye[2] > b.height:
        p = project(high)
        if p:
            d.polygon(p, fill=shade(roof, 1.0, close))
        if b.height - b.base > 2.5:                     # a flat roof has a low wall around it
            middle = high.mean(axis=0)
            p = project(middle + (high - middle) * 0.94)
            if p:
                d.polygon(p, fill=shade(roof, 0.90, close))
                d.line([*p, p[0]], fill=shade(roof, 0.70, close), width=line)
    for i in seen:
        for a, c in ((high[i], high[nxt[i]]), (low[i], high[i]), (low[nxt[i]], high[nxt[i]])):
            if max(a[2], c[2]) < 2:
                continue
            if a[2] < 2:
                a = a + (c - a) * ((2 - a[2]) / (c[2] - a[2]))
            if c[2] < 2:
                c = c + (a - c) * ((2 - c[2]) / (a[2] - c[2]))
            p, q = project.point(a), project.point(c)
            if b.mapped_height:
                d.line([p, q], fill=edge, width=line)
            else:
                _dashed(d, p, q, edge, line, 5 * line)


def draw(place: Place, view: View, weather: dict, unix: float, size: tuple[int, int] = (1664, 960),
         seed: int = 0, phase: float = 0.0, supersample: float = 2.0, max_buildings: int = MAX_BUILDINGS,
         key: str | None = None, drift: float | None = None, figure=None):
    """One picture of the place. ``phase`` is seconds into an animation, ``key``
    asks for one kind of sky, ``drift`` moves the clouds (see synthetic_still).
    ``figure`` is someone among the houses (see dmm.flight): then the camera may
    stand in the street, so what is close to it is cut at the eye, not left out."""
    import numpy as np
    from PIL import Image, ImageDraw

    from .sun import sun_position

    alt, az = sun_position(place.lat, place.lon, unix)
    cond = (weather.get("condition") or "").lower()
    cloud = weather.get("cloud_pct") or 0
    key = key or synthetic_still._sky_key(alt > -6, cloud, cond, -6 < alt < 7 and cloud < 85)
    night = key == "night"
    light = 0.5 if night else 0.62 if key in ("dusk", "day_storm") else 0.82 if key == "day_cloudy" else 1.0
    top, hor = synthetic_still._SKIES[key]

    W, H = int(size[0] * supersample), int(size[1] * supersample)
    line = max(1, round(W / 1664))
    lens = _Lens(view, W, H)
    eye, fwd, basis, f, cx, cy, horizon = lens.eye, lens.fwd, lens.basis, lens.f, lens.cx, lens.cy, lens.horizon

    def cam(xy, z):
        pts = np.column_stack([xy, np.full(len(xy), z)]) if np.isscalar(z) else np.column_stack([xy, z])
        return (pts - eye) @ basis.T

    def screen(c):
        return np.column_stack([cx + f * c[:, 0] / c[:, 2], cy - f * c[:, 1] / c[:, 2]])

    def batch(rings, z):
        """Camera-space points of many rings with one matrix product."""
        if not rings:
            return []
        sizes = np.cumsum([len(q) for q in rings])[:-1]
        return np.split(cam(np.concatenate(rings), z), sizes)

    def ground_poly(c):
        """Clip a ground polygon (camera space) at the near plane, then project it."""
        if (c[:, 2] < 2).all():
            return None
        if (c[:, 2] < 2).any():
            out = []
            for a, b in zip(c, np.roll(c, -1, axis=0)):
                if a[2] >= 2:
                    out.append(a)
                if (a[2] >= 2) != (b[2] >= 2):
                    out.append(a + (b - a) * ((2 - a[2]) / (b[2] - a[2])))
            c = np.array(out)
        if len(c) < 3:
            return None
        s = np.clip(screen(c), -6 * W, 7 * W)
        if s[:, 0].max() < 0 or s[:, 0].min() > W or s[:, 1].max() < 0 or s[:, 1].min() > H:
            return None
        return [tuple(p) for p in s]

    ground_poly.point = lambda c: tuple(np.clip(screen(c[None]), -6 * W, 7 * W)[0])
    rng = random.Random(seed)  # noqa: S311 -- drawing, not security
    # sky
    rows = np.clip(np.arange(H) / max(1.0, horizon), 0, 1)[:, None]
    grad = (np.array(top) + (np.array(hor) - np.array(top)) * rows).astype(np.uint8)
    img = Image.fromarray(np.repeat(grad[:, None, :], W, axis=1), "RGB")
    d = ImageDraw.Draw(img)
    if night and cloud < 70 and figure is not None:      # stars that stay in the sky while the camera turns
        towards = np.random.default_rng(seed).normal(size=(1500, 3))
        towards = towards[towards[:, 2] > 0] @ basis.T
        towards = towards[towards[:, 2] > 0.05]
        for n_s, (x, y) in enumerate(zip(cx + f * towards[:, 0] / towards[:, 2], cy - f * towards[:, 1] / towards[:, 2])):
            if 0 <= x < W and 0 <= y < horizon:
                b = 90 + n_s * 37 % 130
                d.ellipse([x, y, x + line, y + line], fill=(b, b, min(255, b + 20)))
    elif night and cloud < 70:
        for _ in range(160):
            x, y, b = rng.randint(0, W), rng.randint(0, max(1, int(horizon))), rng.randint(90, 200)
            d.ellipse([x, y, x + line, y + line], fill=(b, b, min(255, b + 20)))
    if alt > -1 and cloud < 85:
        sv = basis @ np.array([math.sin(math.radians(az)) * math.cos(math.radians(alt)),
                               math.cos(math.radians(az)) * math.cos(math.radians(alt)), math.sin(math.radians(alt))])
        if sv[2] > 0.05:
            sx, sy, r = cx + f * sv[0] / sv[2], cy - f * sv[1] / sv[2], W * 0.018
            d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(255, 240, 200) if alt > 7 else (255, 196, 120))
    if horizon > 10:
        img = synthetic_still._clouds(img, weather, key, int(min(horizon, H)), rng, drift)
        d = ImageDraw.Draw(img)

    white, snow = synthetic_still.snow_cover(weather), SNOW_AT_NIGHT if night else SNOW

    def shade(colour, amount, dist):
        c = tuple(x * amount * light for x in colour)
        if night:
            c = (c[0] * 0.7, c[1] * 0.8, min(255, c[2] * 1.15 + 8))
        return _mix(c, hor, min(HAZE_MAX, max(0.0, dist - 250) / HAZE_M))

    # mountains and hills on the horizon, true to scale
    if place.elevation is not None:
        view_az = math.atan2(fwd[0], fwd[1])
        half = math.atan(W / 2 / f) * 1.15
        azs = np.linspace(view_az - half, view_az + half, 240)
        for near, far, haze in ((14000.0, 36000.0, 0.72), (2600.0, 14000.0, HAZE_MAX)):
            dist = np.geomspace(near, far, 70)[:, None]
            e, n = dist * np.sin(azs), dist * np.cos(azs)
            hgt = place.elevation.at(place.lat + n / 110540.0,
                                     place.lon + e / (111320.0 * math.cos(math.radians(place.lat))))
            rise = np.nan_to_num(hgt - (place.ground_m or 0.0), nan=-1e4) - dist ** 2 / (2 * 6371000 * 1.15)
            best = np.argmax((rise - eye[2]) / dist, axis=0)
            i = np.arange(len(azs))
            c = cam(np.column_stack([e[best, i], n[best, i]]), np.maximum(rise[best, i], -200.0))
            s = screen(c)
            pts = [(float(x), float(min(y, horizon + 2 * line))) for x, y in s]
            d.polygon([*pts, (pts[-1][0], horizon + 6 * line), (pts[0][0], horizon + 6 * line)],
                      fill=_mix(tuple(int(v * light) for v in _mix((92, 106, 104), (190, 198, 206), white)), hor, haze))
    # ground
    base = _mix(BASE_GROUND, tuple(0.94 * c for c in snow), white)
    first = max(0, int(horizon))
    if first < H:
        # Coarse grid of ground points: land or sea by elevation beyond the
        # mapped tiles, fading into the horizon colour with distance.
        step = max(4, W // 208)
        gy = np.arange(first, H + step, step, dtype=float)
        gx = np.arange(0, W + step, step, dtype=float)
        ry = np.maximum(gy + step / 2 - horizon, 0.5)
        rays = (np.stack(np.broadcast_arrays((gx[None, :] - cx) / f, ((cy - horizon) - ry)[:, None] / f,
                                             np.ones((len(gy), len(gx)))), axis=-1) @ basis)
        reach_m = np.minimum(eye[2] / np.maximum(1e-6, -rays[..., 2]), 60000.0)
        e, n = eye[0] + rays[..., 0] * reach_m, eye[1] + rays[..., 1] * reach_m
        sea = np.zeros(e.shape, bool)
        if place.elevation is not None:
            hgt = place.elevation.at(place.lat + n / 110540.0,
                                     place.lon + e / (111320.0 * math.cos(math.radians(place.lat))))
            sea = np.nan_to_num(hgt, nan=1.0) <= 0
            sea &= np.hypot(e, n) > 1200
        near_c = np.where(sea[..., None], np.array(_mix(shade(WATER, 1.0, 0), top, 0.25), float),
                          np.array(shade(base, 0.92, 0), float))
        haze_t = np.clip((reach_m - 250) / HAZE_M, 0, HAZE_MAX)[..., None]
        block = (near_c + (np.array(hor, float) - near_c) * haze_t).astype(np.uint8)
        ground = Image.fromarray(block, "RGB").resize((len(gx) * step, len(gy) * step), Image.BILINEAR)
        img.paste(ground, (0, first))
        d = ImageDraw.Draw(img)
    for (colour, _ring), c in zip(place.areas, batch([q[:-1] for _, q in place.areas], 0.0)):
        p = ground_poly(c)
        if p:
            d.polygon(p, fill=shade(_mix(colour, snow, 0.7 * white), 0.95, float(np.median(c[:, 2]))))
    for c in batch([q[:-1] for q in place.water], 0.0):
        p = ground_poly(c)
        if p:
            d.polygon(p, fill=_mix(shade(WATER, 1.0, float(np.median(c[:, 2]))), top, 0.25))
    road = shade(_mix((92, 92, 96), (176, 180, 188), white), 1.0, 500)
    lane_glow = (214, 170, 96)
    if place.roads:
        a = np.concatenate([q[:-1] for _, q in place.roads])
        b = np.concatenate([q[1:] for _, q in place.roads])
        widths = np.concatenate([np.full(len(q) - 1, w, float) for w, q in place.roads])
        a, b = cam(a, 0.0), cam(b, 0.0)
        keep = (a[:, 2] >= 4) | (b[:, 2] >= 4)
        a, b, widths = a[keep], b[keep], widths[keep]
        for p, q in ((a, b), (b, a)):           # cut the end that is behind the eye
            cut = p[:, 2] < 4
            t = (q[cut, 2] - 4) / (q[cut, 2] - p[cut, 2])
            p[cut] = q[cut] + (p[cut] - q[cut]) * t[:, None]
        sa, sb = screen(a), screen(b)
        seen = ~(((sa[:, 0] < 0) & (sb[:, 0] < 0)) | ((sa[:, 0] > W) & (sb[:, 0] > W))
                 | ((sa[:, 1] > H) & (sb[:, 1] > H)))
        px = np.clip(f * widths / ((a[:, 2] + b[:, 2]) / 2), 1, W // 12).astype(int)
        glow = _mix(road, lane_glow, 0.35)
        if figure is not None:                  # roads underfoot are surfaces, not lines, and streets lie over paths
            starts = np.concatenate([q[:-1] for _, q in place.roads])[keep]
            ends = np.concatenate([q[1:] for _, q in place.roads])[keep]
            run = ends - starts
            run /= np.maximum(np.hypot(*run.T), 1e-6)[:, None]
            side = np.column_stack([-run[:, 1], run[:, 0]]) * widths[:, None] / 2
            dim = _mix(road, lane_glow, 0.14)
            close = np.nonzero((np.minimum(np.hypot(*(starts - eye[:2]).T), np.hypot(*(ends - eye[:2]).T)) < np.where(widths >= 5, 420, 160)))[0]
            close = close[np.argsort(widths[close], kind="stable")]
            more = run * widths[:, None] * 0.3
            corners = np.stack([starts - more + side, ends + more + side, ends + more - side, starts - more - side], axis=1)[close]
            for i, c in zip(close, cam(corners.reshape(-1, 2), 0.0).reshape(-1, 4, 3)):
                p = ground_poly(c)
                if p:
                    d.polygon(p, fill=(glow if widths[i] >= 8 else dim) if night and widths[i] >= 5 else road)
            seen[close] = False
        for i in np.nonzero(seen)[0]:
            d.line([tuple(sa[i]), tuple(sb[i])], fill=glow if night and widths[i] >= 8 else road, width=int(px[i]))

    sun_dir = np.array([math.sin(math.radians(az)), math.cos(math.radians(az))])
    # sort far to near by the distance from the eye
    order = sorted(place.buildings[:max_buildings], key=lambda b: -math.hypot(b.centre[0] - eye[0], b.centre[1] - eye[1]))
    behind = len(order)
    if figure is not None:
        reach = math.dist(figure.at[1][:2], eye[:2])
        gaps = [math.hypot(b.centre[0] - eye[0], b.centre[1] - eye[1]) for b in order]
        wide = [float(np.hypot(*(b.xy - b.centre).T).max()) for b in order]
        hiding = [g - w < reach and _hides(b, eye, figure.at) for b, g, w in zip(order, gaps, wide)]
        least = min((g for g, h in zip(gaps, hiding) if h), default=0.0)
        front = [h or g < least for g, h in zip(gaps, hiding)]
        order = [b for b, late in zip(order, front) if not late] + [b for b, late in zip(order, front) if late]
        behind = len(order) - sum(front)
    # shadows on the ground when the sun is out
    if alt > 4 and cloud < 65 and not night:
        mask = Image.new("L", (W, H), 0)
        md = ImageDraw.Draw(mask)
        reach = min(6.0, 1 / math.tan(math.radians(alt)))
        near = [b for b in order if math.hypot(b.centre[0] - eye[0], b.centre[1] - eye[1]) < 1900]
        if near:
            foot = np.concatenate([b.xy for b in near])
            nxt_xy = np.concatenate([np.roll(b.xy, -1, axis=0) for b in near])
            shift = np.concatenate([np.repeat((-sun_dir * b.height * reach)[None], len(b.xy), axis=0) for b in near])
            quads = np.stack([foot, nxt_xy, nxt_xy + shift, foot + shift], axis=1)
            c = cam(quads.reshape(-1, 2), 0.0).reshape(-1, 4, 3)
            c = c[(c[..., 2] > 2).all(axis=1)]
            flat = screen(c.reshape(-1, 3)).reshape(-1, 8)
            xs, ys = flat[:, ::2], flat[:, 1::2]
            on = (xs.max(1) > 0) & (xs.min(1) < W) & (ys.max(1) > 0) & (ys.min(1) < H)
            for q in flat[on].tolist():
                md.polygon(q, fill=88)
            for c in batch([b.xy - sun_dir * b.height * reach for b in near], 0.0):
                p = ground_poly(c)
                if p:
                    md.polygon(p, fill=88)
        img.paste(Image.new("RGB", (W, H), (18, 22, 34)), (0, 0), mask)
        d = ImageDraw.Draw(img)

    if order:
        foot = np.concatenate([b.xy for b in order])
        per = [len(b.xy) for b in order]
        cuts = np.cumsum(per)[:-1]
        c_lo = cam(foot, np.repeat([b.base for b in order], per))
        c_hi = cam(foot, np.repeat([b.walls for b in order], per))
        with np.errstate(divide="ignore", invalid="ignore"):
            s_lo, s_hi = screen(c_lo), screen(c_hi)
        lows, highs = np.split(c_lo[:, 2], cuts), np.split(c_hi[:, 2], cuts)
        s_lows, s_highs = np.split(s_lo, cuts), np.split(s_hi, cuts)
        c_lows, c_highs = np.split(c_lo, cuts), np.split(c_hi, cuts)
    for n_b, b in enumerate(order):
        if n_b == behind:
            figure.paint(img, lens)
        dist = math.hypot(b.centre[0] - eye[0], b.centre[1] - eye[1])
        first_seen = min(lows[n_b].min(), highs[n_b].min())
        sl, sh = s_lows[n_b], s_highs[n_b]
        if first_seen < 25 and figure is None:   # behind the eye or in its face
            continue
        if first_seen < 60 and figure is not None:
            _close_building(d, b, c_lows[n_b], c_highs[n_b], eye, cam, ground_poly, shade, night, white, snow, line,
                            sun_dir if alt > 0 and cloud < 85 else None)
            continue
        if sh[:, 0].max() < 0 or sh[:, 0].min() > W or sl[:, 1].max() < 0 or sh[:, 1].min() > H:
            continue
        # stable per building, so an animated view does not flicker
        ident = int(abs(b.centre[0] * 7.3) + abs(b.centre[1] * 13.7))
        wall = b.colour or WALLS[ident % len(WALLS)]
        if b.colour and sum(b.colour) < 120:
            wall = _mix(b.colour, (150, 150, 150), 0.4)
        edge = shade(wall, 0.42, dist)
        nxt = [*range(1, len(b.xy)), 0]
        run = b.xy[nxt] - b.xy
        length = np.hypot(run[:, 0], run[:, 1])
        mids = b.xy + run / 2
        normals = np.column_stack([-run[:, 1], run[:, 0]]) / np.maximum(length, 1e-6)[:, None]
        facing = (normals * (eye[:2] - mids)).sum(axis=1) > 0      # outward: rings run clockwise
        gap = np.hypot(mids[:, 0] - eye[0], mids[:, 1] - eye[1])
        faces = [(-gap[i], int(i), nxt[i], normals[i], float(length[i]))
                 for i in np.nonzero(facing & (length > 0.3))[0]]
        faces.sort(key=lambda t: t[0])
        for _depth, i, j, normal, length in faces:
            lit = max(0.0, float(normal @ sun_dir)) if alt > 0 and cloud < 85 else 0.35
            quad = [tuple(sl[i]), tuple(sl[j]), tuple(sh[j]), tuple(sh[i])]
            d.polygon(quad, fill=shade(wall, 0.62 + 0.42 * lit, dist))
            floors = int((b.walls - b.base) / 3.6)
            if dist < 1100 and floors >= 2 and f * 3.6 / dist > 5 * line:
                cols = max(1, min(40, int(length / 4.5)))
                k, m = (v.ravel() for v in np.meshgrid(np.arange(min(floors, 100)), np.arange(cols), indexing="ij"))
                if night:
                    glow = ((ident + i * 7919 + k * 104729 + m * 1299709) * 2654435761 >> 13) % 10 < 4
                    k, m = k[glow], m[glow]
                u = np.stack([m + 0.25, m + 0.75, m + 0.75, m + 0.25], axis=1)[..., None] / cols
                v = np.stack([k + 0.3, k + 0.3, k + 0.78, k + 0.78], axis=1)[..., None] / floors
                low, high = sl[i] + (sl[j] - sl[i]) * u, sh[i] + (sh[j] - sh[i]) * u
                pane = (244, 208, 128) if night else shade(_mix(wall, (70, 92, 116), 0.55), 0.8, dist)
                for q in (low + (high - low) * v).reshape(-1, 8).tolist():
                    d.polygon(q, fill=pane)
            if dist < 900:
                for p, q in ((sl[i], sh[i]), (sl[j], sh[j])):
                    if b.mapped_height:
                        d.line([tuple(p), tuple(q)], fill=edge, width=line)
                    else:
                        _dashed(d, tuple(p), tuple(q), edge, line, 5 * line)
        roof = _mix(b.roof_colour or _mix(wall, (255, 255, 255), 0.18), snow, white)
        if b.roof:
            _slopes(d, b, roof, eye, cam, ground_poly, shade, sun_dir if alt > 0 and cloud < 85 else None, edge, line)
            continue
        d.polygon([tuple(p) for p in sh], fill=shade(roof, 1.0, dist))
        if dist < 1300:
            for i, j in enumerate(nxt):
                if b.mapped_height:
                    d.line([tuple(sh[i]), tuple(sh[j])], fill=edge, width=line)
                else:
                    _dashed(d, tuple(sh[i]), tuple(sh[j]), edge, line, 5 * line)

    if figure is not None and behind == len(order):
        figure.paint(img, lens)
    if (W, H) != tuple(size):
        img = img.resize(size, Image.LANCZOS)
    return synthetic_still._weather_marks(img, weather, random.Random(seed + 1), phase)  # noqa: S311 -- drawing
