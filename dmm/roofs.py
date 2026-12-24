"""Roof shapes and wall colours from OpenStreetMap, built in 3D for one neighbourhood.

The map tiles say how tall a building is, not what its roof looks like. For the streets a
flight passes, this asks OpenStreetMap once (through the Overpass service), keeps the answer
with the other map files, and builds the roofs. When the service is busy, which happens,
the houses keep flat roofs. A roof the map says nothing about is never guessed.
"""
from __future__ import annotations

import json
import logging
import math
import urllib.parse

from . import maptiles, paths

log = logging.getLogger("DMM.roofs")

HOSTS = ("overpass-api.de", "z.overpass-api.de")
WAIT_S = 9
KEEP_S = 60 * 86400
MOST = 2500
#: Shapes this can build; related ones are drawn as the nearest of them.
SAME = {"half-hipped": "hipped", "mansard": "hipped", "gambrel": "gabled", "side_hipped": "hipped", "saltbox": "gabled",
        "double_saltbox": "gabled", "round": "gabled", "cone": "pyramidal", "onion": "dome", "quadruple_saltbox": "gabled"}
MATERIAL = {"brick": (150, 88, 70), "stone": (176, 168, 152), "sandstone": (204, 178, 132), "limestone": (212, 202, 178),
            "marble": (226, 222, 214), "plaster": (214, 200, 176), "wood": (150, 112, 78), "timber_framing": (206, 190, 160),
            "glass": (120, 150, 172), "concrete": (164, 162, 158), "metal": (146, 154, 162), "roof_tiles": (164, 84, 62),
            "slate": (88, 94, 108), "copper": (104, 160, 138), "thatch": (166, 140, 92), "tar_paper": (92, 92, 96)}
NAMED = {"white": (236, 236, 232), "grey": (140, 140, 142), "gray": (140, 140, 142), "black": (60, 60, 64), "red": (164, 70, 58),
         "brown": (128, 92, 66), "yellow": (222, 194, 110), "beige": (218, 204, 172), "green": (98, 136, 100), "blue": (92, 122, 164),
         "orange": (206, 130, 74), "lightgrey": (190, 190, 192), "darkgrey": (96, 96, 100), "pink": (222, 170, 164)}


def _query(south: float, west: float, north: float, east: float) -> str:
    box = f"{south:.4f},{west:.4f},{north:.4f},{east:.4f}"
    return (f'[out:json][timeout:{WAIT_S}];(way["building"]["roof:shape"]({box});way["building:part"]["roof:shape"]({box}););'
            f"out tags center {MOST};")


def _colour(tags: dict, what: str) -> tuple | None:
    from .place_scene import _hex

    named = str(tags.get(what + ":colour") or "").strip().lower()
    return NAMED.get(named) or (_hex(named) if named.startswith("#") else None) or MATERIAL.get(str(tags.get(what + ":material") or "").lower())


def _metres(value) -> float | None:
    try:
        number = float(str(value).replace("m", "").strip())
    except ValueError:
        return None
    return number if 0 < number < 200 else None


def _whole(body: bytes) -> bool:
    """Overpass reports a query that ran out of time with status 200, a remark and no elements."""
    try:
        told = json.loads(body)
        return isinstance(told["elements"], list) and not told.get("remark")
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def fetch(lat: float, lon: float, reach_m: float, ask: bool = True) -> list[dict]:
    """``{"lat", "lon", "tags"}`` for every building with a known roof within reach. With
    ``ask`` off only a kept answer is used, so drawing helpers never go to the network."""
    tall, wide = reach_m / 110540.0, reach_m / (111320.0 * math.cos(math.radians(lat)))
    if abs(lon) + wide >= 180:
        return []
    words = urllib.parse.urlencode({"data": _query(lat - tall, lon - wide, lat + tall, lon + wide)})
    for host in HOSTS:
        try:
            body = maptiles._cached(f"https://{host}/api/interpreter?{words}", (host,), KEEP_S, timeout=WAIT_S + 2, ask=ask, good=_whole)
        except maptiles.MapUnavailable as exc:
            if ask:
                log.info("[DMM.roofs] %s: %s", host, paths.redact(str(exc)))
            continue
        return [{"lat": r["center"]["lat"], "lon": r["center"]["lon"], "tags": r.get("tags") or {}} for r in json.loads(body)["elements"] if r.get("center")]
    return []


def put_on(place, rows: list[dict]) -> int:
    """Give the buildings of a place the roofs in ``rows``; returns how many got one."""
    import numpy as np

    if not rows or not place.buildings:
        return 0
    kx, ky = 111320.0 * math.cos(math.radians(place.lat)), 110540.0
    middles = np.array([(b.xy.max(axis=0) + b.xy.min(axis=0)) / 2 for b in place.buildings])
    done = 0
    for row in rows:
        at = np.array([(row["lon"] - place.lon) * kx, (row["lat"] - place.lat) * ky])
        gap = np.hypot(*(middles - at).T)
        k = int(gap.argmin())
        if gap[k] > 4.0:
            continue
        b, tags = place.buildings[k], row["tags"]
        b.colour = _colour(tags, "building") or b.colour
        b.roof_colour = _colour(tags, "roof")
        shape = str(tags.get("roof:shape"))
        faces, eaves = build(b.xy, b.base, b.height, SAME.get(shape, shape), _metres(tags.get("roof:height")), str(tags.get("roof:orientation")))
        if faces:
            b.roof, b.eaves = faces, eaves
            done += 1
    return done


def build(xy, base: float, height: float, shape: str, high: float | None = None, orientation: str = "") -> tuple[list, float]:
    """The sloping sides of a roof, each a (k, 3) array running counterclockwise as seen from
    above, and the height of the walls under them. An empty list means: leave it flat."""
    import numpy as np

    run = np.roll(xy, -1, axis=0) - xy
    size = np.hypot(*run.T)
    ahead = run[int(size.argmax())] / max(float(size.max()), 1e-6)
    left = np.array((-ahead[1], ahead[0]))
    a, c = xy @ ahead, xy @ left
    long, deep = float(np.ptp(a)), float(np.ptp(c))
    ring = np.concatenate([xy, xy[:1]])
    filled = abs(float((ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]).sum() / 2)) / max(long * deep, 1e-6)
    walls = height - base
    if min(long, deep) < 2 or walls < 2.5:
        return [], height
    high = min(high or min(4.5, 0.38 * min(long, deep)), 0.75 * walls if shape != "dome" else walls)
    eaves = height - high
    middle = ahead * (a.max() + a.min()) / 2 + left * (c.max() + c.min()) / 2

    def corner(p: float, q: float, z: float):
        return np.array([*(middle + ahead * p + left * q), z])

    if shape in ("dome", "pyramidal"):
        # follows the real outline, so round towers get round roofs
        outline = xy if float((ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1]).sum()) > 0 else xy[::-1]
        middle = outline.mean(axis=0)
        steps = [(math.cos(k * math.pi / 10), math.sin(k * math.pi / 10)) for k in range(6)] if shape == "dome" else [(1.0, 0.0), (0.0, 1.0)]
        rings = [np.column_stack([middle + (outline - middle) * r, np.full(len(outline), eaves + high * up)]) for r, up in steps]
        n = len(outline)
        return [np.array([lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]]) for lo, hi in zip(rings, rings[1:]) for i in range(n)], eaves
    if filled < 0.80 or shape not in ("gabled", "hipped", "skillion"):
        return [], height
    if orientation == "across":
        ahead, left, long, deep = left, -ahead, deep, long
    p, q = long / 2, deep / 2
    if shape == "skillion":
        return [np.array([corner(-p, -q, eaves), corner(p, -q, eaves), corner(p, q, height), corner(-p, q, height)]),
                np.array([corner(p, q, eaves), corner(-p, q, eaves), corner(-p, q, height), corner(p, q, height)]),
                np.array([corner(p, -q, eaves), corner(p, q, eaves), corner(p, q, height)]),
                np.array([corner(-p, q, eaves), corner(-p, -q, eaves), corner(-p, q, height)])], eaves
    ridge = p if shape == "gabled" else max(0.0, p - q)
    return [np.array([corner(-p, -q, eaves), corner(p, -q, eaves), corner(ridge, 0, height), corner(-ridge, 0, height)]),
            np.array([corner(p, q, eaves), corner(-p, q, eaves), corner(-ridge, 0, height), corner(ridge, 0, height)]),
            np.array([corner(p, -q, eaves), corner(p, q, eaves), corner(ridge, 0, height)]),
            np.array([corner(-p, q, eaves), corner(-p, -q, eaves), corner(-ridge, 0, height)])], eaves
