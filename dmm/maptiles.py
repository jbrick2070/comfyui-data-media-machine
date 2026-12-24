"""Open map data for the drawn scenes and the globe opener. No key, no account.

* OpenFreeMap vector tiles (OpenStreetMap data, OpenMapTiles schema): coast,
  water, roads, land cover, and building footprints with heights.
* Terrarium elevation tiles (Mapzen / AWS Open Data): height above sea level.

Tiles are kept in the state dir, so a second report on a place does not ask
again. Everything here may fail (offline, no coverage); callers get
``MapUnavailable`` and fall back to a simpler picture.
"""
from __future__ import annotations

import concurrent.futures as cf
import contextlib
import hashlib
import io
import json
import math
import struct
import time
import uuid

from . import net, paths

TILE_HOSTS = ("tiles.openfreemap.org",)
TILEJSON_URL = "https://tiles.openfreemap.org/planet"
DEM_HOSTS = ("s3.amazonaws.com",)
DEM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
MAP_CREDIT = "Map: © OpenStreetMap contributors, OpenMapTiles, OpenFreeMap"
DEM_CREDIT = "Elevation: Mapzen terrain tiles"

MAX_TILE_BYTES = 6 * 1024 * 1024
SPIKE_M = 120.0        # a height point this far above every neighbour is bad data
CACHE_MAX_AGE_S = 30 * 86400
TILEJSON_MAX_AGE_S = 7 * 86400
MAX_ZOOM = 14
#: What OpenMapTiles writes when a building has no height or level count.
DEFAULT_HEIGHT_M = 5.0


class MapUnavailable(RuntimeError):
    """The map data could not be fetched or read."""


# ---------------- fetching ----------------
def _kept(path, max_age_s: float = math.inf) -> bytes | None:
    """The saved copy, or None without one that is young enough. Windows refuses a read at
    the moment another thread saves the same tile, so that is tried again."""
    for wait in (0.01, 0.03, 0.1, 0.3, 0.6, None):
        try:
            return path.read_bytes() if time.time() - path.stat().st_mtime < max_age_s else None
        except FileNotFoundError:
            return None
        except PermissionError:
            if wait is not None:
                time.sleep(wait)
    return None


def _cached(url: str, hosts: tuple[str, ...], max_age_s: float, max_bytes: int = MAX_TILE_BYTES, timeout: float = 20,
            ask: bool = True, good=None) -> bytes:
    """The answer for ``url``, from the state dir while it is young enough. ``good`` tells a whole
    answer from an apology sent with status 200, which is neither kept nor used."""
    path = paths.sub_dir("cache", "map") / (hashlib.sha256(url.encode("utf-8")).hexdigest()[:32] + ".bin")
    body = _kept(path, max_age_s)
    if body is not None and (good is None or good(body)):
        return body
    if not ask:
        raise MapUnavailable("not kept from an earlier request")
    try:
        body = net.fetch(url, allowed_hosts=hosts, timeout=timeout, max_bytes=max_bytes).body
    except net.FetchError as exc:
        body = _kept(path)   # an old copy of a map beats no map
        if body is not None and (good is None or good(body)):
            return body
        raise MapUnavailable(str(exc)) from exc
    if good is not None and not good(body):
        raise MapUnavailable("the answer is not complete")
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(body)
    try:
        tmp.replace(path)
    except PermissionError:      # Windows: a drawing helper is reading the same tile, so it is saved already
        with contextlib.suppress(OSError):
            tmp.unlink()
    return body


def _tile_template() -> str:
    try:
        return str(json.loads(_cached(TILEJSON_URL, TILE_HOSTS, TILEJSON_MAX_AGE_S))["tiles"][0])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise MapUnavailable("the map index could not be read") from exc


def lonlat_to_tile(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = 2 ** z
    lat = max(-85.05, min(85.05, lat))
    return ((lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def tile_width_m(lat: float, z: int) -> float:
    return 40075016.7 * math.cos(math.radians(max(-85.05, min(85.05, lat)))) / 2 ** z


# ---------------- vector tile reader (protobuf, only what we need) ----------------
def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 127) << s
        if x < 128:
            return r, i
        s += 7
        if s > 63:
            raise ValueError("bad varint")


def _fields(b: bytes):
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        wire = key & 7
        if wire == 0:
            v, i = _varint(b, i)
        elif wire == 2:
            size, i = _varint(b, i)
            v = b[i:i + size]
            i += size
        elif wire == 5:
            v = b[i:i + 4]
            i += 4
        elif wire == 1:
            v = b[i:i + 8]
            i += 8
        else:
            raise ValueError("bad wire type")
        yield key >> 3, v


def _packed(b: bytes) -> list[int]:
    """A run of varints; as :func:`_varint`, but without a call for each: a dense city has a million."""
    out, r, s = [], 0, 0
    for x in b:
        if x < 128:
            out.append(r | x << s if s else x)
            r = s = 0
        else:
            r |= (x & 127) << s
            s += 7
            if s > 63:
                raise ValueError("bad varint")
    if s:
        raise IndexError("a varint is cut off")
    return out


def _zigzag(v: int) -> int:
    return (v >> 1) ^ -(v & 1)


def _value(b: bytes):
    for f, v in _fields(b):
        if f == 1:
            return v.decode("utf-8", "replace")
        if f == 2:
            return struct.unpack("<f", v)[0]
        if f == 3:
            return struct.unpack("<d", v)[0]
        if f == 4:
            return v - 2 ** 64 if v >= 2 ** 63 else v
        if f == 5:
            return v
        if f == 6:
            return _zigzag(v)
        if f == 7:
            return bool(v)
    return None


def _geometry(cmds: list[int]) -> list[list[tuple[int, int]]]:
    parts: list[list[tuple[int, int]]] = []
    x = y = i = 0
    while i < len(cmds):
        op, count = cmds[i] & 7, cmds[i] >> 3
        i += 1
        if op == 7:
            if parts and parts[-1]:
                parts[-1].append(parts[-1][0])
            continue
        for _ in range(count):
            x += _zigzag(cmds[i])
            y += _zigzag(cmds[i + 1])
            i += 2
            if op == 1:
                parts.append([(x, y)])
            else:
                parts[-1].append((x, y))
    return parts


def decode_tile(body: bytes, wanted: tuple[str, ...]) -> dict[str, list]:
    """{layer: [(kind, properties, parts)]}; parts are 0..1 tile coordinates
    (numpy, x right, y down); kind is 1 point, 2 line, 3 polygon."""
    import numpy as np

    out: dict[str, list] = {}
    try:
        for f, layer in _fields(body):
            if f != 3:
                continue
            name, keys, values, features, extent = "", [], [], [], 4096
            for lf, v in _fields(layer):
                if lf == 1:
                    name = v.decode("utf-8", "replace")
                elif lf == 2:
                    features.append(v)
                elif lf == 3:
                    keys.append(v.decode("utf-8", "replace"))
                elif lf == 4:
                    values.append(_value(v))
                elif lf == 5:
                    extent = v or 4096
            if name not in wanted:
                continue
            rows = out.setdefault(name, [])
            for feat in features:
                tags, kind, geom = [], 0, b""
                for ff, v in _fields(feat):
                    if ff == 2:
                        tags = _packed(v)
                    elif ff == 3:
                        kind = v
                    elif ff == 4:
                        geom = v
                props = {keys[k]: values[v] for k, v in zip(tags[::2], tags[1::2])}
                rows.append((kind, props, [np.asarray(p, dtype=np.float64) / extent
                                           for p in _geometry(_packed(geom))]))
    except (IndexError, ValueError, struct.error, TypeError, AttributeError) as exc:
        raise MapUnavailable("a map tile could not be read") from exc
    return out


def _rows_to_lonlat(rows: list, tx: int, ty: int, z: int) -> list:
    """The features of one layer from tile coordinates to lon/lat, all their points in one go."""
    import numpy as np

    parts = [p for _kind, _props, own in rows for p in own]
    if not parts:
        return rows
    n = 2 ** z
    points = np.concatenate(parts)
    lon = (tx + points[:, 0]) / n * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (ty + points[:, 1]) / n))))
    done = iter(np.split(np.column_stack([lon, lat]), np.cumsum([len(p) for p in parts])[:-1]))
    return [(kind, props, [next(done) for _ in own]) for kind, props, own in rows]


def features_near(lat: float, lon: float, z: int, wanted: tuple[str, ...], span: int = 2,
                  deadline_s: float = 45.0) -> dict[str, list]:
    """Features from the ``span`` x ``span`` tiles around a point, as lon/lat.
    With span 2 the point has at least half a tile of map on every side."""
    template = _tile_template()
    fx, fy = lonlat_to_tile(lon, lat, z)
    n = 2 ** z
    x0, y0 = math.floor(fx - (span - 1) / 2), math.floor(fy - (span - 1) / 2)
    cells = [(x0 + i, y0 + j) for i in range(span) for j in range(span) if 0 <= y0 + j < n]

    def one(cell):
        x, y = cell
        url = template.replace("{z}", str(z)).replace("{x}", str(x % n)).replace("{y}", str(y))
        layers = decode_tile(_cached(url, TILE_HOSTS, CACHE_MAX_AGE_S), wanted)
        return {k: _rows_to_lonlat(rows, x, y, z) for k, rows in layers.items()}

    merged: dict[str, list] = {k: [] for k in wanted}
    pool = cf.ThreadPoolExecutor(max_workers=6, thread_name_prefix="dmm-map")
    try:
        for layers in pool.map(one, cells, timeout=deadline_s):
            for k, rows in layers.items():
                merged[k].extend(rows)
    except cf.TimeoutError as exc:
        raise MapUnavailable("the map service was too slow") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return merged


# ---------------- elevation ----------------
def _without_spikes(grid):
    """The open height data has single bad points: 2,838 m on the coast at Albany,
    Australia, drew a needle on the horizon. A point this far above all eight of its
    neighbours is replaced by their median; real peaks, the Alps included, stay
    well under it. Three passes, for bad points that touch."""
    import numpy as np

    grid = grid.copy()
    for _ in range(3):
        around = np.stack([grid[1 + j:grid.shape[0] - 1 + j, 1 + i:grid.shape[1] - 1 + i]
                           for j in (-1, 0, 1) for i in (-1, 0, 1) if i or j])
        inner = grid[1:-1, 1:-1]
        bad = inner - around.max(axis=0) > SPIKE_M
        if not bad.any():
            break
        inner[bad] = np.median(around[:, bad], axis=0)
    return grid


def blend(grid, x, y):
    """Values of a grid between its points: ``x`` columns and ``y`` rows from the first."""
    import numpy as np

    i = np.clip(x.astype(np.int32), 0, grid.shape[1] - 2)
    j = np.clip(y.astype(np.int32), 0, grid.shape[0] - 2)
    u, v = (x - i).astype(np.float32), (y - j).astype(np.float32)
    if grid.ndim == 3:
        u, v = u[..., None], v[..., None]
    wide = grid.shape[1]
    flat, at = grid.reshape(-1, *grid.shape[2:]), j * wide + i
    near, far = flat.take(at, axis=0), flat.take(at + wide, axis=0)
    near += (flat.take(at + 1, axis=0) - near) * u
    far += (flat.take(at + wide + 1, axis=0) - far) * u
    return near + (far - near) * v


class Elevation:
    """Metres above sea level around a place, the sea floor included, from the
    terrarium tiles within ``reach`` tile widths of it: 2 x 2 of them for half a tile."""

    def __init__(self, lat: float, lon: float, z: int = 9, reach: float = 0.5):
        import numpy as np
        from PIL import Image

        self.z = z
        fx, fy = lonlat_to_tile(lon, lat, z)
        self.x0, self.y0 = math.floor(fx - reach), math.floor(fy - reach)
        across, down = math.floor(fx + reach) - self.x0 + 1, math.floor(fy + reach) - self.y0 + 1
        n = 2 ** z
        grid = np.zeros((down * 256, across * 256), dtype=np.float32)

        def one(cell):
            i, j = cell
            y = min(max(self.y0 + j, 0), n - 1)
            url = DEM_URL.format(z=z, x=(self.x0 + i) % n, y=y)
            body = _cached(url, DEM_HOSTS, CACHE_MAX_AGE_S * 12)
            try:
                rgb = np.asarray(Image.open(io.BytesIO(body)).convert("RGB"), dtype=np.float32)
            except Exception as exc:  # noqa: BLE001 - any unreadable image means no elevation
                raise MapUnavailable("an elevation tile could not be read") from exc
            if rgb.shape[:2] != (256, 256):
                raise MapUnavailable("an elevation tile has the wrong size")
            return i, j, rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768

        with cf.ThreadPoolExecutor(max_workers=6) as pool:
            for i, j, h in pool.map(one, [(i, j) for i in range(across) for j in range(down)]):
                grid[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = h
        self.grid = _without_spikes(grid)

    def at(self, lat, lon, smooth: bool = False):
        """Elevation at points (scalars or arrays); NaN outside the tiles.
        ``smooth`` blends the four nearest heights instead of taking one."""
        import numpy as np

        lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        n = 2 ** self.z
        x = ((lon + 180) / 360 * n - self.x0) % n * 256
        y = ((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n - self.y0) * 256
        rows, columns = self.grid.shape
        out = np.full(np.shape(x), np.nan)
        if smooth:
            ok = (x >= 0.5) & (x < columns - 0.5) & (y >= 0.5) & (y < rows - 0.5)
            out[ok] = blend(self.grid, x[ok] - 0.5, y[ok] - 0.5)
            return out
        ok = (x >= 0) & (x < columns) & (y >= 0) & (y < rows)
        out[ok] = self.grid[y[ok].astype(int), x[ok].astype(int)]
        return out
