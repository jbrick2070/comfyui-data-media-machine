"""Small 3D figures for Santa mode: the gift-bringer, what carries him, and who pulls it.

Everything is built from smooth tubes and balls and painted in numpy like a page of a
storybook, with soft tones and ink outlines: no model files, no graphics card. Units are
metres. A team faces +x, +y is its left, z is up, and the ground is z = 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

GOLD, WHITE, SKIN = (232, 184, 72), (244, 244, 240), (236, 188, 156)
LEATHER, WOOD, HOOF = (92, 56, 38), (132, 88, 52), (48, 40, 38)
LANTERN, INK = (255, 214, 130), (30, 22, 34)


@dataclass
class Mesh:
    points: object      # (n, 3)
    faces: object       # (m, 4) point numbers; a triangle repeats its last one
    colours: object     # (m, 3)
    glow: object        # (m,) 0 is lit by the scene, 1 shines by itself
    normals: object = None      # (n, 3), added by ``smooth``


def join(meshes: list) -> Mesh:
    import numpy as np

    first, faces = 0, []
    for m in meshes:
        faces.append(m.faces + first)
        first += len(m.points)
    return Mesh(np.concatenate([m.points for m in meshes]), np.concatenate(faces),
                np.concatenate([m.colours for m in meshes]), np.concatenate([m.glow for m in meshes]))


def smooth(mesh: Mesh) -> Mesh:
    """The mesh with a normal at every point, so its light runs smoothly over the faces."""
    import numpy as np

    p = mesh.points[mesh.faces]
    flat = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    total = np.stack([np.bincount(mesh.faces.ravel(), np.repeat(flat[:, k], 4), len(mesh.points)) for k in range(3)], axis=1)
    total /= np.maximum(np.linalg.norm(total, axis=1), 1e-12)[:, None]
    return Mesh(mesh.points, mesh.faces, mesh.colours, mesh.glow, total)


def moved(mesh: Mesh, by=(0.0, 0.0, 0.0), scale: float = 1.0, turn: float = 0.0, pitch: float = 0.0,
          roll: float = 0.0) -> Mesh:
    """Rolled about x, pitched about y (nose up is positive), turned about z, then shifted."""
    import numpy as np

    (ct, st), (cp, sp), (cr, sr) = ((math.cos(a), math.sin(a)) for a in (turn, pitch, roll))
    about_x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    about_y = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    about_z = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]])
    turned = (about_z @ about_y @ about_x).T
    return Mesh(mesh.points * scale @ turned + np.asarray(by, float), mesh.faces, mesh.colours, mesh.glow,
                None if mesh.normals is None else mesh.normals @ turned)


def _skin(grid, colour, glow: float = 0.0, around: bool = True) -> Mesh:
    """A surface through a (rows, columns, 3) grid; ``around`` joins the last column to the first."""
    import numpy as np

    rows, cols = grid.shape[:2]
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(cols if around else cols - 1), indexing="ij")
    k = (j + 1) % cols
    faces = np.stack([i * cols + j, i * cols + k, (i + 1) * cols + k, (i + 1) * cols + j], axis=-1).reshape(-1, 4)
    return Mesh(grid.reshape(-1, 3), faces, np.tile(np.asarray(colour, float), (len(faces), 1)), np.full(len(faces), glow))


def ball(at, radii, colour, glow: float = 0.0, n: int = 12) -> Mesh:
    import numpy as np

    radii = np.broadcast_to(np.asarray(radii, float), 3)
    a, b = np.linspace(0, math.pi, max(5, n * 2 // 3)), np.linspace(0, 2 * math.pi, n, endpoint=False)
    grid = np.stack([np.outer(np.sin(a), np.cos(b)), np.outer(np.sin(a), np.sin(b)), np.outer(np.cos(a), np.ones(n))], axis=-1)
    return _skin(grid * radii + np.asarray(at, float), colour, glow)


def tube(path, radii, colour, n: int = 9, up=(0.0, 0.0, 1.0), glow: float = 0.0, smooth: int = 0, open_ends: bool = False) -> Mesh:
    """A tube along ``path``. ``radii`` holds one number per point, or (sideways, upward) pairs.
    ``smooth`` puts that many points on a curve through the path."""
    import numpy as np

    path = np.asarray(path, float)
    radii = np.asarray(radii, float)
    radii = np.broadcast_to(radii[:, None] if radii.ndim == 1 else radii, (len(path), 2))
    if smooth:
        path, radii = _curve(path, smooth), _curve(radii, smooth)
    ahead = np.gradient(path, axis=0)
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1), 1e-9)[:, None]
    side = np.cross(np.asarray(up, float), ahead)
    weak = np.linalg.norm(side, axis=1) < 1e-3
    side[weak] = np.cross((1.0, 0.0, 0.0), ahead[weak])
    side /= np.maximum(np.linalg.norm(side, axis=1), 1e-9)[:, None]
    over = np.cross(ahead, side)
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = (path[:, None] + side[:, None] * (radii[:, :1] * np.cos(a))[..., None] + over[:, None] * (radii[:, 1:] * np.sin(a))[..., None])
    if not open_ends:
        ring = np.concatenate([np.repeat(path[:1, None], n, 1), ring, np.repeat(path[-1:, None], n, 1)])
    return _skin(ring, colour, glow)


def _curve(points, count: int):
    """``count`` points on a smooth curve (Catmull-Rom) through ``points``."""
    import numpy as np

    p = np.concatenate([2 * points[:1] - points[1:2], points, 2 * points[-1:] - points[-2:-1]])
    t = np.linspace(0, len(points) - 1, count)
    i = np.minimum(t.astype(int), len(points) - 2)
    u = (t - i)[:, None]
    a, b, c, d = p[i], p[i + 1], p[i + 2], p[i + 3]
    return 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)


def ring(at, radius, thick: float, colour, axis=(0.0, 0.0, 1.0), n: int = 18, glow: float = 0.0) -> Mesh:
    """A hoop: fur trim, a belt, a collar. ``radius`` may be (one way, the other)."""
    import numpy as np

    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    one = np.cross(axis, (0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else (1.0, 0.0, 0.0))
    one /= np.linalg.norm(one)
    two = np.cross(axis, one)
    rx, ry = np.broadcast_to(np.asarray(radius, float), 2)
    a, b = np.linspace(0, 2 * math.pi, n + 1), np.linspace(0, 2 * math.pi, 7, endpoint=False)
    out = np.cos(a)[:, None] * one * rx + np.sin(a)[:, None] * two * ry
    away = out / np.maximum(np.linalg.norm(out, axis=1), 1e-9)[:, None]
    grid = (np.asarray(at, float) + out[:, None] + thick * (np.cos(b)[None, :, None] * away[:, None] + np.sin(b)[None, :, None] * axis))
    return _skin(grid, colour, glow)


def box(at, size, colour, turn: float = 0.0) -> Mesh:
    import numpy as np

    x, y, z = np.asarray(size, float) / 2
    p = np.array([[sx * x, sy * y, sz * z] for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    f = np.array([[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    # each side has its own corners, so the edges of a box stay sharp
    m = Mesh(p[f.ravel()], np.arange(24).reshape(6, 4), np.tile(np.asarray(colour, float), (6, 1)), np.zeros(6))
    return moved(m, at, turn=turn)


# ---------------- animals ----------------
#: Measures in metres: shoulder height, half length and thickness of the body, neck (forward, up), head length.
ANIMALS = {
    "reindeer": {"leg": 0.72, "half": 0.58, "thick": 0.27, "neck": (0.42, 0.36), "head": 0.42, "coat": (138, 100, 72),
                 "light": (214, 198, 176), "antlers": True, "tail": "short"},
    "horse": {"leg": 0.92, "half": 0.76, "thick": 0.33, "neck": (0.52, 0.66), "head": 0.56, "coat": (238, 238, 236),
              "light": (222, 222, 222), "mane": (206, 206, 210), "tail": "long"},
    "donkey": {"leg": 0.60, "half": 0.52, "thick": 0.26, "neck": (0.36, 0.42), "head": 0.44, "coat": (134, 124, 118),
               "light": (222, 214, 204), "mane": (74, 66, 64), "ears": 0.32, "tail": "thin"},
    "goat": {"leg": 0.52, "half": 0.46, "thick": 0.23, "neck": (0.30, 0.40), "head": 0.32, "coat": (214, 190, 140),
             "light": (240, 226, 190), "horns": True, "tail": "short"},
    "camel": {"leg": 1.22, "half": 0.74, "thick": 0.36, "neck": (0.78, 0.74), "head": 0.50, "coat": (200, 160, 108),
              "light": (216, 182, 134), "hump": True, "tail": "thin"},
    "elephant": {"leg": 1.10, "half": 0.92, "thick": 0.62, "neck": (0.34, 0.30), "head": 0.52, "coat": (146, 142, 148),
                 "light": (236, 226, 206), "trunk": True, "tail": "thin"},
}


def _leg(hip, length: float, swing: float, fold: float, thick: float, colour, hoof, n: int) -> list:
    """Hip, knee and hoof; ``swing`` moves the leg forward, ``fold`` bends the knee."""
    import numpy as np

    knee = np.asarray(hip, float) + length * 0.52 * np.array([math.sin(swing), 0.0, -math.cos(swing)])
    low = swing - fold
    foot = knee + length * 0.48 * np.array([math.sin(low), 0.0, -math.cos(low)])
    toe = foot + 0.07 * np.array([math.sin(low), 0.0, -math.cos(low)])
    return [tube([hip, (np.asarray(hip) + knee) / 2, knee, (knee + foot) / 2, foot],
                 [thick * 1.5, thick * 1.05, thick * 0.62, thick * 0.5, thick * 0.55], colour, n=n, up=(0, 1, 0)),
            tube([foot, toe], [thick * 0.68, thick * 0.8], hoof, n=n, up=(0, 1, 0))]


def animal(kind: str, stride: float, flying: bool = True, collar=(176, 34, 38), nose_glow: bool = False, coat=None,
           fine: float = 1.0) -> Mesh:
    """One animal; ``stride`` runs through one gallop from 0 to 1."""
    a = ANIMALS[kind]
    coat, light = coat or a["coat"], a["light"]
    n = max(5, round(9 * fine))
    h, half, thick = a["leg"], a["half"], a["thick"]
    back = h + thick * 0.75
    stands = stride is None
    wave = 0.0 if stands else 2 * math.pi * stride
    rock = 0.05 * math.sin(wave)
    parts = [tube([(-half * 1.04, 0, back - 0.02 - rock), (-half * 0.72, 0, back + 0.03 - rock), (-half * 0.1, 0, back),
                   (half * 0.55, 0, back + 0.02 + rock), (half * 1.02, 0, back + 0.04 + rock)],
                  [(thick * 0.62, thick * 0.66), (thick * 0.98, thick * 1.04), (thick * 0.95, thick * 0.96),
                   (thick * 0.92, thick * 1.06), (thick * 0.5, thick * 0.7)], coat, n=n + 3, smooth=9)]
    shoulder = (half * 0.78, 0, back + thick * 0.42 + rock)
    fx, fz = a["neck"]
    nod = 0.06 * math.sin(wave + 0.8)
    poll = (shoulder[0] + fx, 0, shoulder[2] + fz + nod)
    dip = 0.30 if kind == "camel" else 0.0
    parts.append(tube([(half * 0.62, 0, back + 0.02 + rock), (shoulder[0] + fx * 0.45, 0, shoulder[2] + fz * (0.42 - dip) + nod * 0.5), poll],
                      [(thick * 0.72, thick * 0.95), (thick * 0.46, thick * 0.60), (thick * 0.36, thick * 0.42)],
                      light if kind == "reindeer" else coat, n=n, smooth=6))
    long = a["head"]
    drop = 0.42
    muzzle = (poll[0] + long * 0.92, 0, poll[2] - long * drop)
    parts.append(tube([(poll[0] - 0.07, 0, poll[2] + 0.03), (poll[0] + long * 0.22, 0, poll[2] - long * 0.02),
                       (poll[0] + long * 0.62, 0, poll[2] - long * 0.24), muzzle],
                      [(thick * 0.34, thick * 0.36), (thick * 0.42, thick * 0.46), (thick * 0.28, thick * 0.30),
                       (thick * 0.25, thick * 0.24)], coat, n=n, smooth=7))
    if a.get("trunk"):
        curl = 0.10 * math.sin(wave)
        parts.append(tube([(muzzle[0] - 0.12, 0, muzzle[2] + 0.02), (muzzle[0] + 0.10, 0, muzzle[2] - 0.26), (muzzle[0] + 0.14, 0, muzzle[2] - 0.66),
                           (muzzle[0] + 0.34 + curl, 0, muzzle[2] - 0.92)], [0.17, 0.13, 0.09, 0.055], coat, n=n, up=(0, 1, 0), smooth=10))
        for side in (-1, 1):
            parts.append(ball((poll[0] - 0.06, side * 0.42, poll[2] - 0.10), (0.10, 0.27, 0.36), coat, n=11))
            parts.append(tube([(muzzle[0] - 0.10, side * 0.17, muzzle[2] - 0.04), (muzzle[0] + 0.14, side * 0.21, muzzle[2] - 0.20), (muzzle[0] + 0.30, side * 0.20, muzzle[2] - 0.14)],
                              [0.045, 0.04, 0.012], light, n=7, smooth=6))
    nose = (214, 40, 36) if nose_glow else coat if a.get("trunk") else (58, 46, 44)
    parts.append(ball((muzzle[0] + 0.02, 0, muzzle[2] + 0.015), thick * (0.24 if nose_glow else 0.2), nose, 1.0 if nose_glow else 0.0, n=8))
    ear = 0.02 if a.get("trunk") else a.get("ears", 0.17)
    for side in (-1, 1):
        base = (poll[0] - 0.01, side * thick * 0.28, poll[2] + thick * 0.3)
        if ear > 0.25:
            tip = (base[0] - 0.06, base[1] + side * 0.05, base[2] + ear)
        else:
            tip = (base[0] - 0.07, base[1] + side * ear * 0.9, base[2] + ear * 0.45)
        mid = tuple((p + q) / 2 for p, q in zip(base, tip))
        parts.append(tube([base, mid, tip], [0.03, 0.05, 0.008], coat, n=5, smooth=4))
        parts.append(ball((poll[0] + long * 0.24, side * thick * 0.39, poll[2] + thick * 0.08), 0.032, (24, 20, 20), n=6))
        if a.get("antlers"):
            root = (poll[0] - 0.02, side * 0.06, poll[2] + thick * 0.36)
            beam = [root, (root[0] - 0.16, side * 0.24, root[2] + 0.24), (root[0] - 0.12, side * 0.40, root[2] + 0.50),
                    (root[0] + 0.10, side * 0.42, root[2] + 0.72)]
            bone = (206, 178, 138)
            parts.append(tube(beam, [0.034, 0.030, 0.024, 0.010], bone, n=5, smooth=8))
            for at, to in ((0.25, (0.26, 0.05, 0.16)), (0.55, (0.20, 0.10, 0.20)), (0.8, (0.20, -0.08, 0.16))):
                k = at * 3
                i = min(2, int(k))
                p = [q + (r - q) * (k - i) for q, r in zip(beam[i], beam[i + 1])]
                parts.append(tube([p, (p[0] + to[0], p[1] + side * to[1], p[2] + to[2])], [0.022, 0.007], bone, n=5))
        if a.get("horns"):
            root = (poll[0], side * 0.05, poll[2] + thick * 0.34)
            parts.append(tube([root, (root[0] - 0.12, side * 0.09, root[2] + 0.24), (root[0] - 0.36, side * 0.14, root[2] + 0.22),
                               (root[0] - 0.46, side * 0.18, root[2] + 0.02)], [0.04, 0.034, 0.024, 0.008], (146, 118, 78), n=6, smooth=9))
    if a.get("mane"):
        parts.append(tube([(shoulder[0] - 0.06, 0, shoulder[2] + 0.06), (shoulder[0] + fx * 0.40, 0, shoulder[2] + fz * 0.68 + nod * 0.5),
                           (poll[0] - 0.05, 0, poll[2] + 0.12)], [(0.05, 0.13), (0.05, 0.15), (0.04, 0.08)], a["mane"], n=6, smooth=6))
    if a.get("hump"):
        parts.append(ball((-0.04, 0, back + thick * 0.95), (0.36, 0.23, 0.36), coat, n=n + 1))
    if kind == "goat":
        parts.append(tube([(muzzle[0] - 0.07, 0, muzzle[2] - 0.03), (muzzle[0] - 0.09, 0, muzzle[2] - 0.22)], [0.045, 0.008], light, n=6))
    tail = {"short": ([(-half * 1.0, 0, back + 0.05), (-half * 1.0 - 0.14, 0, back + 0.13)], [0.06, 0.03], light),
            "long": ([(-half * 1.0, 0, back + 0.1), (-half - 0.32, 0, back + 0.10 + 0.05 * math.sin(wave)),
                      (-half - 0.62, 0, back - 0.26 + 0.09 * math.sin(wave))], [0.05, 0.10, 0.02], a.get("mane", coat)),
            "thin": ([(-half * 1.0, 0, back), (-half - 0.12, 0, back - 0.22), (-half - 0.15, 0, back - 0.46)], [0.03, 0.022, 0.045], coat)}[a["tail"]]
    parts.append(tube(*tail, n=6, smooth=6))
    if kind == "reindeer":
        parts.append(ball((half * 0.95, 0, back - thick * 0.5), (0.14, 0.15, 0.22), light, n=8))
    reach = 0.62 if flying else 0.40
    for front in (True, False):
        for side in (-1, 1):
            shift = wave + (0.0 if front else math.pi * 0.85) + side * (0.28 if flying else 1.35)
            swing = reach * math.sin(shift) + (0.10 if front else -0.10)
            fold = (0.35 + 0.55 * max(0.0, math.cos(shift))) * (1.0 if front else -0.6) * (1.0 if flying else 0.7)
            if stands:
                swing, fold = 0.06 * side * (1 if front else -1) + (0.04 if front else 0.12), 0.0 if front else 0.22
            hip = (half * (0.66 if front else -0.72), side * thick * 0.52, back - thick * 0.42 + (rock if front else -rock))
            parts += _leg(hip, h * 0.98, swing, fold, thick * (0.35 if kind in ("horse", "camel") else 0.32), coat, HOOF, max(5, n - 3))
    if collar:
        lean = (shoulder[0] + fx * 0.16, 0, shoulder[2] + fz * 0.05)
        parts.append(ring(lean, (thick * 0.98, thick * 0.80), 0.045, collar, axis=(0.72, 0, 0.62 if kind != "camel" else 0.3), n=14))
        parts += [ball((lean[0] + 0.10, y, lean[2] - thick * 0.72 + abs(y) * 0.6), 0.04, GOLD, 0.25, n=6) for y in (-0.12, 0.0, 0.12)]
    return join(parts)


def kangaroo(stride: float, collar=(176, 34, 38), fine: float = 1.0) -> Mesh:
    """A kangaroo in mid hop."""
    coat, light, n = (172, 116, 80), (222, 188, 154), max(5, round(9 * fine))
    wave = 0.0 if stride is None else 2 * math.pi * stride
    kick = 0.45 * math.sin(wave)
    parts = [tube([(-0.42, 0, 0.62), (-0.18, 0, 0.72), (0.12, 0, 0.98), (0.30, 0, 1.24), (0.40, 0, 1.44)],
                  [(0.16, 0.18), (0.27, 0.31), (0.22, 0.26), (0.15, 0.18), (0.09, 0.10)], coat, n=n + 3, smooth=10),
             tube([(0.02, 0, 0.72), (0.26, 0, 1.02), (0.36, 0, 1.26)], [(0.12, 0.16), (0.12, 0.14), (0.07, 0.08)], light, n=n, smooth=6),
             tube([(-0.34, 0, 0.62), (-0.80, 0, 0.58 + 0.06 * math.sin(wave)), (-1.36, 0, 0.62 + 0.2 * math.sin(wave))],
                  [0.17, 0.10, 0.03], coat, n=n, smooth=8),
             tube([(0.36, 0, 1.46), (0.50, 0, 1.52), (0.68, 0, 1.44), (0.76, 0, 1.40)], [0.09, 0.12, 0.075, 0.05], coat, n=n, smooth=7),
             ball((0.78, 0, 1.41), 0.036, (52, 42, 42), n=6),
             ring((0.34, 0, 1.32), (0.16, 0.13), 0.035, collar, axis=(0.5, 0, 0.8), n=12), ball((0.47, 0, 1.24), 0.05, GOLD, 0.3, n=7)]
    for side in (-1, 1):
        parts += [tube([(0.44, side * 0.06, 1.58), (0.40, side * 0.13, 1.74), (0.38, side * 0.15, 1.88)], [0.03, 0.06, 0.01], coat, n=6, smooth=5),
                  ball((0.57, side * 0.085, 1.53), 0.026, (24, 20, 20), n=6),
                  tube([(0.24, side * 0.17, 1.14), (0.40, side * 0.19, 0.98), (0.54, side * 0.15, 1.04)], [0.06, 0.045, 0.03], coat, n=6, smooth=6),
                  tube([(-0.12, side * 0.20, 0.66), (0.16 + kick * 0.3, side * 0.22, 0.50), (-0.16 + kick * 0.6, side * 0.22, 0.24)],
                       [0.17, 0.10, 0.05], coat, n=7, smooth=7),
                  tube([(-0.18 + kick * 0.6, side * 0.22, 0.24), (0.06 + kick * 0.85, side * 0.22, 0.12), (0.26 + kick, side * 0.22, 0.10)],
                       [0.05, 0.05, 0.03], coat, n=6)]
    return join(parts)


# ---------------- people ----------------
#: Heads are drawn this much larger than life, so a face still reads from a rooftop away.
HEAD = 1.42


def person(look: dict, pose: str = "sit", wave: float = 0.0, fine: float = 1.0, arms: float = 0.0) -> Mesh:
    """The gift-bringer. ``look`` holds colours and the kind of hat (see dmm.santa).
    Poses: ``sit`` (in a sleigh), ``ride`` (astride) and ``walk``. z = 0 is the seat, or the ground."""
    import numpy as np

    n = max(6, round(12 * fine))
    robe, trim, beard = look["robe"], look.get("trim", WHITE), look.get("beard")
    skin, wide = look.get("skin", SKIN), look.get("wide", 1.0)
    hem = 0.0 if pose == "walk" else 0.42 if pose == "ride" else 0.10
    base = 0.62 if pose == "walk" else 0.0
    parts = []
    if pose == "walk":
        parts.append(tube([(0, 0, 0.10), (0, 0, 0.40), (0, 0, 0.72)], [(0.33 * wide, 0.30 * wide), (0.29 * wide, 0.27 * wide), (0.27 * wide, 0.25 * wide)],
                          robe, n=n, up=(1, 0, 0), smooth=6))
        parts.append(ring((0, 0, 0.12), (0.30 * wide, 0.33 * wide), 0.045, trim, n=16))
        step = 0.16 * math.sin(wave)
        for side in (-1, 1):
            parts.append(ball((0.07 + side * step, side * 0.12, 0.06), (0.15, 0.075, 0.065), LEATHER, n=8))
    else:
        if look.get("skirt"):
            parts += [tube([(0.02, 0, 0.16), (0.10, 0, -0.06), (0.12, 0, -0.34), (0.10, 0, -0.50)],
                           [(0.29, 0.30), (0.40, 0.37), (0.42, 0.38), (0.44, 0.40)], robe, n=n + 2, up=(1, 0, 0), smooth=8),
                      tube([(0.31, 0, 0.16), (0.47, 0, -0.06), (0.53, 0, -0.40)], [(0.04, 0.16), (0.04, 0.21), (0.03, 0.23)],
                           look["skirt"], n=8, up=(1, 0, 0), smooth=6)]
        for side in (-1, 1) if look.get("boots", True) else ():            # knees and boots
            y = side * (0.34 if pose == "ride" else 0.15)
            parts.append(tube([(0.02, side * 0.13, 0.10), (0.36 if pose == "sit" else 0.22, y, 0.12 if pose == "sit" else -0.04),
                               (0.40 if pose == "sit" else 0.16, y, -0.30 if pose == "sit" else -0.46)],
                              [0.16 * wide, 0.12, 0.085], robe, n=n - 3, up=(0, 1, 0), smooth=7))
            parts.append(ball((0.46 if pose == "sit" else 0.24, y, -0.36 if pose == "sit" else -0.52), (0.15, 0.075, 0.075), LEATHER, n=8))
    z = base
    parts.append(tube([(0, 0, z - 0.02), (0.02, 0, z + 0.20), (0.01, 0, z + 0.46), (-0.01, 0, z + 0.64), (-0.01, 0, z + 0.72)],
                      [(0.28 * wide, 0.25 * wide), (0.31 * wide, 0.30 * wide), (0.27 * wide, 0.23 * wide), (0.20, 0.16), (0.10, 0.10)],
                      robe, n=n + 2, up=(1, 0, 0), smooth=9))
    if look.get("belt", True):
        parts.append(ring((0.02, 0, z + 0.20), (0.31 * wide, 0.32 * wide), 0.028, (46, 34, 30), n=18))
        parts.append(box((0.33 * wide, 0, z + 0.20), (0.03, 0.10, 0.09), GOLD))
    parts.append(tube([(0.27 * wide, 0, z + 0.22), (0.27 * wide, 0, z + 0.44), (0.17, 0, z + 0.62)], [0.045, 0.045, 0.04], trim, n=6, up=(0, 1, 0)))
    parts.append(ring((0, 0, z + 0.69), 0.12, 0.05, trim, n=12))
    if look.get("cape"):
        parts.append(tube([(-0.10, 0, z + 0.70), (-0.20, 0, z + 0.44), (-0.30, 0, z + 0.05), (-0.42, 0, z - 0.22 if hem else z - 0.5)],
                          [(0.13, 0.07), (0.29, 0.10), (0.38, 0.10), (0.46, 0.07)], look["cape"], n=n, up=(1, 0, 0), smooth=8))
    reach = 0.10 * math.sin(wave) + arms
    for side in (-1, 1):
        hand = (0.46, side * (0.30 if side < 0 and look.get("staff") else 0.17), z + 0.38 + 0.03 * math.sin(wave + side))
        if side > 0 and reach > 0.4:                 # a wave of the hand
            hand = (0.12, 0.50 + 0.07 * math.sin(wave * 2), z + 0.98)
        elbow = (0.18, side * 0.37 * wide ** 0.5, z + (0.34 if hand[2] < z + 0.6 else 0.62))
        parts.append(tube([(0.0, side * 0.21, z + 0.60), elbow, hand], [0.095, 0.095, 0.07], robe, n=n - 3, up=(0, 0.3, 1), smooth=7))
        toward = tuple((h - e) for h, e in zip(hand, elbow))
        parts.append(ring(hand, 0.072, 0.032, trim, axis=toward, n=10))
        if side < 0 and look.get("staff"):
            parts += _staff(look["staff"], (hand[0] + 0.10, hand[1] - 0.13, hand[2]), 0.62 if pose != "walk" else 1.05)
        parts.append(ball(tuple(h + 0.22 * t for h, t in zip(hand, toward)), 0.092, look.get("gloves", (58, 44, 40)), n=9))
    body, parts, head = parts, [], z + 0.92
    parts.append(ball((0.03, 0, head), (0.175, 0.17, 0.19), skin, n=n + 2))
    rosy = tuple(int(c * 0.6 + d * 0.4) for c, d in zip(skin, (226, 96, 84)))
    parts.append(ball((0.215, 0, head - 0.01), 0.042, rosy, n=8))
    for side in (-1, 1):
        parts.append(ball((0.165, side * 0.085, head - 0.035), (0.05, 0.05, 0.042), rosy, n=8))
        parts.append(ball((0.180, side * 0.064, head + 0.045), (0.022, 0.034, 0.036), (250, 248, 244), n=8))
        parts.append(ball((0.198, side * 0.060, head + 0.042), (0.012, 0.018, 0.021), (34, 26, 28), n=7))
        parts.append(ball((0.204, side * 0.056, head + 0.050), 0.006, WHITE, 0.6, n=5))
        parts.append(ball((0.181, side * 0.064, head + 0.066), (0.026, 0.038, 0.020), skin, n=7))       # eyelid
        parts.append(tube([(0.200, side * 0.030, head + 0.098), (0.196, side * 0.066, head + 0.112), (0.168, side * 0.104, head + 0.094)],
                          [0.010, 0.016, 0.006], beard or look.get("hair", (120, 90, 70)), n=6, smooth=5))
        if beard:
            parts.append(tube([(0.21, side * 0.01, head - 0.055), (0.20, side * 0.07, head - 0.075), (0.15, side * 0.13, head - 0.055)],
                              [0.026, 0.034, 0.012], beard, n=6, smooth=5))
            parts.append(ball((0.02, side * 0.15, head - 0.05), (0.10, 0.06, 0.14), beard, n=9))
    parts.append(tube([(0.182, -0.052, head - 0.082), (0.200, 0, head - 0.104), (0.182, 0.052, head - 0.082)], [0.006, 0.013, 0.006], (150, 52, 54), n=6, smooth=6))
    if beard:
        long = look.get("beard_long", 0.30)
        parts.append(tube([(0.10, 0, head - 0.06), (0.17, 0, head - 0.16), (0.20, 0, head - 0.10 - long * 0.6), (0.19, 0, head - 0.10 - long)],
                          [(0.15, 0.08), (0.165, 0.10), (0.12, 0.08), (0.02, 0.02)], beard, n=n, up=(1, 0, 0), smooth=8))
        parts.append(ball((-0.05, 0, head - 0.02), (0.14, 0.17, 0.17), beard, n=10))
    elif look.get("hair"):
        parts.append(ball((-0.04, 0, head + 0.01), (0.16, 0.18, 0.19), look["hair"], n=10))
    neck = (0.02, 0, head - 0.17)
    big = join(parts + _hat(look, head, trim, n))
    big.points = (big.points - neck) * HEAD + neck
    whole = join([*body, big])
    if pose != "walk":
        above = np.maximum(whole.points[:, 2] - base - 0.12, 0)
        whole.points[:, 0] += 0.16 * above
        whole.points[:, 2] -= 0.02 * above
    return whole


def _staff(kind: str, hand: tuple, below: float) -> list:
    """A walking staff, or a bishop's one with a golden curl."""
    x, y, z = hand
    top = z + 0.95
    parts = [tube([(x, y, z - below), (x, y, top)], [0.022, 0.022], WOOD if kind == "wood" else GOLD if kind == "crosier" else (206, 226, 240), n=7, up=(1, 0, 0))]
    if kind == "crosier":
        curl = [(x + 0.15 * r * math.cos(a) - 0.02, y, top + 0.16 + 0.17 * r * math.sin(a))
                for r, a in ((1.1, -1.7), (1.1, -2.6), (1.05, 2.8), (1.0, 1.9), (0.95, 1.1), (0.85, 0.2), (0.7, -0.7), (0.4, -1.4))]
        parts.append(tube([(x, y, top), *curl], [0.022] * 8 + [0.012], GOLD, n=7, up=(0, 1, 0), smooth=22))
    elif kind == "ice":
        parts += [ball((x, y, top + 0.05), 0.075, (206, 232, 255), 0.6, n=9), ring((x, y, top - 0.04), 0.045, 0.014, GOLD, n=8)]
    return parts


def _hat(look: dict, z: float, trim, n: int) -> list:
    kind, colour = look.get("hat", "pompom"), look.get("hat_colour", look["robe"])
    brow = ring((0.0, 0, z + 0.115), (0.175, 0.18), 0.047, trim, axis=(-0.16, 0, 1), n=16)
    if kind == "pompom":
        return [tube([(0.0, 0, z + 0.09), (-0.02, 0, z + 0.24), (-0.12, 0.02, z + 0.36), (-0.26, 0.05, z + 0.34), (-0.34, 0.07, z + 0.20)],
                     [0.18, 0.145, 0.09, 0.05, 0.025], colour, n=n, up=(0, 1, 0), smooth=9), brow, ball((-0.355, 0.075, z + 0.16), 0.062, trim, n=9)]
    if kind == "fur":                        # a tall round hat with a fur edge
        return [tube([(0.0, 0, z + 0.09), (-0.01, 0, z + 0.22), (-0.02, 0, z + 0.31), (-0.02, 0, z + 0.34)], [0.185, 0.19, 0.15, 0.05], colour, n=n, up=(0, 1, 0)),
                ring((0.0, 0, z + 0.13), (0.19, 0.195), 0.066, trim, axis=(-0.1, 0, 1), n=16)]
    if kind == "mitre":                      # a bishop's hat: flat, pointed, with a gold band
        return [tube([(0.0, 0, z + 0.08), (0.0, 0, z + 0.24), (0.0, 0, z + 0.40), (0.0, 0, z + 0.56)],
                     [(0.17, 0.16), (0.20, 0.13), (0.14, 0.08), (0.015, 0.015)], colour, n=n, up=(1, 0, 0), smooth=8),
                ring((0.0, 0, z + 0.11), (0.165, 0.175), 0.028, GOLD, n=16),
                tube([(0.155, 0, z + 0.14), (0.135, 0, z + 0.30), (0.075, 0, z + 0.44)], [0.018, 0.018, 0.012], GOLD, n=5, up=(0, 1, 0)),
                tube([(0.142, -0.075, z + 0.28), (0.155, 0, z + 0.285), (0.142, 0.075, z + 0.28)], [0.014, 0.018, 0.014], GOLD, n=5)]
    if kind == "crown":
        import numpy as np

        band = ring((0.0, 0, z + 0.14), (0.165, 0.17), 0.03, GOLD, n=16, glow=0.15)
        points = [tube([(0.165 * math.cos(a), 0.17 * math.sin(a), z + 0.14), (0.18 * math.cos(a), 0.185 * math.sin(a), z + 0.29)],
                       [0.036, 0.006], GOLD, n=5, up=(1, 0, 0)) for a in np.linspace(0, 2 * math.pi, 7, endpoint=False)]
        return [band, *points, ball((0.0, 0, z + 0.13), (0.15, 0.155, 0.11), colour, n=9)]
    if kind == "scarf":                      # a headscarf knotted under the chin
        return [ball((-0.052, 0, z + 0.035), (0.190, 0.205, 0.212), colour, n=n + 4),
                ring((0.055, 0, z + 0.015), (0.198, 0.178), 0.030, trim, axis=(1, 0, 0.14), n=20),
                ball((0.10, 0, z - 0.20), (0.06, 0.07, 0.04), colour, n=7),
                tube([(-0.12, 0, z - 0.06), (-0.22, 0, z - 0.24), (-0.24, 0, z - 0.34)], [(0.17, 0.06), (0.16, 0.05), (0.02, 0.02)], colour, n=8, up=(1, 0, 0))]
    if kind == "holly":                      # a wreath of holly on a hood
        import numpy as np

        leaves = [ball((0.18 * math.cos(a), 0.185 * math.sin(a), z + 0.115 + 0.018 * math.sin(3 * a)), (0.05, 0.05, 0.034),
                       (44, 104, 54) if k % 2 else (62, 128, 66), n=6) for k, a in enumerate(np.linspace(0, 2 * math.pi, 14, endpoint=False))]
        berries = [ball((0.215 * math.cos(a), 0.215 * math.sin(a), z + 0.135), 0.021, (206, 36, 40), 0.15, n=6)
                   for a in np.linspace(0.2, 2 * math.pi + 0.2, 7, endpoint=False)]
        return [ball((-0.04, 0, z + 0.05), (0.17, 0.185, 0.19), colour, n=n), *leaves, *berries]
    if kind == "straw":                      # a wide summer hat
        return [ring((0.0, 0, z + 0.12), (0.24, 0.24), 0.075, colour, n=18), ball((-0.01, 0, z + 0.13), (0.165, 0.165, 0.14), colour, n=n),
                ring((0.0, 0, z + 0.155), 0.165, 0.022, trim, n=16)]
    if kind == "horns":                      # the old Nordic Christmas goat
        horns = [tube([(0.0, s * 0.09, z + 0.15), (-0.06, s * 0.17, z + 0.36), (-0.24, s * 0.23, z + 0.44), (-0.36, s * 0.25, z + 0.32)],
                      [0.045, 0.04, 0.028, 0.008], (168, 138, 92), n=7, smooth=10) for s in (-1, 1)]
        return [ball((-0.03, 0, z + 0.06), (0.18, 0.19, 0.18), colour, n=n), brow, *horns]
    if kind == "felt":                       # a round cap with a cord across, as in Svaneti
        return [ball((-0.005, 0, z + 0.115), (0.185, 0.19, 0.11), colour, n=n), ring((0.0, 0, z + 0.115), (0.18, 0.185), 0.026, trim, axis=(-0.1, 0, 1), n=16)]
    return [ball((-0.03, 0, z + 0.06), (0.18, 0.19, 0.18), colour, n=n), brow]      # a plain hood


# ---------------- what carries him ----------------
def _presents(at, fine: float) -> list:
    """A full sack with parcels looking out."""
    x, y, z = at
    parts = [tube([(x, y, z - 0.02), (x - 0.02, y, z + 0.26), (x - 0.02, y, z + 0.52), (x - 0.02, y, z + 0.64), (x, y, z + 0.72)],
                  [(0.30, 0.28), (0.42, 0.40), (0.33, 0.32), (0.20, 0.20), (0.26, 0.26)], (150, 104, 62), n=max(8, round(13 * fine)), up=(1, 0, 0), smooth=10),
             ring((x - 0.02, y, z + 0.63), 0.20, 0.03, GOLD, n=14)]
    for dx, dy, dz, s, colour, bow, turn in ((0.05, 0.13, 0.78, 0.24, (58, 118, 176), WHITE, 0.4), (-0.12, -0.10, 0.82, 0.28, (196, 52, 58), GOLD, 1.0),
                                             (0.14, -0.13, 0.74, 0.20, (74, 146, 84), (206, 44, 48), 0.2)):
        parts += [box((x + dx, y + dy, z + dz), (s, s, s), colour, turn), box((x + dx, y + dy, z + dz), (s * 1.04, s * 0.18, s * 1.04), bow, turn),
                  box((x + dx, y + dy, z + dz), (s * 0.18, s * 1.04, s * 1.04), bow, turn)]
    return parts


def sleigh(colour=(166, 30, 36), trim=GOLD, fine: float = 1.0) -> Mesh:
    """A curled sleigh, nose at +x, seat at (-0.15, 0, 0.80)."""
    import numpy as np

    n = max(8, round(16 * fine))
    u = np.linspace(0, 1, n)
    x = -1.05 + 2.05 * u
    top = 0.86 + 0.52 * np.exp(-((u - 0.02) / 0.20) ** 2) - 0.10 * np.sin(math.pi * u) + 0.36 * np.clip((u - 0.72) / 0.28, 0, 1) ** 2
    low = 0.36 + 0.30 * np.clip((u - 0.78) / 0.22, 0, 1) ** 1.6 + 0.12 * np.clip((0.12 - u) / 0.12, 0, 1)
    half = 0.50 - 0.10 * np.clip((u - 0.6) / 0.4, 0, 1)
    parts = []
    for side in (-1, 1):
        rows = [np.column_stack([x, side * half * w, low + (top - low) * v]) for v, w in ((0.0, 0.80), (0.25, 0.97), (0.6, 1.05), (1.0, 1.10))]
        parts.append(_skin(np.stack(rows), colour, around=False))
        edge = np.column_stack([x, side * half * 1.10, top])
        parts.append(tube(edge, np.full(n, 0.034), trim, n=6))
        swirl = [(-0.55, side * 0.545, 0.66), (-0.25, side * 0.55, 0.80), (0.05, side * 0.545, 0.66), (0.35, side * 0.53, 0.78), (0.62, side * 0.49, 0.72)]
        parts.append(tube(swirl, [0.012, 0.02, 0.02, 0.02, 0.012], trim, n=5, smooth=14))
        runner = [(-1.25, side * 0.42, 0.10), (-0.6, side * 0.42, 0.04), (0.4, side * 0.42, 0.04), (1.05, side * 0.42, 0.10),
                  (1.42, side * 0.42, 0.38), (1.40, side * 0.42, 0.72), (1.18, side * 0.42, 0.74), (1.16, side * 0.42, 0.58)]
        parts.append(tube(runner, [0.036] * 7 + [0.02], trim, n=6, smooth=26))
        parts += [tube([(px, side * 0.42, 0.06), (px + 0.06, side * 0.40, 0.42)], [0.026, 0.026], trim, n=5) for px in (-0.75, 0.0, 0.62)]
        parts.append(ball((1.02, side * 0.47, 1.18), 0.085, LANTERN, 1.0, n=9))
        parts.append(ring((1.02, side * 0.47, 1.26), 0.05, 0.016, trim, n=8))
    floor = np.stack([np.column_stack([x, w * half * 0.8, low]) for w in (-1, 1)])
    parts.append(_skin(floor, tuple(int(c * 0.6) for c in colour), around=False))
    for k, inside in ((0, 1.0), (n - 1, 1.0)):
        end = np.array([[[x[k], w * half[k] * 1.08 * inside, z] for w in (-1, -0.4, 0.4, 1)] for z in (low[k], (low[k] + top[k]) / 2, top[k])])
        parts.append(_skin(end, colour, around=False))
        parts.append(tube(end[2], np.full(4, 0.034), trim, n=6))
    parts.append(box((-0.22, 0, 0.62), (0.55, 0.84, 0.26), (104, 34, 34)))
    return join(parts)


def _reins(starts: list, hand, colour=LEATHER) -> list:
    parts = []
    for a in starts:
        mid = tuple((p + q) / 2 for p, q in zip(a, hand))
        parts.append(tube([a, (mid[0], mid[1], mid[2] - 0.10), hand], [0.014, 0.014, 0.014], colour, n=4, smooth=8))
    return parts


def _pulled(look: dict, team: list, stride: float, fine: float, arms: float) -> Mesh:
    """A sleigh with animals in front. ``team`` holds (kind, forward, left, phase, extras)."""
    wave = _wave(stride)
    parts = [sleigh(look.get("sleigh", (166, 30, 36)), fine=fine), moved(person(look, "sit", wave, fine, arms), (-0.10, 0, 0.76), 1.12)]
    parts += _presents((-0.72, 0, 0.62), fine)
    if look.get("friend"):
        parts.append(moved(person(look["friend"], "sit", wave + 1, fine), (-0.02, 0.30, 0.76), 0.86))
    heads = []
    for kind, forward, left, phase, extra in team:
        bob = 0.07 * math.sin(_wave(stride, phase))
        beast = kangaroo(_later(stride, phase), fine=fine) if kind == "kangaroo" else animal(kind, _later(stride, phase), fine=fine, **extra)
        parts.append(moved(beast, (forward, left, 0.10 + bob)))
        tall = 1.30 if kind == "kangaroo" else ANIMALS[kind]["leg"] + ANIMALS[kind]["thick"] * 1.3
        heads.append((forward + 0.35, left * 0.9, tall + 0.10 + bob))
    if look.get("unpacked"):
        kind, forward, left, phase, _extra = max(team, key=lambda one: one[1])
        at, radius, axis = _neck(kind)
        parts.append(moved(_last_present(look, at, radius, axis, wave), (forward, left, 0.10 + 0.07 * math.sin(_wave(stride, phase)))))
    parts += _reins(heads[:4], (0.42, 0.0, 1.22))
    front = max(t[1] for t in team)
    parts.append(tube([(1.3, 0, 0.62), (front, 0, 0.86)], [0.02, 0.02], LEATHER, n=5))
    return join(parts)


def _rider(look: dict, kind: str, stride: float, fine: float, arms: float, extra: dict | None = None) -> Mesh:
    """Someone on horse, donkey or camel."""
    a, wave = ANIMALS[kind], _wave(stride)
    back = a["leg"] + a["thick"] * 1.72 + (0.30 if a.get("hump") else 0.0)
    present = [_last_present(look, *_neck(kind), wave)] if look.get("unpacked") else []
    cloth = look.get("saddle", (150, 34, 40))
    parts = [animal(kind, stride, flying=False, fine=fine, **(extra or {})),
             ball((-0.04, 0, back - 0.14), (0.36, a["thick"] * 1.16, 0.20), cloth, n=12),
             moved(person(look, "ride", wave, fine, arms), (-0.06, 0, back + 0.02 + 0.03 * math.sin(wave)), 1.10)]
    if look.get("sack", True):
        parts.append(moved(join(_presents((0, 0, 0), fine)), (-0.52, 0, back - 0.14), 0.62))
    parts += present + _lantern((a["half"] * 0.6, -a["thick"] * 1.15, back - 0.05), 0.20)
    parts += _reins([(a["half"] + a["neck"][0] * 0.9, side * 0.10, a["leg"] + a["thick"] + a["neck"][1]) for side in (-1, 1)], (0.44, 0, back + 0.44))
    return join(parts)


def _broom(look: dict, stride: float, fine: float, arms: float) -> Mesh:
    """La Befana: sitting on a broom, bristles behind."""
    import numpy as np

    wave = _wave(stride)
    parts = [tube([(-0.75, 0, 0.92), (1.35, 0, 1.10)], [0.032, 0.026], WOOD, n=7),
             tube([(-0.70, 0, 0.92), (-0.95, 0, 0.90), (-1.35, 0, 0.88), (-1.75, 0, 0.88)], [0.05, 0.15, 0.23, 0.17], (206, 164, 82), n=12, smooth=8),
             ring((-0.80, 0, 0.915), 0.085, 0.02, (130, 40, 40), axis=(1, 0, 0.05), n=10)]
    rng = np.random.default_rng(5)
    for a, r, reach in zip(rng.uniform(0, 2 * math.pi, 26), rng.uniform(0.05, 0.20, 26), rng.uniform(1.75, 2.0, 26)):
        parts.append(tube([(-1.35, r * math.cos(a), 0.88 + r * math.sin(a)), (-reach, 1.25 * r * math.cos(a), 0.87 + 1.25 * r * math.sin(a) + 0.02 * math.sin(wave + a))],
                          [0.018, 0.006], (222, 184, 102), n=4))
    parts.append(moved(person(look, "ride", wave, fine, arms), (0.05, 0, 0.98 + 0.02 * math.sin(wave)), 1.12))
    parts.append(moved(join(_presents((0, 0, 0), fine)), (-0.42, 0, 0.98), 0.60))
    parts += _lantern((1.32, 0, 1.095), 0.16)
    if look.get("unpacked"):
        parts.append(_last_present(look, (-1.02, 0, 0.90), 0.185, (1, 0, 0), wave))
    return join(parts)


def _lantern(hook, drop: float, size: float = 0.075) -> list:
    """A light on a short chain."""
    x, y, z = hook
    return [tube([(x, y, z), (x, y, z - drop + size)], [0.012, 0.012], GOLD, n=5, up=(1, 0, 0)),
            ring((x, y, z - drop + size), size * 0.5, size * 0.16, GOLD, n=8), ball((x, y, z - drop), size, LANTERN, 1.0, n=9)]


def _last_present(look: dict, at, radius: float, axis, wave: float) -> Mesh:
    """What was in the last parcel, round a neck (see ``santa.PRESENTS``)."""
    return {"wreath": _wreath, "bells": _bells}.get(look.get("present"), _scarf)(at, radius, axis, wave)


def _round(at, radius: float, axis, count: int, first: float = 0.0) -> list:
    """``count`` places on a hoop, as (place, the way outwards)."""
    import numpy as np

    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    down = np.array([0.0, 0.0, -1.0]) if abs(axis[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    down = down - axis * (down @ axis)
    down /= np.linalg.norm(down)
    side = np.cross(axis, down)
    out = [math.cos(a) * down + math.sin(a) * side for a in (first + 2 * math.pi * k / count for k in range(count))]
    return [(np.asarray(at, float) + radius * way, way) for way in out]


def _wreath(at, radius: float, axis, wave: float) -> Mesh:
    """Fir twigs with red berries, and a red bow with two ends in the wind."""
    import numpy as np

    red, axis = (212, 40, 48), np.asarray(axis, float) / np.linalg.norm(axis)
    wide = radius * 1.30
    parts = [ring(at, wide, 0.085, (40, 104, 58), axis=axis, n=20)]
    for k, (place, out) in enumerate(_round(at, wide, axis, 22)):
        tip = place + 0.13 * out + (0.10 if k % 2 else -0.10) * axis
        parts.append(tube([place, tip], [0.050, 0.008], ((62, 138, 76), (48, 118, 66))[k % 2], n=5, up=(0.3, 1, 0.2)))
    parts += [ball(place + 0.085 * out, 0.042, red, n=7) for place, out in _round(at, wide, axis, 7, 0.45)]
    knot, out = _round(at, wide + 0.09, axis, 1)[0]
    side = np.cross(axis, out)
    parts.append(ball(knot, 0.060, red, n=8))
    for s in (-1, 1):
        loop = [knot, knot + 0.17 * s * side - 0.09 * out, knot + 0.27 * s * side + 0.01 * out, knot + 0.15 * s * side + 0.07 * out, knot]
        parts.append(tube(loop, [(0.026, 0.055)] * 5, red, n=6, up=axis, smooth=14))
        u = np.linspace(0, 1, 9)[:, None]
        end = knot + 0.42 * u * out + s * 0.14 * u * side + np.array([-0.30, 0, 0]) * u ** 2 + 0.05 * u * np.sin(6 * u - wave + s) * side
        parts.append(tube(end, np.column_stack([np.full(9, 0.014), np.full(9, 0.050)]), red, n=6, up=axis))
    return join(parts)


def _bells(at, radius: float, axis, wave: float) -> Mesh:
    """A red band with small golden bells that swing."""
    import numpy as np

    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    parts = [ring(at, radius * 1.10, 0.050, (196, 36, 44), axis=axis, n=20),
             ring(np.asarray(at, float) + 0.052 * axis, radius * 1.10, 0.016, GOLD, axis=axis, n=20)]
    for k, (place, out) in enumerate(_round(at, radius * 1.10 + 0.05, axis, 9)):
        middle = place + 0.085 * out + 0.035 * math.sin(1.0 * wave + 1.9 * k) * axis
        parts += [ball(middle, 0.078, GOLD, 0.45, n=9), ball(middle + 0.070 * out, 0.022, (92, 62, 20), n=6)]
    return join(parts)


def _scarf(at, radius: float, axis, wave: float) -> Mesh:
    """A knitted scarf: wound once, a knot, and two striped ends in the wind."""
    import numpy as np

    red, cream = (212, 40, 48), (250, 238, 214)
    at = np.asarray(at, float)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    parts = [ring(at + axis * k, radius * grow, 0.058, colour, axis=axis, n=18) for k, colour, grow in ((-0.055, red, 1.06), (0.035, cream, 1.0), (0.10, red, 0.93))]
    knot = at + (-0.05, radius * 1.02, radius * 0.35)
    parts.append(ball(knot, (0.085, 0.075, 0.085), red, n=9))
    for k, (long, low) in enumerate(((1.35, 0.30), (1.05, 0.52))):
        s = np.linspace(0, 1, 26)
        path = np.column_stack([-long * s, 0.05 + 0.13 * k * s + 0.07 * s * np.sin(7 * s - wave + k), -low * s ** 1.5 + 0.13 * s * np.sin(6.2 * s - wave + 1.7 * k)]) + knot
        end = tube(path, np.column_stack([np.full(26, 0.018), 0.075 + 0.045 * s]), red, n=8, up=(0, 0, 1))
        rows = np.arange(len(end.faces)) // 8
        end.colours[(rows // 3) % 2 == 1] = cream
        parts.append(end)
        fringe = path[-1]
        parts += [tube([fringe + (0, 0, z), fringe + (-0.10, 0.02 * math.sin(wave + z * 30), z * 1.25 - 0.02)], [0.012, 0.004], cream, n=4) for z in (-0.09, -0.045, 0.0, 0.045, 0.09)]
    return join(parts)


def _neck(kind: str) -> tuple:
    """Where the last present goes on an animal: (place, radius, axis)."""
    if kind == "kangaroo":
        return (0.36, 0, 1.36), 0.13, (0.4, 0, 0.9)
    a = ANIMALS[kind]
    fx, fz = a["neck"]
    back = a["leg"] + a["thick"] * 0.75
    slope = math.hypot(fx, fz)
    return (a["half"] * 0.78 + fx * 0.52, 0, back + a["thick"] * 0.42 + fz * (0.30 if kind == "camel" else 0.54)), a["thick"] * 0.60, (fx / slope, 0, fz / slope)


def _canoe(look: dict, stride: float, fine: float, arms: float) -> Mesh:
    """An outrigger canoe that has left the water."""
    import numpy as np

    wave, n = _wave(stride), max(9, round(18 * fine))
    u = np.linspace(-1, 1, n)
    x, half, rim, keel = 2.35 * u, 0.36 * (1 - u ** 4) + 0.01, 0.62 + 0.34 * np.abs(u) ** 3.2, 0.16 + 0.42 * np.abs(u) ** 3.4
    wood, cream = (138, 72, 38), (238, 224, 190)
    parts = []
    for side in (-1, 1):
        parts.append(_skin(np.stack([np.column_stack([x, side * half * w, keel + (rim - keel) * v]) for v, w in ((0, 0.05), (0.35, 0.72), (0.75, 0.98), (1, 1.0))]), wood, around=False))
        parts.append(tube(np.column_stack([x, side * half, rim]), np.full(n, 0.028), cream, n=5))
    parts.append(tube([(-1.35, 1.35, 0.30), (-0.8, 1.35, 0.20), (0.8, 1.35, 0.20), (1.5, 1.35, 0.36)], [0.03, 0.085, 0.085, 0.02], cream, n=8, smooth=12))
    parts += [tube([(px, -0.40, 0.66), (px, 0.45, 0.76), (px, 1.05, 0.62), (px, 1.35, 0.28)], [0.034] * 4, wood, n=6, smooth=9, up=(1, 0, 0)) for px in (-0.75, 0.75)]
    dip = 0.35 * math.sin(wave)
    parts.append(tube([(0.42 + dip * 0.4, -0.16, 1.32), (0.62 + dip, -0.62, 0.62)], [0.022, 0.022], cream, n=6))
    parts.append(ball((0.66 + dip * 1.1, -0.70, 0.48), (0.11, 0.035, 0.22), cream, n=9))
    parts += [moved(person(dict(look, boots=False), "sit", wave, fine, arms), (0.05, 0, 0.58), 1.12), *_presents((-0.95, 0, 0.36), fine),
              tube([(2.10, 0, 0.84), (2.16, 0, 1.20), (2.34, 0, 1.36), (2.46, 0, 1.30)], [0.02] * 4, wood, n=6, up=(0, 1, 0), smooth=8),
              *_lantern((2.46, 0, 1.30), 0.17)]
    if look.get("unpacked"):
        parts.append(_last_present(look, (2.02, 0, 0.82), 0.17, (1, 0, 0.25), wave))
    return join(parts)


def _procession(look: dict, stride: float, fine: float, arms: float, kinds: tuple = ("camel",) * 3) -> Mesh:
    """Three riders in a row, each with his own clothes."""
    three = [dict(look, **change, unpacked=look.get("unpacked") and i == 0) for i, change in enumerate(look["file"])]
    return join([moved(_rider(who, kind, _later(stride, 0.3 * i), fine, arms if i == 0 else 0.0, {"collar": who.get("saddle")}), (3.6 - 3.6 * i, 0.5 * (-1) ** i, 0))
                 for i, (who, kind) in enumerate(zip(three, kinds))])


def _walkers(look: dict, stride: float, fine: float, arms: float) -> Mesh:
    """A file of small figures on foot, sacks on their backs."""
    wave, parts, who = _wave(stride), [], look
    file = look.get("file") or ({},)
    for i, change in enumerate(file):
        who = dict(look, **change)
        hop = 0.10 * abs(math.sin(wave + i * 1.3)) * look.get("hop", 1.0)
        body = [person(who, "walk", wave + i * 1.3, fine, arms if i % 2 == 0 else 0.0), moved(join(_presents((0, 0, 0), fine)), (-0.42, 0, 0.62), 0.55)]
        if look.get("tree"):
            body += _little_tree((0.62, -0.26, 0.98))
        elif i == 0:
            body += _lantern((0.62, 0.20, 1.12), 0.24)
        if look.get("unpacked") and i == len(file) - 1 and not look.get("beside"):       # else it is for the animal
            body.append(_last_present(look, (0.02, 0, 1.30), 0.15, (0, 0, 1), wave))
        parts.append(moved(join(body), (0.62 * (len(file) - 1) - 1.25 * i, 0.22 * (-1) ** i if len(file) > 1 else 0, hop), look.get("tall", 1.0)))
    if look.get("beside"):
        kind = look["beside"]
        beast = [animal(kind, stride, flying=False, fine=fine), moved(join(_presents((0, 0, 0), fine)), (-0.05, 0, ANIMALS[kind]["leg"] + ANIMALS[kind]["thick"] * 1.3), 0.7)]
        if look.get("unpacked"):
            beast.append(_last_present(look, *_neck(kind), wave))
        parts.append(moved(join(beast), (0.15, 1.0, 0)))
    return join(parts)


def _little_tree(at) -> list:
    """A small fir with candles, carried in the hand."""
    x, y, z = at
    parts = [tube([(x, y, z - 0.25), (x, y, z + 0.05)], [0.025, 0.025], WOOD, n=6, up=(1, 0, 0))]
    parts += [tube([(x, y, z + 0.24 * k), (x, y, z + 0.24 * k + 0.34)], [0.30 - 0.075 * k, 0.01], (44, 108, 62), n=10, up=(1, 0, 0)) for k in range(3)]
    parts += [ball((x + (0.26 - 0.075 * k) * math.cos(a), y + (0.26 - 0.075 * k) * math.sin(a), z + 0.24 * k + 0.05), 0.026, LANTERN, 1.0, n=6)
              for k in range(3) for a in (k * 0.5 + 2.1 * j for j in range(3))]
    return [*parts, ball((x, y, z + 0.86), 0.045, GOLD, 1.0, n=7)]


def _lone_camel(look: dict, stride: float, fine: float, arms: float) -> Mesh:
    """The smallest camel, on its own, with the presents."""
    wave, a = _wave(stride), ANIMALS["camel"]
    back = a["leg"] + a["thick"] * 1.72
    parts = [animal("camel", stride, flying=False, fine=fine, collar=(168, 48, 60)), ball((-0.04, 0, back), (0.40, a["thick"] * 1.2, 0.24), (52, 104, 140), n=12)]
    parts += [moved(join(_presents((0, 0, 0), fine)), (-0.05, side * 0.42, back - 0.52), 0.66) for side in (-1, 1)]
    parts += _lantern((a["half"] + 0.32, 0, a["leg"] + 0.42), 0.18)
    if look.get("unpacked"):
        parts.append(_last_present(look, *_neck("camel"), wave))
    return moved(join(parts), scale=0.82)


def _bell(look: dict, stride: float, fine: float, arms: float) -> Mesh:
    """Nobody is seen: only a small bell that rings, and the presents that follow it."""
    wave = _wave(stride)
    bell = [tube([(0, 0, 0.62), (0, 0, 0.56), (0, 0, 0.44), (0, 0, 0.24), (0, 0, 0.06), (0, 0, 0.0)], [0.02, 0.13, 0.21, 0.26, 0.36, 0.42], GOLD, n=18, up=(1, 0, 0), smooth=14, open_ends=True),
            ring((0, 0, 0.0), 0.42, 0.03, GOLD, n=22), ball((0.10 * math.sin(wave + 0.6), 0, -0.04), 0.085, LANTERN, 1.0, n=9), ring((0, 0, 0.68), 0.07, 0.022, GOLD, axis=(0, 1, 0), n=12)]
    red = (206, 40, 50)
    bell += [tube([(0, 0, 0.64), (0, s * 0.18, 0.76), (0, s * 0.34, 0.66), (0, s * 0.16, 0.60), (0, 0, 0.64)], [(0.03, 0.06)] * 5, red, n=6, up=(1, 0, 0), smooth=14) for s in (-1, 1)]
    parts = [moved(join(bell), (1.2, 0, 1.0 + 0.05 * math.sin(wave)), 1.25, pitch=0.42 * math.sin(wave))]
    for i, (colour, bow) in enumerate((((58, 118, 176), WHITE), ((196, 52, 58), GOLD), ((74, 146, 84), (206, 44, 48)), ((232, 196, 96), red))):
        s, x = 0.40 - 0.04 * i, -0.1 - 0.85 * i
        z = 1.0 + 0.16 * math.sin(wave - i * 1.2)
        parcel = [box((0, 0, 0), (s, s, s), colour), box((0, 0, 0), (s * 1.04, s * 0.18, s * 1.04), bow), box((0, 0, 0), (s * 0.18, s * 1.04, s * 1.04), bow)]
        parts.append(moved(join(parcel), (x, 0.24 * (-1) ** i, z), turn=0.4 * i + 0.3 * math.sin(wave + i), roll=0.2 * math.sin(wave + i)))
    if look.get("unpacked"):
        parts.append(_last_present(look, (1.2, 0, 1.86), 0.15, (0, 0, 1), wave))
    return join(parts)


def _pairs(kind: str, count: int, gap: float = 2.0, first: float = 2.7, **extra) -> list:
    return [(kind, first + gap * (i // 2), 0.48 * (1 if i % 2 else -1), 0.13 * i, extra) for i in range(count)]


def _reindeer(count: int, lead: bool = False):
    team = _pairs("reindeer", count) if count > 1 else [("reindeer", 2.8, 0.0, 0.0, {})]
    if lead:
        team.append(("reindeer", 2.7 + 2.0 * (count // 2), 0.0, 0.4, {"nose_glow": True}))
    return lambda look, s, f, a: _pulled(look, team, s, f, a)


#: How each team is put together.
TEAMS = {
    "nine reindeer": _reindeer(8, lead=True),
    "eight reindeer": _reindeer(8),
    "four reindeer": _reindeer(4),
    "two reindeer": _reindeer(2),
    "one reindeer": _reindeer(1),
    "troika": lambda look, s, f, a: _pulled(look, [("horse", 3.2, y, p, {"collar": (40, 78, 160)}) for y, p in ((-0.95, 0.12), (0.0, 0.0), (0.95, 0.2))], s, f, a),
    "horse sleigh": lambda look, s, f, a: _pulled(look, [("horse", 3.1, 0.0, 0.0, {})], s, f, a),
    "kangaroos": lambda look, s, f, a: _pulled(look, _pairs("kangaroo", 6, gap=2.1, first=2.9), s, f, a),
    "goats": lambda look, s, f, a: _pulled(look, _pairs("goat", 2, first=2.4), s, f, a),
    "white horse": lambda look, s, f, a: _rider(look, "horse", s, f, a),
    "donkey": lambda look, s, f, a: _rider(look, "donkey", s, f, a),
    "three camels": _procession,
    "three horses": lambda look, s, f, a: _procession(look, s, f, a, ("horse",) * 3),
    "camel, horse and elephant": lambda look, s, f, a: _procession(look, s, f, a, ("camel", "horse", "elephant")),
    "broom": _broom,
    "canoe": _canoe,
    "on foot": _walkers,
    "camel": _lone_camel,
    "bell": _bell,
}


def _wave(stride: float | None, shift: float = 0.0) -> float:
    return 0.0 if stride is None else 2 * math.pi * (stride + shift)


def _later(stride: float | None, shift: float) -> float | None:
    return None if stride is None else stride + shift


@lru_cache(maxsize=64)
def _built(team: str, look_key: tuple, step: int | None, fine: float, arms: float) -> Mesh:
    return smooth(TEAMS[team](_thaw(look_key), None if step is None else step / STEPS, fine, arms))


def _freeze(value):
    if isinstance(value, dict):
        return ("d", tuple(sorted((k, _freeze(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return ("l", tuple(_freeze(v) for v in value))
    return value


def _thaw(value):
    if isinstance(value, tuple) and len(value) == 2 and value[0] == "d":
        return {k: _thaw(v) for k, v in value[1]}
    if isinstance(value, tuple) and len(value) == 2 and value[0] == "l":
        return tuple(_thaw(v) for v in value[1])
    return value


STEPS = 16       # different pictures in one stride


def build(team: str, look: dict, stride: float | None, fine: float = 1.0, arms: float = 0.0) -> Mesh:
    """The whole team at one moment of its stride, or standing (None), with the middle of
    its length at x = 0."""
    mesh = _built(team, _freeze(look), None if stride is None else int(stride * STEPS) % STEPS, round(fine, 1), round(arms, 1))
    mid = (mesh.points[:, 0].max() + mesh.points[:, 0].min()) / 2
    return moved(mesh, (-mid, 0, 0))


# ---------------- light and paint ----------------
@dataclass(frozen=True)
class Light:
    """What falls on a figure. Colours are shares of full light."""
    around: tuple       # from all sides
    main: tuple         # moon or sun
    towards: tuple      # direction of the moon or sun
    lantern: float      # strength of the sleigh's own lantern


MOONLIGHT = Light((0.44, 0.48, 0.64), (0.58, 0.62, 0.74), (-0.35, 0.45, 0.82), 1.0)
#: For a figure in a real picture at night, where the street lamps light it too.
LAMPLIGHT = Light((0.70, 0.70, 0.76), (0.62, 0.60, 0.58), (-0.35, 0.10, 0.90), 0.8)
DAYLIGHT = Light((0.62, 0.64, 0.68), (0.55, 0.50, 0.42), (-0.45, 0.35, 0.82), 0.0)
#: Triangles are filled in groups of about the same size, in pixels.
SIZES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096)
ROOM = 3_000_000        # pixels tested at once


def _covered(x, y, over_z, W: int, H: int):
    """Which triangle is in front at every pixel. ``x``, ``y`` and ``over_z`` (1 / distance)
    are (n, 3) corners. Returns (pixel, triangle, corner weights) of the visible pixels."""
    import numpy as np

    x, y, over_z = (v.astype(np.float32) for v in (x, y, over_z))
    left, right = np.floor(x.min(axis=1)).clip(0, W), np.ceil(x.max(axis=1)).clip(0, W)
    top, foot = np.floor(y.min(axis=1)).clip(0, H), np.ceil(y.max(axis=1)).clip(0, H)
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    good = np.nonzero((np.abs(area) > 1e-6) & (right > left) & (foot > top))[0]
    sizes = np.array(SIZES)
    kind = np.searchsorted(sizes, right[good] - left[good]) * len(SIZES) + np.searchsorted(sizes, foot[good] - top[good])
    pixels, owners, weights, near = [], [], [], []
    for one in np.unique(kind):
        group, wide, high = good[kind == one], SIZES[one // len(SIZES)], SIZES[one % len(SIZES)]
        gy, gx = (g.ravel().astype(np.float32) for g in np.mgrid[0:high, 0:wide])
        step = max(1, ROOM // (wide * high))
        for k in range(0, len(group), step):
            g = group[k:k + step]
            px, py = left[g, None] + gx, top[g, None] + gy
            cx, cy = px + 0.5, py + 0.5
            b = ((cx - x[g, :1]) * (y[g, 2:] - y[g, :1]) - (x[g, 2:] - x[g, :1]) * (cy - y[g, :1])) / area[g, None]
            c = ((x[g, 1:2] - x[g, :1]) * (cy - y[g, :1]) - (cx - x[g, :1]) * (y[g, 1:2] - y[g, :1])) / area[g, None]
            a = 1 - b - c
            on = (a >= -1e-4) & (b >= -1e-4) & (c >= -1e-4) & (px < W) & (py < H)
            row, col = np.nonzero(on)
            w = np.stack([a[row, col], b[row, col], c[row, col]], axis=1)
            tri = g[row]
            pixels.append((py[row, col] * W + px[row, col]).astype(np.int64))
            owners.append(tri)
            weights.append(w)
            near.append((w * over_z[tri]).sum(axis=1))
    if not pixels:
        return None
    pixels, owners, weights, near = (np.concatenate(v) for v in (pixels, owners, weights, near))
    if not len(pixels):
        return None
    best = np.zeros(W * H, np.float32)
    np.maximum.at(best, pixels, near)
    front = np.nonzero(near >= best[pixels])[0]
    _, first = np.unique(pixels[front], return_index=True)
    front = front[first]
    return pixels[front], owners[front], weights[front], near[front]


def paint(mesh: Mesh, eye, basis, focus: float, middle: tuple, size: tuple, light: Light = MOONLIGHT, lamp=None, fog=None,
          fine: float = 2.0, ink: float = 1.0):
    """The figure as seen by a camera: (picture with alpha, left, top), or None when it is out of
    sight. ``basis`` turns the scene into (right, up, ahead); ``focus`` and ``middle`` are the
    camera's, in pixels of a ``size`` picture. ``fog`` is (colour, share)."""
    import numpy as np
    from PIL import Image

    eye, basis = np.asarray(eye, float), np.asarray(basis, float)
    cam = (mesh.points - eye) @ basis.T
    ahead = np.maximum(cam[:, 2], 1e-3)
    x, y = middle[0] + focus * cam[:, 0] / ahead, middle[1] - focus * cam[:, 1] / ahead
    seen = cam[:, 2] > 0.4
    if not seen.any():
        return None
    room = 4
    x0, x1 = max(0, int(x[seen].min()) - room), min(size[0], int(x[seen].max()) + room + 1)
    y0, y1 = max(0, int(y[seen].min()) - room), min(size[1], int(y[seen].max()) + room + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    fine = min(fine, max(1.0, math.sqrt(2_400_000 / ((x1 - x0) * (y1 - y0)))))
    W, H = round((x1 - x0) * fine), round((y1 - y0) * fine)
    x, y = (x - x0) * W / (x1 - x0), (y - y0) * H / (y1 - y0)
    quads = mesh.faces[seen[mesh.faces].all(axis=1)]
    source = np.nonzero(seen[mesh.faces].all(axis=1))[0]
    corners = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    source = np.concatenate([source, source])
    hit = _covered(x[corners], y[corners], 1 / ahead[corners], W, H)
    if hit is None:
        return None
    pixel, tri, w, over_z = hit
    points, normals = mesh.points.astype(np.float32), mesh.normals.astype(np.float32)
    eye = eye.astype(np.float32)
    share = w * (1 / ahead[corners[tri]]).astype(np.float32) / over_z[:, None]          # true to perspective
    where = np.einsum("ij,ijk->ik", share, points[corners[tri]])
    normal = np.einsum("ij,ijk->ik", share, normals[corners[tri]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-9)[:, None]
    to_eye = eye - where
    to_eye /= np.maximum(np.linalg.norm(to_eye, axis=1), 1e-9)[:, None]
    facing = (normal * to_eye).sum(axis=1)
    normal *= np.where(facing < 0, -1.0, 1.0)[:, None]
    colour, glow = mesh.colours[source[tri]].astype(np.float32), mesh.glow[source[tri]].astype(np.float32)

    def tone(v, at, soft):          # paint has steps where light has slopes
        v = np.clip((v - at + soft) / (2 * soft), 0, 1)
        return v * v * (3 - 2 * v)

    towards = np.asarray(light.towards, np.float32) / np.float32(np.linalg.norm(light.towards))
    sun = normal @ towards
    lit = np.outer(0.72 + 0.28 * normal[:, 2], light.around)
    lit += np.outer(0.68 * tone(sun, 0.12, 0.15) + 0.32 * tone(sun, 0.66, 0.11), light.main)
    rim = tone(1 - np.abs(facing), 0.74, 0.16) * (0.30 + 0.70 * np.clip(normal[:, 2] + 0.2, 0, 1))
    lit += np.outer(rim, light.main) * 0.80
    if lamp is not None and light.lantern:
        to_lamp = np.asarray(lamp, np.float32) - where
        gap = np.linalg.norm(to_lamp, axis=1)
        warm = np.clip((normal * to_lamp).sum(axis=1) / np.maximum(gap, 1e-6), -0.2, 1)
        lit += np.outer((0.20 + 0.80 * tone(warm, 0.30, 0.34)) * light.lantern / (1 + (gap / 1.9) ** 2), (1.10, 0.78, 0.42))
    shade = colour * lit
    shade += (colour * 1.04 - shade) * glow[:, None]
    # ink where one shape ends in front of another
    depth = np.full(W * H, 1e6)
    depth[pixel] = 1 / over_z
    depth = depth.reshape(H, W)
    line = np.zeros((H, W))
    step = 0.055 + 0.012 * float(np.median(1 / over_z)) / 10
    pen = max(1, round(fine * ink * size[1] / 960 * 0.9))
    for axis in (0, 1):
        for move in range(1, pen + 1):
            jump = np.abs(np.diff(depth, axis=axis)) if move == 1 else np.abs(
                (depth[move:] - depth[:-move]) if axis == 0 else (depth[:, move:] - depth[:, :-move]))
            edge = jump > step * move
            if axis == 0:
                line[:-move] = np.maximum(line[:-move], edge)
                line[move:] = np.maximum(line[move:], edge)
            else:
                line[:, :-move] = np.maximum(line[:, :-move], edge)
                line[:, move:] = np.maximum(line[:, move:], edge)
    solid = np.zeros((H, W))
    solid.ravel()[pixel] = 1.0
    out = np.zeros((H * W, 4), np.float32)
    drawn = line.ravel()[pixel] * 0.80 * (1 - glow)
    shade += (np.asarray(INK, float) * (0.6 + 0.4 * np.mean(light.around)) - shade) * drawn[:, None]
    if fog is not None:
        shade += (np.asarray(fog[0], float) - shade) * (fog[1] * (1 - 0.7 * glow))[:, None]
    out[pixel, :3], out[pixel, 3] = np.clip(shade, 0, 255), 255.0
    # colour under the soft edge comes from the figure, not from black
    alpha = out[:, 3].reshape(H, W)
    out[:, :3] *= (out[:, 3:] / 255)
    img = [Image.fromarray(out[:, k].reshape(H, W), "F").resize((x1 - x0, y1 - y0), Image.Resampling.BOX) for k in range(3)]
    soft = np.asarray(Image.fromarray(alpha, "F").resize((x1 - x0, y1 - y0), Image.Resampling.BOX))
    rgb = np.stack([np.asarray(c) for c in img], axis=-1) / np.maximum(soft / 255, 1e-3)[..., None]
    whole = np.dstack([np.clip(rgb, 0, 255), np.clip(soft, 0, 255)]).astype(np.uint8)
    return Image.fromarray(whole, "RGBA"), x0, y0


def lamps(mesh: Mesh) -> list:
    """Where the lights of a figure are: the middle of every glowing ball."""
    import numpy as np

    bright = mesh.points[mesh.faces[mesh.glow > 0.9]].reshape(-1, 3)
    spots: list = []
    for p in bright[::7]:
        for s in spots:
            if np.linalg.norm(s[0] / s[1] - p) < 0.3:
                s[0] += p
                s[1] += 1
                break
        else:
            spots.append([p.copy(), 1])
    return [s[0] / s[1] for s in spots]
