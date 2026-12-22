"""Build dmm/data/globe.npz, the outlines behind the globe opener.

    python scripts/dmm_build_globe.py <folder with Natural Earth v5.1.2 geojson>

Source: https://github.com/nvkelso/natural-earth-vector (public domain), files
ne_110m_land, ne_50m_land, ne_50m_lakes, ne_50m_admin_0_boundary_lines_land and
ne_50m_admin_1_states_provinces_lines. Coordinates are stored as int16
(about 0.006 degrees), which is finer than the 1:50m drawing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "dmm" / "data" / "globe.npz"
LAYERS = {"land110": "ne_110m_land", "land50": "ne_50m_land", "lakes": "ne_50m_lakes",
          "borders": "ne_50m_admin_0_boundary_lines_land", "states": "ne_50m_admin_1_states_provinces_lines"}


def parts(geom):
    kind, c = geom["type"], geom["coordinates"]
    if kind == "LineString":
        yield c
    elif kind in ("MultiLineString", "Polygon"):
        yield from c
    elif kind == "MultiPolygon":
        for poly in c:
            yield from poly


def main(folder: str) -> int:
    arrays = {}
    for key, name in LAYERS.items():
        doc = json.loads((Path(folder) / (name + ".geojson")).read_text(encoding="utf-8"))
        rings = [np.asarray(p, dtype=np.float64)[:, :2] for f in doc["features"] if f["geometry"]
                 for p in parts(f["geometry"])]
        pts = np.clip(np.concatenate(rings) / [180.0, 90.0], -1, 1) * 32767
        arrays[key] = np.round(pts).astype(np.int16)
        arrays[key + "_n"] = np.asarray([len(r) for r in rings], dtype=np.int32)
        print(key, len(rings), "parts", len(pts), "points")
    np.savez_compressed(OUT, **arrays)
    print("wrote", OUT.name, OUT.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
