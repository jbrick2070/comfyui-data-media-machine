"""Build the bundled offline place table from GeoNames (dev-only, not shipped).

Downloads cities15000.zip, admin1CodesASCII.txt and countryInfo.txt from
download.geonames.org and writes:

  dmm/data/places.tsv.gz   name, ascii name, lat, lon, country, admin1 code,
                           population, time zone (one city per line)
  dmm/data/admin1.tsv      "CC.code" -> region name
  dmm/data/countries.tsv   ISO2, ISO3, country name

GeoNames data is CC BY 4.0; the pack credits it on screen and in the README.

Usage:  python scripts/dmm_build_geonames.py
"""
from __future__ import annotations

import gzip
import io
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from dmm import net  # noqa: E402

HOST = ("download.geonames.org",)
BASE = "https://download.geonames.org/export/dump/"
OUT = REPO / "dmm" / "data"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cities_zip = net.fetch(BASE + "cities15000.zip", allowed_hosts=HOST, max_bytes=40_000_000, timeout=120).body
    with zipfile.ZipFile(io.BytesIO(cities_zip)) as zf:
        raw = zf.read("cities15000.txt").decode("utf-8")
    rows = []
    for line in raw.splitlines():
        f = line.split("\t")
        if len(f) < 18:
            continue
        name, ascii_name = f[1], f[2]
        lat, lon = round(float(f[4]), 4), round(float(f[5]), 4)
        country, admin1, pop, tz = f[8], f[10], int(f[14] or 0), f[17]
        rows.append((name, ascii_name, f"{lat}", f"{lon}", country, admin1, str(pop), tz))
    rows.sort(key=lambda r: -int(r[6]))
    text = "\n".join("\t".join(r) for r in rows) + "\n"
    with gzip.GzipFile(OUT / "places.tsv.gz", "wb", mtime=0) as gz:
        gz.write(text.encode("utf-8"))

    admin = net.fetch(BASE + "admin1CodesASCII.txt", allowed_hosts=HOST, timeout=60).text()
    with open(OUT / "admin1.tsv", "w", encoding="utf-8", newline="\n") as fh:
        for line in admin.splitlines():
            f = line.split("\t")
            if len(f) >= 2:
                fh.write(f"{f[0]}\t{f[1]}\n")

    countries = net.fetch(BASE + "countryInfo.txt", allowed_hosts=HOST, timeout=60).text()
    with open(OUT / "countries.tsv", "w", encoding="utf-8", newline="\n") as fh:
        for line in countries.splitlines():
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) >= 5:
                fh.write(f"{f[0]}\t{f[1]}\t{f[4]}\n")
    print(f"{len(rows)} places written to {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
