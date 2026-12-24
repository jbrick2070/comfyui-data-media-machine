"""Make Santa's trip around the world: one report in Santa mode per stop, in one folder.

Start ComfyUI first (with this pack installed and the voice fetched), then:

    python scripts/dmm_santa_route.py --comfy-root C:\\ComfyUI --out C:\\SantaRoute

The stops are put in the order in which midnight at the end of December 24 reaches them, so
the trip runs west from the islands of the date line to Hawaii.  The files are numbered in
that order ("01_apia.mp4") and dated in that order too, for players that sort a folder by date.
A stop that is already there is not made again: start the script once more to fill gaps.

Reports with pictures from a camera owner in ``NOT_TO_SHOW`` stay out of the folder, because
their terms for a public showing are not known.  The script talks to ComfyUI on 127.0.0.1;
a stop of your own that is not in the pack's table of places is looked up online, as in DMM Locate.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import unicodedata
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dmm_soak import check_report, run_one  # noqa: E402
from dmm_workflows import SANTA, api_prompt, load_pack  # noqa: E402

STOPS = (
    "Apia, WS", "Nuku'alofa, TO", "Auckland, NZ", "Suva, FJ", "Sydney, AU", "Kyoto, JP", "Manila, PH", "Singapore",
    "Hue, VN", "Kathmandu, NP", "Panjim, IN", "Tbilisi, GE", "Moscow, RU", "Nairobi, KE", "Damascus, SY",
    "Rovaniemi, FI", "Helsinki, FI", "Athens, GR", "Cape Town, ZA", "Krakow, PL", "Budapest, HU", "Stockholm, SE",
    "Vienna, AT", "Prague, CZ", "Copenhagen, DK", "Rome, IT", "Nuremberg, DE", "Oslo, NO", "Geneva, CH",
    "Amsterdam, NL", "Lagos, NG", "Paris, FR", "Madrid, ES", "Timbuktu, ML", "Edinburgh, GB", "Dublin, IE",
    "Lisbon, PT", "Reykjavik, IS", "Nuuk, GL", "Rio de Janeiro, BR", "Ushuaia, AR", "Santiago, CL", "San Juan, PR",
    "New York City, US", "Quebec, CA", "Cusco, PE", "Santa Marta, CO", "New Orleans, US", "Duluth, US", "Oaxaca, MX",
    "Santa Fe, US", "Seattle, US", "Fairbanks, US", "Honolulu, US",
)
NOT_TO_SHOW = ("Caltrans", "TfL")


def route(places, year: int) -> list[dict]:
    """The stops as {place, name, midnight}, in the order midnight gets there, east to west within an hour."""
    pack = load_pack()
    from importlib import import_module

    geo, sun = (import_module("%s.dmm.%s" % (pack.__name__, part)) for part in ("geo", "sun"))
    if sun._zone("Pacific/Apia") is timezone.utc:
        raise SystemExit("The time zone data is missing, so the order of the stops is unknown. "
                         "Run: \"%s\" -m pip install tzdata" % sys.executable)
    stops = []
    for place in places:
        loc = geo.locate(place)
        midnight = datetime(year, 12, 25, tzinfo=sun._zone(loc.get("timezone") or "UTC")).timestamp()
        ahead = midnight < datetime(year, 12, 24, 13, tzinfo=timezone.utc).timestamp()
        east = loc["lon"] % 360 if ahead else loc["lon"]          # Samoa lies east of New Zealand, past the date line
        stops.append({"place": place, "name": loc["name"], "midnight": midnight, "east": east})
    return sorted(stops, key=lambda stop: (stop["midnight"], -stop["east"]))


def file_name(number: int, name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    return "%02d_%s.mp4" % (number, re.sub(r"[^a-z0-9]+", "_", plain).strip("_") or "stop")


def owners_not_to_show(manifest: dict) -> list[str]:
    if not manifest.get("credits"):
        return ["an owner the report does not name"]
    credits = " ".join(map(str, manifest["credits"]))
    return [owner for owner in NOT_TO_SHOW if owner.lower() in credits.lower()]


def put(report: Path, target: Path, date: float) -> None:
    """Into the folder in one step, so that a player watching it never opens half a file.  The captions go first."""
    if report.with_suffix(".srt").is_file():
        shutil.copyfile(report.with_suffix(".srt"), target.with_suffix(".srt"))
    else:
        target.with_suffix(".srt").unlink(missing_ok=True)       # left by a copy that was cut off
    part = target.with_suffix(".part")
    shutil.copyfile(report, part)
    os.utime(part, (date, date))
    os.replace(part, target)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="One Santa report per stop around the world, in one folder")
    ap.add_argument("--comfy-root", type=Path, required=True, help="ComfyUI folder (holds output/)")
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--out", type=Path, required=True, help="folder for the numbered videos")
    ap.add_argument("--places", type=Path, help="text file with your own stops, one a line")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per report")
    ap.add_argument("--plan", action="store_true", help="only print the route")
    args = ap.parse_args(argv)

    places = STOPS
    if args.places:
        places = [line.strip() for line in args.places.read_text(encoding="utf-8").splitlines() if line.strip()]
    year = datetime.now(timezone.utc).year
    stops = route(places, year)
    first = datetime(year, 12, 24, tzinfo=timezone.utc).timestamp()
    if not args.plan:
        args.out.mkdir(parents=True, exist_ok=True)
    missing = 0
    for number, stop in enumerate(stops, 1):
        target = args.out / file_name(number, stop["name"])
        when = datetime.fromtimestamp(stop["midnight"], timezone.utc).strftime("%d %b %H:%M UTC")
        if args.plan or target.is_file():
            print("%-34s midnight %s%s" % (target.name, when, "" if args.plan else "  already there"), flush=True)
            continue
        started = time.time()
        try:
            res = run_one(args.port, api_prompt(SANTA, stop["place"], number), args.timeout)
        except (urllib.error.URLError, OSError) as exc:
            res = {"ok": False, "error": "no answer from ComfyUI (%s)" % type(exc).__name__}
        problem = "" if res.get("ok") else res.get("error") or "no report"
        if not problem:
            report = args.comfy_root / "output" / res["report"]
            problem = "; ".join(check_report(args.comfy_root, res["report"]))
            if not problem:
                owners = owners_not_to_show(json.loads(report.with_suffix(".json").read_text(encoding="utf-8")))
                problem = "left out: pictures from " + ", ".join(owners) if owners else ""
        if not problem:
            put(report, target, first + 60 * number)
        missing += bool(problem)
        print("%-34s midnight %s  %4.0f s  %s" % (target.name, when, time.time() - started, problem or "ok"), flush=True)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
