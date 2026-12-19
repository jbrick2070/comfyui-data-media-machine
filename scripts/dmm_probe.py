"""Probe every DMM provider live and report which ones answer (dev-only).

Run on your own PC before a release, and weekly in CI against fixtures:

    python scripts/dmm_probe.py                 # live: one line per provider
    python scripts/dmm_probe.py --record tests/fixtures/net   # also save responses
    python scripts/dmm_probe.py --replay tests/fixtures/net   # offline, from fixtures

Exit code 0 when every lane has at least one provider answering.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from dmm import geo, net  # noqa: E402
from dmm.contracts import UNAVAILABLE  # noqa: E402
from dmm.gather import gather  # noqa: E402
from dmm.providers import base  # noqa: E402

#: Ten places on six continents plus open ocean (the Sprint 1 fixture set).
PLACES = [
    "Los Angeles, US", "Reykjavik, IS", "Nairobi, KE", "Ushuaia, AR", "0, -160",
    "Singapore", "London, GB", "Helsinki, FI", "Tokyo, JP", "Sydney, AU",
]


def probe_providers() -> int:
    """One live call per provider at a place it covers."""
    la = geo.locate("Los Angeles, US", allow_online=False)
    rk = geo.locate("Reykjavik, IS", allow_online=False)
    coast = geo.locate("Santa Monica, US", allow_online=False)
    failures = 0
    for prov in base.all_providers():
        loc = coast if prov.lane == "marine" else (la if prov.covers(la) else rk)
        t = time.time()
        try:
            lane = prov.fetch(loc)
            ok = lane["status"] != UNAVAILABLE
            note = lane["error"] or "ok"
        except Exception as exc:
            ok, note = False, str(exc)[:120]
        failures += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {prov.lane:8} {prov.id:22} {time.time() - t:5.1f}s  {note}")
        time.sleep(1.1)  # adsb.fi asks for at most one request a second
    return failures


def run_places(places: list[str]) -> int:
    worst = 0
    for text in places:
        loc = geo.locate(text, allow_online=False)
        b = gather(loc)
        dead = [k for k, v in b["lanes"].items() if v["status"] == UNAVAILABLE]
        print(f"{loc['name']:28} live/stale {len(b['lanes']) - len(dead)}/{len(b['lanes'])}  unavailable: {', '.join(dead) or '-'}")
        worst = max(worst, len(dead))
        time.sleep(1.1)
    return worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", metavar="DIR", help="save live responses as fixtures")
    ap.add_argument("--replay", metavar="DIR", help="answer from fixtures, no network")
    ap.add_argument("--places-only", action="store_true")
    args = ap.parse_args()
    if args.record:
        net.set_replay(args.record, "record")
    elif args.replay:
        net.set_replay(args.replay, "replay")
        meta = Path(args.replay) / "_recorded_at.json"
        if meta.exists():
            with open(meta, encoding="utf-8") as fh:
                frozen = json.load(fh)["unix"]
            base.set_clock_for_tests(lambda: frozen)
    failures = 0 if args.places_only else probe_providers()
    print()
    run_places(PLACES)
    if args.record:
        with open(Path(args.record) / "_recorded_at.json", "w", encoding="utf-8") as fh:
            json.dump({"unix": time.time(), "places": PLACES}, fh, indent=1)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
