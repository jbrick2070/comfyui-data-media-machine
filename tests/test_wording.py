"""Every sentence a report can speak, from possible data for a place in every country: is it proper English?

Real data met on December 24, 2026 said "a extreme cold warning"; no recorded answer had one.
"""
from __future__ import annotations

import random
import re
from datetime import datetime, timezone

import pytest

from dmm import distill, geo, santa
from dmm.contracts import MOVE_DRAW, MOVE_FILM, SANTA_NOW, SANTA_OLD, SRC_CAMERA, SRC_SATELLITE, SRC_SYNTHETIC
from dmm.providers.feeds import WMO_CODES

#: What each number of a lane can be, the odd ones first of all.
WEATHER = {
    "temp_c": [None, -40, -17.4, -1, 0, 0.6, 1, 20, 45], "feels_c": [None, -20, 1, 40], "wind_kmh": [None, 0, 1.6, 5, 60],
    "condition": [*WMO_CODES.values(), "", "unknown", "no weather reported", "haze"], "wind_dir_deg": [None, 0, 200, 359],
    "gust_kmh": [None, 95], "humidity_pct": [None, 1, 100], "is_day": [None, True, False], "cloud_pct": [None, 90],
    "snow_m": [None, 0.004, 0.01, 0.026, 1.2],
}
AIR = {"us_aqi": [None, 0, 1, 110, 400], "uv_index": [None, 0, 3, 11]}
SEA = {"wave_m": [None, 0, 0.04, 0.05, 0.3, 4.2], "sea_temp_c": [None, 1, 17]}
GROUND = {"radius_km": [40], "highest_m": [None, 0, 3, 900], "lowest_m": [-400, 0, 3], "deepest_m": [None, 1, 25, 6000], "here_m": [-30]}
EVENTS = ["Extreme Cold Warning", "Air Quality Alert", "Winter Storm Warning", "Urban And Small Stream Flood Advisory", ""]
QUAKES = ["12 km NNE of Cabazon, CA", "south of the Fiji Islands", ""]
#: A place's own name may break these rules ("Pago Pago", "An Nafud"), so it is taken out first.
RULES = {
    "a before a vowel": r"\b[Aa] [aeio]\w", "an before a consonant": r"\b[Aa]n (?!hour)[^aeiou\W]", "a word twice": r"\b(\w+) \1\b",
    "stray signs": r" [,.;:]|  |,,|\.\.|[,;:] ?\.|\bNone\b|\bnan\b|[{}]|%s",
    "one of many": r"(?<![\d.,])1 (?:miles|hours|minutes|degrees|kilometres|feet|inches|centimetres|days|earthquakes|weather alerts|aircraft are)\b",
    "many of one": r"(?<![\d.,])(?:0|[2-9]|[1-9]\d+) (?:mile|hour|minute|degree|kilometre|foot|inch|centimetre|day|earthquake|weather alert|aircraft is)\b",
    "nothing counted": r"(?<![\d.,])0(?:\.0)? (?:hours|minutes|miles|kilometres|centimetres|inches|feet|metres|aircraft)\b",
    "no sentence": r"^[a-z]|[^.!?]$",
}


def _some(rng, choices: dict) -> dict:
    return {name: rng.choice(values) for name, values in choices.items()}


def _bundle(rng, loc: dict, now: float) -> dict:
    count, flying = rng.choice([1, 2, 30]), rng.choice([0, 1, 80])
    lanes = {
        "weather": _some(rng, WEATHER), "air": _some(rng, AIR), "marine": _some(rng, SEA), "ground": _some(rng, GROUND),
        "quakes": {"count": rng.choice([0, count]), "radius_km": 300, "largest": {"mag": 4.0, "place": rng.choice(QUAKES)}},
        "alerts": {"count": count, "alerts": [{"event": rng.choice(EVENTS)}]},
        "hazards": {"count": 1, "events": [{"alert": rng.choice(["Green", "Orange", "Red"]), "type": "flood", "distance_km": rng.choice([0, 1, 2, 211])}]},
        "flights": {"count": flying, "radius_km": rng.choice([1, 50]), "highest": rng.choice([None, {"alt_ft": 38000}])},
        "hours": {"time": [now - 86400 + 3600 * i for i in range(48)], "temp_c": [rng.choice([1, 5]) for _ in range(48)]},
    }
    return {"run_id": "", "location": loc, "credits": [], "created_at": now,
            "lanes": {name: {"status": rng.choice(["live", "stale"]), "data": data} for name, data in lanes.items() if rng.random() < 0.7}}


def _shots(rng, now: float) -> list:
    days = {"clock": "day", "times": [now - 86400 * rng.choice([1, 9]), now]}
    return rng.choice([
        [{"source_kind": SRC_CAMERA, "label": ""}], [{"source_kind": SRC_SYNTHETIC, "motion": MOVE_DRAW, "label": ""}],
        [{"source_kind": SRC_SATELLITE, "motion": MOVE_FILM, "label": "gold trail", "film": days}],
        [{"source_kind": SRC_SYNTHETIC, "motion": MOVE_DRAW, "label": "", "ai": {"setting": geo.TOWN}}]])


def _faults(loc: dict, lines: list) -> list:
    land = geo.country_name(loc["country"]) if loc.get("country") else ""
    out = []
    for line in lines:
        bare = line.replace(loc["name"], "Oslo")
        out += [(why, line) for why, rule in RULES.items() if re.search(rule, bare.replace(land, "Norway") if land else bare)]
    return out + [("stray space", land)] * (land != land.strip())


@pytest.mark.parametrize("part", range(4))
def test_every_sentence_is_proper_english(part):
    rng = random.Random(part)  # noqa: S311 -- choosing test data, not security
    places: dict = {}
    for place in geo.places():
        places.setdefault(place.country, []).append(place)
    faults = []
    for country in sorted(places)[part::4]:
        place = rng.choice(places[country])
        loc = geo.locate("%.3f, %.3f" % (rng.uniform(-89, 89), rng.uniform(-180, 180)) if rng.random() < 0.1 else "%s, %s" % (place.name, country),
                         allow_online=False)
        day = rng.choice([(2026, 12, 6), (2026, 12, 13), (2026, 12, 24), (2027, 1, 5), (2027, 6, 21)])
        now = datetime(*day, rng.randrange(24), rng.randrange(60), tzinfo=timezone.utc).timestamp()
        bundle = _bundle(rng, loc, now)
        shots = _shots(rng, now)
        lines = distill.distill(bundle, now, shots, part)
        bundle["santa"] = santa.plan(bundle, rng.choice([SANTA_NOW, SANTA_OLD]), now, use_map=False)
        faults += _faults(loc, lines + santa.story(bundle, now, shots, part))
    assert not faults, faults[:5]


@pytest.mark.parametrize(("seconds", "said"), [(30, "in less than a minute."), (90, "in 1 minute."), (150, "in 2 minutes.")])
def test_a_sunset_that_is_almost_here(seconds, said, monkeypatch):
    from datetime import timedelta

    monkeypatch.setattr(distill.sun, "next_event", lambda _lat, _lon, _zone, local: ("sunset", local + timedelta(seconds=seconds)))
    now = datetime(2026, 12, 24, 12, tzinfo=timezone.utc).timestamp()
    facts = distill.distill({"location": geo.locate("Oslo", allow_online=False), "lanes": {}}, now)
    assert "Sunset is " + said in facts


def test_a_night_of_an_hour_and_a_calm_sea():
    loc = geo.locate("Akureyri", allow_online=False)
    short = santa._night_line(loc, datetime(2027, 6, 21, 12, tzinfo=timezone.utc))
    assert "there is " in short and "hours" not in short, short
    lanes = {"marine": {"status": "live", "data": {"wave_m": 0.0, "sea_temp_c": 9}},
             "quakes": {"status": "live", "data": {"count": 1, "radius_km": 300, "largest": {"mag": 3.1, "place": ""}}}}
    facts = distill.distill({"location": loc, "lanes": lanes}, 1798000000.0)
    assert "Offshore, the sea is calm and 9 degrees." in facts
    assert "1 earthquake of magnitude 2.5 or more within 300 kilometres this week: magnitude 3.1." in facts
