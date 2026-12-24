"""Distiller: a Bundle in, short spoken facts out.

Every fact is one sentence built only from lane data, so each number in the
narration can be traced to a source. Units follow the audience: degrees
Fahrenheit and mph in the US, Celsius and mph in the UK, Celsius and km/h
elsewhere. A lane that is unavailable is simply not mentioned; a stale lane
is said to be older.
"""
from __future__ import annotations

import random
from datetime import datetime, timezone

from . import geo, sun
from .contracts import LIVE, MOVE_DRAW, MOVE_FILM, SRC_CAMERA, SRC_SATELLITE, SRC_SYNTHETIC, STALE, Bundle, Script
from .llm.number_check import extract_numbers

COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
SPOKEN_CONDITION = {"clear sky": "clear", "mainly clear": "mostly clear", "overcast": "overcast",
                    "no weather reported": "dry"}
AQI_BANDS = [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"), (200, "unhealthy"),
             (300, "very unhealthy"), (10_000, "hazardous")]


def _units(country: str) -> tuple[str, str]:
    if country in ("US", "LR", "MM", "PR", "GU", "VI", "AS", "MP"):
        return "F", "mph"
    if country == "GB":
        return "C", "mph"
    return "C", "kmh"


def _temp(c: float, unit: str) -> str:
    n = round(c * 9 / 5 + 32) if unit == "F" else round(c)
    return f"{n} degree{'' if abs(n) == 1 else 's'}"


def _speed(kmh: float, unit: str) -> str:
    return f"{round(kmh / 1.609)} miles per hour" if unit == "mph" else f"{round(kmh)} kilometres per hour"


def _clock(dt: datetime) -> str:
    h = dt.hour % 12 or 12
    return f"{h}:{dt.minute:02d} {'AM' if dt.hour < 12 else 'PM'}"


def _lane(bundle: Bundle, name: str) -> dict | None:
    lane = bundle["lanes"].get(name)
    if not lane or lane["status"] not in (LIVE, STALE):
        return None
    return lane


def _local_now(bundle: Bundle, now: float) -> datetime:
    zone = sun._zone(bundle["location"].get("timezone", "UTC"))
    return datetime.fromtimestamp(now, timezone.utc).astimezone(zone)


def friendly_line(weather: dict, air: dict, unit: str, golden: bool, seed: int) -> str:
    """One warm, number-free line driven by the data."""
    rng = random.Random(seed)  # noqa: S311 -- choosing a phrase, not security
    cond = (weather.get("condition") or "").lower()
    t = weather.get("temp_c")
    options = []
    if any(w in cond for w in ("rain", "drizzle", "shower")):
        options += ["Keep an umbrella close.", "A good day for a warm drink and a window seat."]
    if "snow" in cond:
        options += ["Watch your step out there.", "Bundle up and take it slow."]
    if "thunder" in cond:
        options += ["Best to stay indoors until the storm passes."]
    if (air.get("uv_index") or 0) >= 6:
        options += ["Sunscreen is a good idea today."]
    if (air.get("us_aqi") or 0) > 100:
        options += ["If you are sensitive to air quality, keep outdoor effort light."]
    if golden:
        options += ["Golden hour is close, if you can catch it."]
    if t is not None and t >= 30:
        options += ["Stay hydrated out there."]
    if t is not None and t <= 2:
        options += ["Layer up before you head out."]
    if (weather.get("wind_kmh") or 0) >= 40:
        options += ["Hold on to your hat."]
    if not options:
        options = ["A calm moment to look around.", "That is all for now."]
    return rng.choice(options)


def _ground_line(g: dict) -> str:
    """The land and the sea floor around the place, "" when there is nothing to tell.
    "About", because the open heights read a little low."""
    from .ground import LOW_COAST_M, about

    reach, high, low, deep = g["radius_km"], g.get("highest_m"), g.get("lowest_m"), about(g.get("deepest_m") or 0)
    if high is None:
        down = about(-g["here_m"]) or deep
        deeper = f", and about {deep:,} at its deepest within {reach} kilometres" if deep >= 1.05 * down else ""
        return f"Below the surface, the sea floor lies about {down:,} metres down{deeper}." if down else ""
    top, bottom = about(high), about(low)
    if deep >= 20 and high < LOW_COAST_M:
        return (f"The land here is low, and within {reach} kilometres the sea floor drops to about {deep:,} metres "
                "below the surface.")
    if deep >= 20:
        return (f"Within {reach} kilometres, the land rises to about {top:,} metres "
                f"and the sea floor drops to about {deep:,} metres below the surface.")
    if top <= 0:
        return f"All the land within {reach} kilometres lies below sea level, by up to about {-bottom:,} metres."
    if bottom <= -10:
        return (f"Within {reach} kilometres, the land runs from about {-bottom:,} metres below sea level "
                f"to about {top:,} metres above it.")
    if high - low < 60 or bottom <= 0:
        return f"Within {reach} kilometres, the land rises no higher than about {top:,} metres above sea level."
    return f"Within {reach} kilometres, the land climbs from about {bottom:,} to about {top:,} metres above sea level."


def place_line(bundle: Bundle, now: float) -> str:
    loc, local = bundle["location"], _local_now(bundle, now)
    if loc.get("source") == "coordinates" and not loc.get("country"):
        where = (f"the open ocean, {abs(loc['lat']):.1f} degrees {'north' if loc['lat'] >= 0 else 'south'}, "
                 f"{abs(loc['lon']):.1f} degrees {'east' if loc['lon'] >= 0 else 'west'}")
    elif not loc.get("country"):
        where = loc["name"]
    else:
        where = f"{loc['name']}, {geo.country_name(loc['country'])}"
    return f"This is {where}. It is {local.strftime('%A, %B')} {local.day}, {_clock(local)} local time."


def weather_lines(bundle: Bundle, brief: bool = False) -> list[str]:
    """The weather now; ``brief`` keeps to the temperature and the sky."""
    unit_t, unit_v = _units(bundle["location"].get("country", ""))
    w = _lane(bundle, "weather")
    weather = (w or {}).get("data") or {}
    if not w or weather.get("temp_c") is None:
        return []
    old = " in the latest report" if w["status"] == STALE else ""
    cond = weather.get("condition") or "quiet"
    line = f"It is {_temp(weather['temp_c'], unit_t)} and {SPOKEN_CONDITION.get(cond, cond)}{old}"
    if brief:
        return [line + "."]
    if weather.get("feels_c") is not None and abs(weather["feels_c"] - weather["temp_c"]) >= 3:
        line += f", feeling like {_temp(weather['feels_c'], unit_t)}"
    facts = [line + "."]
    if weather.get("wind_kmh") is not None and weather["wind_kmh"] >= 5:
        d = weather.get("wind_dir_deg")
        frm = f" from the {COMPASS[int((d % 360) / 45 + 0.5) % 8]}" if isinstance(d, (int, float)) else ""
        gust = ""
        if weather.get("gust_kmh") and weather["gust_kmh"] >= weather["wind_kmh"] + 15:
            gust = f", gusting to {_speed(weather['gust_kmh'], unit_v)}"
        facts.append(f"Wind{frm} at {_speed(weather['wind_kmh'], unit_v)}{gust}.")
    if weather.get("humidity_pct") is not None:
        facts.append(f"Humidity is {round(weather['humidity_pct'])}%.")
    return facts


def alert_lines(bundle: Bundle, far_ones: bool = True) -> list[str]:
    """Warnings; without ``far_ones`` a green alert more than 300 km away is left out."""
    facts = []
    al = _lane(bundle, "alerts")
    if al and al["data"].get("count"):
        first = al["data"]["alerts"][0]
        n = al["data"]["count"]
        facts.append(f"{n} weather alert{'s are' if n != 1 else ' is'} active, including a {first['event'].lower()}.")
    hz = _lane(bundle, "hazards")
    if hz and hz["data"].get("count"):
        e = hz["data"]["events"][0]
        if far_ones or e["alert"].lower() != "green" or e["distance_km"] <= 300:
            facts.append(f"GDACS lists a {e['alert'].lower()} alert {e['type']}, {e['distance_km']} kilometres away.")
    return facts


def picture_lines(shots: list) -> list[str]:
    """Where the pictures come from."""
    if any(s["source_kind"] == SRC_CAMERA for s in shots):
        facts = ["The street pictures come from public cameras nearby."]
    elif any(s["source_kind"] == SRC_SYNTHETIC and s.get("motion") == MOVE_DRAW for s in shots):
        facts = ["There is no live camera nearby, so the last 24 hours are drawn from the data."]
    else:
        facts = ["There is no live camera nearby, so the pictures are drawn from the data."]
    film = next((s["film"] for s in shots if s["source_kind"] == SRC_SATELLITE and s.get("motion") == MOVE_FILM), None)
    if film:
        facts.append("From above, satellite pictures show the last "
                     + (f"{len(film['times'])} days." if film["clock"] == "day" else "24 hours."))
    return facts


def distill(bundle: Bundle, now: float, shots: list | None = None, seed: int = 0) -> list[str]:
    loc = bundle["location"]
    unit_t, unit_v = _units(loc.get("country", ""))
    local = _local_now(bundle, now)
    facts = [place_line(bundle, now), *weather_lines(bundle)]
    weather = (_lane(bundle, "weather") or {}).get("data") or {}

    h = _lane(bundle, "hours")
    past = [c for t, c in zip((h or {}).get("data", {}).get("time") or [], (h or {}).get("data", {}).get("temp_c") or [])
            if c is not None and now - 86400 <= t <= now]
    if len(past) >= 20:
        low, high = _temp(min(past), unit_t), _temp(max(past), unit_t)
        facts.append(f"Over the last 24 hours the temperature stayed close to {low}." if low == high else
                     f"Over the last 24 hours the temperature ranged from {low} to {high}.")

    a = _lane(bundle, "air")
    air = (a or {}).get("data") or {}
    if air.get("us_aqi") is not None:
        band = next(name for top, name in AQI_BANDS if air["us_aqi"] <= top)
        facts.append(f"The air quality index is {round(air['us_aqi'])}, {band}.")
    if air.get("uv_index") is not None and weather.get("is_day") is not False and air["uv_index"] >= 3:
        facts.append(f"The UV index is {round(air['uv_index'])}.")

    m = _lane(bundle, "marine")
    sea = (m or {}).get("data") or {}
    if sea.get("wave_m") is not None:
        line = f"Offshore, waves are {sea['wave_m']:.1f} metres"
        if sea.get("sea_temp_c") is not None:
            line += f" and the sea is {_temp(sea['sea_temp_c'], unit_t)}"
        facts.append(line + ".")

    q = _lane(bundle, "quakes")
    if q:
        qd = q["data"]
        if qd.get("count"):
            big = qd["largest"]
            n = qd["count"]
            facts.append(f"{n} earthquake{'s' if n != 1 else ''} of magnitude 2.5 or more within {qd['radius_km']} "
                         f"kilometres this week; the largest was magnitude {big['mag']:.1f}, {big['place']}.")
        else:
            facts.append(f"No earthquakes of magnitude 2.5 or more within {qd.get('radius_km', 0)} kilometres this week.")

    facts += alert_lines(bundle)

    fl = _lane(bundle, "flights")
    if fl and fl["data"].get("count"):
        fd = fl["data"]
        one = fd["count"] == 1
        line = f"{fd['count']} aircraft {'is' if one else 'are'} flying within {fd['radius_km']} kilometres"
        if fd.get("highest"):
            line += f"{', at' if one else '; the highest is at'} {fd['highest']['alt_ft']:,} feet"
        facts.append(line + ".")

    sd = sun.sun_day(loc["lat"], loc["lon"], loc.get("timezone", "UTC"), local)
    golden = False
    if sd.state == "polar_night":
        facts.append("The sun does not rise here today.")
    elif sd.state == "polar_day":
        facts.append("The sun does not set here today.")
    else:
        nxt = sun.next_event(loc["lat"], loc["lon"], loc.get("timezone", "UTC"), local)
        if nxt:
            name, ev = nxt
            mins = int((ev - local).total_seconds() // 60)
            when = f"in {mins} minutes" if mins < 120 else f"at {_clock(ev)}"
            facts.append(f"{'Sunset' if name == 'sunset' else 'Sunrise'} is {when}.")
            golden = name == "sunset" and mins <= 60

    if shots is not None:
        facts += picture_lines(shots)

    g = _lane(bundle, "ground")        # near the end, when the ground is cut open on screen
    if g and (line := _ground_line(g["data"])):
        facts.append(line)
    facts.append(friendly_line(weather, air, unit_t, golden, seed))
    return facts


def build_script(facts: list[str], narration: str, rewritten: bool) -> Script:
    numbers = []
    for f in facts:
        for n in extract_numbers(f):
            if n not in numbers:
                numbers.append(n)
    return Script(facts=facts, narration=narration, rewritten=rewritten, numbers=numbers)
