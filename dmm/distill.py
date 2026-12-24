"""Distiller: a Bundle in, short spoken facts out.

Every fact is one sentence built only from lane data, so each number in the
narration can be traced to a source. Units follow the audience: degrees
Fahrenheit and mph in the US, Celsius and mph in the UK, Celsius and km/h
elsewhere. A lane that is unavailable is simply not mentioned; a stale lane
is said to be older.
"""
from __future__ import annotations

import random
import re
from datetime import datetime, timezone

from . import geo, sun
from .contracts import LIVE, MOVE_DRAW, MOVE_FILM, SRC_CAMERA, SRC_SATELLITE, SRC_SYNTHETIC, STALE, Bundle, Script
from .films import days_shown
from .llm.number_check import extract_numbers
from .providers.feeds import rain_falls

COMPASS = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"]
SPOKEN_CONDITION = {"clear sky": "clear", "mainly clear": "mostly clear", "overcast": "overcast",
                    "no weather reported": "dry", "thunderstorm": "thunderstorms",
                    "thunderstorm with hail": "thunderstorms and hail",
                    "thunderstorm with heavy hail": "thunderstorms and heavy hail"}
FALLING_OR_HANGING = re.compile(r"rain|drizzle|snow|shower|hail|sleet|ice|storm|fog|mist|haze|smoke|dust|sand|ash|squall|tornado|spray")
AQI_BANDS = [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"), (200, "unhealthy"),
             (300, "very unhealthy"), (10_000, "hazardous")]


def _units(country: str) -> tuple[str, str]:
    if country in geo.IN_FEET:
        return "F", "mph"
    if country == "GB":
        return "C", "mph"
    return "C", "kmh"


def _distance(km: float, unit_v: str) -> str:
    """"50 kilometres", or "about 30 miles" where the roads are signed in miles."""
    if round(km / geo.MILE_KM if unit_v == "mph" else km) < 1:
        return f"less than a {'mile' if unit_v == 'mph' else 'kilometre'}"
    if unit_v != "mph":
        return f"{round(km)} kilometre{'' if round(km) == 1 else 's'}"
    miles = km / geo.MILE_KM
    n = round(miles) if miles < 10 else round(miles / 5) * 5 if miles < 100 else round(miles / 10) * 10
    return f"about {n:,} mile{'' if n == 1 else 's'}"


def _height(metres: float, unit_t: str) -> str:
    """The number alone, rounded, in feet where the thermometers show Fahrenheit."""
    from .ground import about

    return f"{about(metres * geo.FEET if unit_t == 'F' else metres):,}"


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
    if rain_falls(cond) and "thunder" not in cond:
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


def _ground_line(g: dict, unit_t: str = "C", unit_v: str = "kmh") -> str:
    """The land and the sea floor around the place, "" when there is nothing to tell.
    "About", because the open heights read a little low."""
    from .ground import LOW_COAST_M, about

    def say(metres):
        return _height(metres, unit_t)
    high, low, deepest = g.get("highest_m"), g.get("lowest_m"), g.get("deepest_m") or 0
    reach, high_unit, deep = _distance(g["radius_km"], unit_v), "feet" if unit_t == "F" else "metres", about(deepest)
    if high is None:
        down = -g["here_m"]
        if about(down) <= 0 < deep:
            return f"The water here is shallow, and within {reach} the sea floor drops to about {say(deepest)} {high_unit}."
        deeper = f", and about {say(deepest)} at its deepest within {reach}" if deep >= 1.05 * about(down) else ""
        return f"Below the surface, the sea floor lies about {say(down)} {high_unit} down{deeper}." if about(down) > 0 else ""
    top, bottom = about(high), about(low)
    if deep >= 20 and high < LOW_COAST_M:
        return (f"The land here is low, and within {reach} the sea floor drops to about {say(deepest)} {high_unit} "
                "below the surface.")
    if deep >= 20:
        return (f"Within {reach}, the land rises to about {say(high)} {high_unit} "
                f"and the sea floor drops to about {say(deepest)} {high_unit} below the surface.")
    if top == 0 and bottom > -10:
        return f"Within {reach}, the land lies hardly higher than the sea."
    if high <= 0:
        return f"All the land within {reach} lies below sea level, by up to about {say(-low)} {high_unit}."
    if bottom <= -10:
        above = f"about {say(high)} {high_unit} above it" if top else "the level of the sea"
        return f"Within {reach}, the land runs from about {say(-low)} {high_unit} below sea level to {above}."
    if high - low < 60 or bottom <= 0:
        return f"Within {reach}, the land rises no higher than about {say(high)} {high_unit} above sea level."
    return f"Within {reach}, the land climbs from about {say(low)} to about {say(high)} {high_unit} above sea level."


def place_line(bundle: Bundle, now: float) -> str:
    loc, local = bundle["location"], _local_now(bundle, now)
    here, name = geo.setting_of(loc), loc["name"]
    if loc.get("source") == "coordinates" and not loc.get("country"):
        where = (f"{'the open ocean' if here == geo.WATER else 'a spot far from any town'}, "
                 f"{abs(loc['lat']):.1f} degrees {'north' if loc['lat'] >= 0 else 'south'}, "
                 f"{abs(loc['lon']):.1f} degrees {'east' if loc['lon'] >= 0 else 'west'}")
    elif not loc.get("country") or geo.country_name(loc["country"]) == name:       # Singapore is both
        where = name
    elif loc["country"] == "US" and here == geo.TOWN and loc.get("admin1") and loc["admin1"] != name:
        where = f"{name}, {loc['admin1']}"                    # there are dozens of Springfields
    else:                                    # "This is open water near Labasa, Fiji."
        where = f"{name if here == geo.TOWN else name[0].lower() + name[1:]}, {geo.country_name(loc['country'])}"
    return f"This is {where}. It is {local.strftime('%A, %B')} {local.day}, {_clock(local)} local time."


def _snow_line(depth_m: float | None, unit_t: str) -> str:
    """The snow on the ground, "" when there is none to speak of."""
    cm = (depth_m or 0) * 100
    if cm < 1:
        return ""
    deep, name = (round(cm / 2.54), "inch") if unit_t == "F" else (round(cm), "centimetre")
    if deep < 2:
        return "A thin layer of snow covers the ground."
    return f"About {deep} {name}{'es' if name == 'inch' else 's'} of snow cover the ground."


_USGS_PLACE = re.compile(r"^(\d+) km ([NESW]{1,3}) of ")
_LETTERS = {"N": "north", "E": "east", "S": "south", "W": "west"}


def _quake_place(place: str, unit_v: str) -> str:
    """The USGS writes "12 km NNE of Cabazon, CA"; a voice says "12 kilometres north-northeast of Cabazon, CA"."""
    def spoken(m):
        words = [_LETTERS[c] for c in m[2]]
        way = "".join(words) if len(words) < 3 else f"{words[0]}-{words[1]}{words[2]}"
        return f"{_distance(int(m[1]), unit_v)} {way} of "
    return _USGS_PLACE.sub(spoken, place)


def _sky(condition: str) -> str:
    """" and overcast" or " with light snow", "" when nobody can tell."""
    said = SPOKEN_CONDITION.get(condition, condition)
    if not said or said == "unknown":
        return ""
    return f" {'with' if FALLING_OR_HANGING.search(said) else 'and'} {said}"


def weather_lines(bundle: Bundle, brief: bool = False) -> list[str]:
    """The weather now; ``brief`` keeps to the temperature, the sky and the snow."""
    unit_t, unit_v = _units(bundle["location"].get("country", ""))
    w = _lane(bundle, "weather")
    weather = (w or {}).get("data") or {}
    if not w or weather.get("temp_c") is None:
        return []
    old = " in the latest report" if w["status"] == STALE else ""
    line = f"It is {_temp(weather['temp_c'], unit_t)}{_sky(weather.get('condition') or '')}{old}"
    snow = [s for s in [_snow_line(weather.get("snow_m"), unit_t)] if s]
    if brief:
        return [line + ".", *snow]
    if weather.get("feels_c") is not None and abs(weather["feels_c"] - weather["temp_c"]) >= 3:
        line += f", feeling like {_temp(weather['feels_c'], unit_t)}"
    facts = [line + ".", *snow]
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


def _a(words: str) -> str:
    """"an extreme cold warning", "a gale warning"."""
    return f"{'an' if words[:1].lower() in tuple('aeiou') else 'a'} {words}"


def alert_lines(bundle: Bundle, far_ones: bool = True) -> list[str]:
    """Warnings; without ``far_ones`` a green alert more than 300 km away is left out."""
    facts = []
    al = _lane(bundle, "alerts")
    if al and al["data"].get("count"):
        event = al["data"]["alerts"][0]["event"].lower()
        n = al["data"]["count"]
        which = "" if not event else f": {_a(event)}" if n == 1 else f", including {_a(event)}"
        facts.append(f"{n} weather alert{'s are' if n != 1 else ' is'} active{which}.")
    hz = _lane(bundle, "hazards")
    if hz and hz["data"].get("count"):
        e = hz["data"]["events"][0]
        if far_ones or e["alert"].lower() != "green" or e["distance_km"] <= 300:
            unit_v = _units(bundle["location"].get("country", ""))[1]
            facts.append(f"GDACS lists {_a(e['alert'].lower())} alert {e['type']}, {_distance(e['distance_km'], unit_v)} away.")
    return facts


def picture_lines(shots: list) -> list[str]:
    """Where the pictures come from."""
    if any(s["source_kind"] == SRC_CAMERA for s in shots):
        facts = ["The street pictures come from public cameras nearby."]
    elif any(s["source_kind"] == SRC_SYNTHETIC and s.get("motion") == MOVE_DRAW for s in shots):
        facts = ["There is no live camera nearby, so the last 24 hours are drawn from the data."]
    else:
        facts = ["There is no live camera nearby, so the pictures are drawn from the data."]
    painted = [s["ai"] for s in shots if s.get("ai")]
    if painted:
        # True as well when a picture could not be made and the drawing is shown instead.
        one = len(painted) == 1
        made = "is not real: it is made from the data, and says so." if one else "are not real: they are made from the data, and say so."
        if any(s["source_kind"] == SRC_CAMERA for s in shots):
            number = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five"}.get(len(painted), str(len(painted)))
            facts.append(f"{number} more picture{'' if one else 's'} {made}")
        else:
            what = "street picture" if painted[0].get("setting", geo.TOWN) == geo.TOWN else "picture from down here"
            facts = [f"There is no live camera nearby, so the {what if one else what.replace('picture', 'pictures')} {made}"]
    film = next((s["film"] for s in shots if s["source_kind"] == SRC_SATELLITE and s.get("motion") == MOVE_FILM), None)
    if film:
        facts.append("From above, satellite pictures show the last "
                     + (f"{days_shown(film['times'])} days." if film["clock"] == "day" else "24 hours."))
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
        feet, calm = round(sea["wave_m"] * geo.FEET), sea["wave_m"] < 0.05
        line = "Offshore, " + ("the sea is calm" if calm else "waves are " + (
            f"{sea['wave_m']:.1f} metres" if unit_t != "F" else f"about {feet} {'foot' if feet == 1 else 'feet'}" if feet else "less than a foot"))
        if sea.get("sea_temp_c") is not None:
            line += f" and {'' if calm else 'the sea is '}{_temp(sea['sea_temp_c'], unit_t)}"
        facts.append(line + ".")

    q = _lane(bundle, "quakes")
    if q:
        qd = q["data"]
        if qd.get("count"):
            big = qd["largest"]
            n = qd["count"]
            where = f", {_quake_place(big['place'], unit_v)}" if big.get("place") else ""
            facts.append(f"{n} earthquake{'s' if n != 1 else ''} of magnitude 2.5 or more within {_distance(qd['radius_km'], unit_v)} "
                         f"this week{'; the largest was' if n != 1 else ':'} magnitude {big['mag']:.1f}{where}.")
        else:
            facts.append(f"No earthquakes of magnitude 2.5 or more within {_distance(qd.get('radius_km', 0), unit_v)} this week.")

    facts += alert_lines(bundle)

    fl = _lane(bundle, "flights")
    if fl and fl["data"].get("count"):
        fd = fl["data"]
        one = fd["count"] == 1
        line = f"{fd['count']} aircraft {'is' if one else 'are'} flying within {_distance(fd['radius_km'], unit_v)}"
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
            when = ("in less than a minute" if mins < 1 else f"in {mins} minute{'' if mins == 1 else 's'}" if mins < 120
                    else f"at {_clock(ev)}")
            facts.append(f"{'Sunset' if name == 'sunset' else 'Sunrise'} is {when}.")
            golden = name == "sunset" and mins <= 60

    if shots is not None:
        facts += picture_lines(shots)

    g = _lane(bundle, "ground")        # near the end, when the ground is cut open on screen
    if g and (line := _ground_line(g["data"], unit_t, unit_v)):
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
