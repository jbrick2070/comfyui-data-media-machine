"""Santa mode: who brings the presents in each country, how, and on which night, and the
story told over the report.

Every place gets its own gift-bringer. Where a country has none we know of, Santa Claus
comes as a visitor, and the narration says so. The Christ Child is never drawn: there
only a bell rings. Everything here is a story drawn on real data, and is labelled so.
"""
from __future__ import annotations

import math
import random
from datetime import datetime, timedelta

from . import geo, sun
from .contracts import SANTA_OFF, SANTA_OLD, SRC_CAMERA, SRC_SATELLITE

NORTH_POLE = ("the North Pole", 90.0, 0.0)
LAPLAND = ("Korvatunturi in Lapland", 68.07, 29.32)
USTYUG = ("Veliky Ustyug", 60.76, 46.31)
CAESAREA = ("Caesarea, now Kayseri", 38.73, 35.49)
GREENLAND = ("Greenland", 72.0, -40.0)
SVANETI = ("Svaneti", 43.02, 42.70)

CHRISTMAS_EVE, NEW_YEARS_EVE, KINGS, NICHOLAS, SAMICHLAUS = (12, 24), (12, 31), (1, 5), (12, 5), (12, 6)
WHEN = {CHRISTMAS_EVE: "on Christmas Eve", NEW_YEARS_EVE: "on New Year's Eve", KINGS: "in the night after January 5",
        NICHOLAS: "in the night after December 5", SAMICHLAUS: "on the evening of December 6"}

RED, WHITE, GOLD, STRAW = (190, 28, 34), (244, 244, 240), (226, 180, 70), (224, 196, 128)
_SANTA = {"robe": RED, "beard": WHITE, "wide": 1.12}
_BISHOP = {"robe": (240, 236, 228), "cape": (176, 24, 34), "trim": GOLD, "beard": (246, 246, 244), "beard_long": 0.42,
           "hat": "mitre", "hat_colour": (176, 24, 34), "belt": False, "sack": False, "staff": "crosier"}
_WOOL = {"robe": (128, 126, 128), "hat_colour": (182, 34, 38), "beard": (240, 240, 236), "beard_long": 0.45, "sleigh": (124, 84, 50)}
_KINGS = {"robe": (120, 40, 120), "belt": False, "hat": "crown", "file": [
    {"robe": (112, 44, 128), "beard": (240, 240, 236), "saddle": (170, 40, 48), "cape": (90, 30, 110)},
    {"robe": (40, 110, 80), "beard": (150, 84, 44), "saddle": (40, 70, 150), "cape": (30, 90, 70)},
    {"robe": (200, 140, 40), "skin": (112, 74, 52), "beard": (40, 32, 30), "beard_long": 0.16, "saddle": (120, 40, 110), "cape": (170, 60, 40)}]}
_MOROZ = {"robe": (38, 84, 172), "trim": (240, 244, 248), "beard": (248, 248, 248), "beard_long": 0.5, "hat": "fur", "belt": False,
          "sleigh": (42, 86, 160), "staff": "ice", "friend": {"robe": (150, 200, 232), "hat": "fur", "hair": (232, 206, 140), "belt": False}}
_BEFANA = {"robe": (74, 58, 76), "skirt": (150, 140, 150), "trim": (150, 116, 92), "hat": "scarf", "hat_colour": (150, 40, 48),
           "hair": (214, 212, 210), "belt": False, "wide": 0.9, "cape": (52, 42, 58)}
_LADS = {"robe": (110, 88, 66), "trim": (190, 176, 156), "beard": (220, 216, 208), "wide": 0.92, "tall": 0.9, "file": [
    {}, {"robe": (86, 96, 84), "hat_colour": (150, 44, 44)}, {"robe": (92, 78, 96)}, {"robe": (124, 84, 60), "hat_colour": (70, 92, 124)}]}


def _one(who: str, how: str, team: str = "nine reindeer", way: str = "air", look: dict = _SANTA, home=NORTH_POLE,
         night: tuple = CHRISTMAS_EVE, short: str = "", old: dict | None = None) -> dict:
    """``old`` holds what was different around 1900, where that is known."""
    return {"who": who, "short": short or who, "how": how, "team": team, "way": way, "look": look, "home": home, "night": night, "old": old}


_KINGS_ES = _one("the three kings", "They ride in on camels, each with a sack of presents.", "three camels", "street", _KINGS, None, KINGS)
_CHRIST_CHILD = "Nobody ever sees who it is. Only a bell rings, so a bell is all we draw."


def _christ_child(name: str) -> dict:
    return _one(f"the Christ Child, {name}", _CHRIST_CHILD, "bell", "air", {"robe": RED}, None, short="the bell")


#: Country -> its gift-bringers; with more than one, the next to come is taken.
TRADITIONS = {
    "US": [_one("Santa Claus", "He comes by air, with nine reindeer and a sleigh full of parcels.", short="Santa", old={
        "team": "eight reindeer", "look": dict(_SANTA, robe=(132, 74, 48), trim=(222, 206, 180)),
        "how": "Around 1900 he had eight reindeer, named in a poem of 1823, and a suit of fur."})],
    "CA": [_one("Santa Claus", "He comes by air, with nine reindeer and a sleigh full of parcels.", short="Santa")],
    "GB": [_one("Father Christmas", "He flies in with his reindeer and comes down the chimney.", old={
        "team": "on foot", "way": "street", "look": {"robe": (38, 92, 56), "hat": "holly", "beard": (232, 230, 222), "beard_long": 0.4},
        "how": "Around 1900 he could still wear a long robe, in green, brown or red, and a crown of holly."})],
    "IE": [_one("Santa", "Many children call him Santy. He flies in with his reindeer.")],
    "FI": [_one("Joulupukki", "He comes from Lapland by sleigh, and his reindeer keep their hooves on the ground.", "two reindeer",
                "street", home=LAPLAND, old={
        "team": "on foot", "look": {"robe": (96, 78, 62), "trim": (164, 146, 122), "beard": (150, 136, 118), "hat": "horns", "hat_colour": (110, 88, 66)},
        "how": "His name means Christmas goat, and around 1900 he could still come in furs, with goat horns."})],
    "SE": [_one("Jultomten", "By tradition, goats pull his sleigh.", "goats", "street", dict(_SANTA, sleigh=(124, 84, 50)), LAPLAND, old={
        "look": _WOOL, "how": "Around 1900 he was drawn small, in grey wool with a red cap, and goats pulled the sleigh."})],
    "NO": [_one("Julenissen", "He walks up in a long red coat and knocks at the door.", "on foot", "street", home=None, old={
        "look": dict(_WOOL, tall=0.62), "how": "Around 1900 the nisse was small and grey, with a red cap."})],
    "DK": [_one("Julemanden", "He comes by sleigh with reindeer, and many children say he lives in Greenland.", "four reindeer", home=GREENLAND)],
    "IS": [_one("the Yule Lads", "Thirteen of them come down from the mountains, one each night.", "on foot", "street", _LADS, None, short="the Yule Lads")],
    "NL": [_one("Sinterklaas", "He rides over the rooftops on a white horse, in a red cape and a bishop's mitre.", "white horse", "roofs", _BISHOP, None, NICHOLAS)],
    "BE": [_one("Sinterklaas", "He rides over the rooftops on a white horse, in a red cape and a bishop's mitre.", "white horse", "roofs", _BISHOP, None, NICHOLAS)],
    "DE": [_one("the Weihnachtsmann", "He comes with a sleigh and reindeer.", "two reindeer", old={
        "team": "on foot", "way": "street", "look": {"robe": (150, 56, 44), "hat": "hood", "beard": WHITE, "beard_long": 0.42, "tree": True},
        "how": "Around 1900 he came on foot, in a hooded cloak, with a little lit tree."})],
    "AT": [_christ_child("Christkind")], "CZ": [_christ_child("Jezisek")], "SK": [_christ_child("Jezisko")], "CO": [_christ_child("Nino Dios")],
    "CH": [_one("Samichlaus", "He walks in from the forest in a hooded red robe, with a donkey beside him.", "on foot", "street", {
        "robe": (176, 28, 34), "hat": "hood", "beard": WHITE, "beard_long": 0.4, "beside": "donkey", "staff": "wood"}, None, SAMICHLAUS)],
    "PL": [_one("Swiety Mikolaj", "He comes dressed as a bishop, with a white horse in front of the sleigh.", "horse sleigh", "street", _BISHOP, None, NICHOLAS)],
    "HU": [_one("Mikulas", "He comes on foot, dressed as a bishop, and fills the boots in the window.", "on foot", "street", _BISHOP, None, NICHOLAS)],
    "UA": [_one("Sviatyi Mykolai", "He comes on foot, in a bishop's robe, while the children sleep.", "on foot", "street",
                dict(_BISHOP, hat_colour=GOLD, cape=(64, 92, 160)), None, NICHOLAS)],
    "RU": [_one("Ded Moroz", "He drives a troika, three horses side by side, with his granddaughter Snegurochka.", "troika", "street", _MOROZ, USTYUG, NEW_YEARS_EVE)],
    "GE": [_one("Tovlis Babua", "The name means Grandfather Snow. He comes down from the mountains in a white felt cloak, with sweets.", "on foot", "street", {
        "robe": (238, 234, 224), "hat": "felt", "hat_colour": (206, 200, 188), "trim": (90, 80, 74), "beard": (240, 240, 238), "staff": "wood"},
        SVANETI, NEW_YEARS_EVE)],
    "AM": [_one("Dzmer Pap", "The name means Grandfather Winter. He comes in a long coat trimmed with fur.", "on foot", "street",
                {"robe": (44, 88, 168), "trim": (240, 244, 248), "beard": WHITE, "beard_long": 0.42, "hat": "fur", "staff": "wood"}, None, NEW_YEARS_EVE)],
    "IT": [_one("La Befana", "She rides a broomstick, in a shawl and a headscarf, and fills the stockings.", "broom", look=_BEFANA, home=None, night=KINGS)],
    "ES": [_KINGS_ES],
    "PR": [dict(_KINGS_ES, team="three horses", how="Here they ride in on horses, each with a sack of presents.")],
    "MX": [dict(_KINGS_ES, team="camel, horse and elephant", how="One rides a camel, one a horse and one an elephant.")],
    "AR": [_one("Papa Noel", "He flies in with his reindeer, in the middle of summer."), _KINGS_ES],
    "FR": [_one("Pere Noel", "He flies in with his reindeer and looks for the shoes by the fireplace.", old={
        "team": "on foot", "way": "street", "look": {"robe": (150, 40, 44), "hat": "holly", "hat_colour": (150, 40, 44), "beard": WHITE, "beard_long": 0.42},
        "how": "Around 1900 he came on foot, in a long robe with holly on the hood and a basket on his back."})],
    "PT": [_one("Pai Natal", "He flies in with his reindeer.")],
    "BR": [_one("Papai Noel", "He flies in with his reindeer, in a warm December.")],
    "CL": [_one("the Viejito Pascuero", "He flies in with nine reindeer, in the middle of summer.")],
    "GR": [_one("Agios Vasilis", "He walks all the way with a staff in his hand.", "on foot", "street",
                {"robe": (112, 62, 48), "trim": (170, 140, 104), "beard": (120, 112, 104), "beard_long": 0.4, "hat": "hood", "staff": "wood"}, CAESAREA, NEW_YEARS_EVE)],
    "TR": [_one("Noel Baba", "Here he is a New Year visitor, with a sleigh and reindeer.", night=NEW_YEARS_EVE)],
    "SY": [_one("a camel", "The camel walks alone, with the gifts on its back.", "camel", "street", {"robe": RED}, None, NEW_YEARS_EVE, short="the camel")],
    "AU": [_one("Santa", "Christmas falls in summer here, and drawings like to put kangaroos in front of the sleigh.", "kangaroos",
                look=dict(_SANTA, hat="straw", hat_colour=STRAW))],
    "NZ": [_one("Santa", "In Maori he is Hana Koko. He has come to Waitangi by outrigger canoe, so tonight the canoe flies.", "canoe",
                look=dict(_SANTA, hat="straw", hat_colour=STRAW))],
    "JP": [_one("Santa-san", "He flies in with his reindeer.", old={
        "team": "on foot", "way": "street", "look": {"robe": (128, 60, 48), "hat": "hood", "beard": WHITE, "tree": True, "beside": "donkey"},
        "how": "A children's book of 1900 drew him in a plain hood, with a small tree and a donkey."})],
}
TRADITIONS["CY"] = TRADITIONS["GR"]
_HAWAII = dict(_one("Santa, or Kanakaloka", "He can arrive by outrigger canoe here, so tonight the canoe flies.", "canoe", short="Santa",
                    look=dict(_SANTA, robe=(214, 60, 48), hat="straw", hat_colour=STRAW)), region="Hawaii")
#: Parts of Germany where the Christ Child comes, as the place tables spell them.
_CHRISTKIND = ("bavaria", "bayern", "baden", "rheinland", "rhineland", "saarland", "hesse", "hessen", "north rhine", "nordrhein")
#: The Yule Lads in order; the first comes in the night to December 12.
YULE_LADS = ("Sheep-Cote Clod", "Gully Gawk", "Stubby", "Spoon-Licker", "Pot-Scraper", "Bowl-Licker", "Door-Slammer",
             "Skyr-Gobbler", "Sausage-Swiper", "Window-Peeper", "Doorway-Sniffer", "Meat-Hook", "Candle-Stealer")

#: Who the last present is for.
RECEIVER = {"nine reindeer": "the reindeer with the red nose", "eight reindeer": "the reindeer out in front", "four reindeer": "the reindeer out in front",
            "two reindeer": "the reindeer", "one reindeer": "the reindeer", "troika": "the horse", "horse sleigh": "the horse", "kangaroos": "the kangaroo out in front",
            "goats": "the goat", "white horse": "the horse", "donkey": "the donkey", "three camels": "the camel out in front", "three horses": "the horse out in front",
            "camel, horse and elephant": "the camel", "broom": "the broom", "canoe": "the canoe", "camel": "the camel", "on foot": "the one who walked all night"}
WITHOUT = {"broom": "a broomstick", "canoe": "a paddle", "kangaroos": "a pouch", "bell": "a ribbon"}
#: The sentence at which the last present is opened on screen.
REVEAL = "One parcel is left"


def _night_of(day: tuple, local: datetime) -> int:
    """Whole days from the local date to the evening ``day`` (month, day) next comes. The
    small hours after it still belong to it."""
    today = local.date()
    before = today - timedelta(days=1)
    if local.hour < 6 and (before.month, before.day) == day:
        return 0
    first = today.replace(month=day[0], day=day[1])
    return ((first if first >= today else first.replace(year=today.year + 1)) - today).days


def _yule_lad(local: datetime) -> tuple[str, int]:
    """Whose turn is next in Iceland, and how many nights away."""
    away = _night_of((12, 11), local)
    since = (local.date() - local.date().replace(month=12, day=11)).days
    return (YULE_LADS[since], 0) if 0 <= since < 13 else (YULE_LADS[0], away)


def traveller(loc: dict, mode: str, local: datetime) -> dict:
    """Who comes to a place, as a new dict: the gift-bringer, ``away`` in nights, and ``era``
    ("" today, "known" or "unknown" around 1900)."""
    country, region = loc.get("country") or "", geo.fold(loc.get("admin1") or "")
    if country == "US" and region == "hawaii":
        known = [_HAWAII]
    elif country == "DE" and region.startswith(_CHRISTKIND):
        known = [_christ_child("Christkind")]
    else:
        known = TRADITIONS.get(country) or [dict(_one("Santa Claus", "", short="Santa"), visitor=True)]
    one = dict(min(known, key=lambda t: _night_of(t["night"], local)))
    old, one["era"] = one.pop("old", None), ""
    if mode == SANTA_OLD:
        one.update(old or {})
        one["era"] = "known" if old else "unknown"
    one["away"] = _night_of(one["night"], local)
    if country == "IS":
        lad, one["away"] = _yule_lad(local)
        one["how"] += f" Next comes {lad}."
    return one


def tonight(loc: dict, now: float, hours: dict | None, weather: dict) -> tuple[float, dict]:
    """When the flight takes place: now when it is dark and not yet morning, else half past eleven, else the
    darkest moment of the next 24 hours; with the weather forecast for it."""
    from . import day

    def height(t: float) -> float:
        return sun.sun_position(loc["lat"], loc["lon"], t)[0]

    when, local = now, datetime.fromtimestamp(now, sun._zone(loc.get("timezone") or "UTC"))
    if height(now) > -8 or 4 <= local.hour < 12:
        late = local.replace(hour=23, minute=30, second=0, microsecond=0)
        when = (late if late > local else late + timedelta(days=1)).timestamp()
        if height(when) > -8:
            when = min((now + 1800 * k for k in range(1, 48)), key=height)
    if when - now > 1800 and hours and hours["time"][0] <= when <= hours["time"][-1] + 3600:
        return when, dict(day.weather_at(hours, when), wind_dir_deg=weather.get("wind_dir_deg"))
    return when, dict(weather)


def bearing(a: tuple, b: tuple) -> float:
    """The compass direction from (lat, lon) ``a`` to ``b``, in degrees."""
    p, q, d = math.radians(a[0]), math.radians(b[0]), math.radians(b[1] - a[1])
    return math.degrees(math.atan2(math.sin(d) * math.cos(q), math.cos(p) * math.sin(q) - math.sin(p) * math.cos(q) * math.cos(d))) % 360


def plan(bundle: dict, mode: str, now: float, use_map: bool = True, hours: dict | None = None) -> dict | None:
    """Everything the later stages need to know about tonight's visitor, or None when off."""
    if mode == SANTA_OFF:
        return None
    loc = bundle["location"]
    lanes = bundle.get("lanes") or {}
    weather = (lanes.get("weather") or {}).get("data") or {}
    local = datetime.fromtimestamp(now, sun._zone(loc.get("timezone") or "UTC"))
    out = traveller(loc, mode, local)
    out["mode"] = mode
    out["at"], out["weather"] = tonight(loc, now, hours or (lanes.get("hours") or {}).get("data"), weather)
    out["look"] = dict(out["look"])
    if (out["weather"].get("temp_c") or 0) >= 20 and out["look"].get("hat", "pompom") == "pompom":
        out["look"].update(hat="straw", hat_colour=STRAW)
    home = out["home"]
    out["comes_from"] = bearing((loc["lat"], loc["lon"]), home[1:]) if home else 90.0 if out["night"] == KINGS else 0.0
    out["sights"] = _sights(loc) if use_map else []
    return out


def _sights(loc: dict) -> list[str]:
    """Up to two named sights beside the way of the flight, in the order it passes them."""
    from . import day, flight

    place = day.town(loc["lat"], loc["lon"])
    return flight.sights_beside(place, flight.find_route(place)) if place else []


# ---------------- the story ----------------
def story(bundle: dict, now: float, shots: list | None = None, seed: int = 0) -> list[str]:
    """The narration of a report in Santa mode, one fact or story line each, in the order
    of the pictures. Every number in it comes from the data."""
    from . import distill

    santa, loc = bundle["santa"], bundle["location"]
    rng = random.Random(seed)  # noqa: S311 -- choosing a phrase, not security
    local = distill._local_now(bundle, now)
    lines = [distill.place_line(bundle, now), *distill.weather_lines(bundle, brief=True), *distill.alert_lines(bundle, far_ones=False)]
    lines += _visitor_lines(santa, loc)
    lines.append(_night_line(loc, local))
    pictures = distill.picture_lines(shots) if shots is not None else []
    trail = any(s["source_kind"] == SRC_SATELLITE and "trail" in s["label"] for s in shots or [])
    cameras = any(s["source_kind"] == SRC_CAMERA for s in shots or [])
    lines += [p + (" The gold trail is drawn in: call it a practice run." if trail and "satellite" in p else "")
              for p in sorted(pictures, key=lambda p: "satellite" not in p or not cameras)]
    asides = _asides(bundle, santa, loc)
    lines += rng.sample(asides, min(2, len(asides)))
    name = loc["name"]
    past = f", past {' and '.join(santa['sights'])}" if santa["sights"] else ""
    where = {"air": "over the real streets", "roofs": "over the real rooftops", "street": "down the real streets"}[santa["way"]]
    lines.append(f"Now we go along, {where} of {name}{past}." if loc.get("country") else "Now we go along, out over the water.")
    if santa["team"] == "bell":
        lines.append(f"{REVEAL}, with no name on it. It is a scarf, so it goes to the bell that rang all night.")
    else:
        lines.append(f"{REVEAL}, with no name on it. It is a scarf, for {RECEIVER[santa['team']]}. Somebody thought of the one who does the carrying.")
    lines.append(f"And off into the dark. Sleep well, {name}." if loc.get("country") else "And off into the dark.")
    return [line for line in lines if line]


def _in_a_sentence(country: str) -> str:
    return "the " + country if country.startswith(("United ", "Netherlands", "Czech Republic", "Philippines", "Dominican")) else country


def _visitor_lines(santa: dict, loc: dict) -> list[str]:
    country = santa.get("region") or (_in_a_sentence(geo.country_name(loc["country"])) if loc.get("country") else "")
    away = santa["away"]
    until = "That is tonight." if away == 0 else "That is tomorrow, so tonight is the rehearsal." if away == 1 else \
        f"That is {away} nights away, so tonight is a {'very early ' if away > 100 else ''}rehearsal."
    if santa.get("visitor"):
        first = (f"We know of no local gift-bringer for {country}, so Santa Claus is here on a visit, with nine reindeer." if country
                 else "There are no chimneys out here, but Santa Claus passes by, with nine reindeer.")
        return [first]
    if loc.get("country") == "IS":
        until = "One comes tonight." if away == 0 else until
        return [f"In {country}, the presents come with {santa['who']}.", santa["how"], until]
    lines = [f"In {country}, the presents come with {santa['who']}, {WHEN[santa['night']]}. {until}", santa["how"]]
    if santa["era"] == "unknown" and santa["team"] != "bell":
        lines.append("We found no clear record of the clothes around 1900, so these are today's.")
    return lines


def _night_line(loc: dict, local: datetime) -> str:
    from .distill import _clock

    today = sun.sun_day(loc["lat"], loc["lon"], loc.get("timezone", "UTC"), local)
    if today.state == "polar_night":
        return "The sun does not rise here today, which suits a night worker."
    if today.state == "polar_day":
        return "The sun does not set here today, so nobody can arrive unseen."
    dawn = sun.sun_day(loc["lat"], loc["lon"], loc.get("timezone", "UTC"), local + timedelta(days=1)).sunrise
    if not today.sunset or not dawn:
        return ""
    return (f"From sunset at {_clock(today.sunset)} to sunrise at {_clock(dawn)} there are about "
            f"{round((dawn - today.sunset).total_seconds() / 3600)} hours to work in.")


def _asides(bundle: dict, santa: dict, loc: dict) -> list[str]:
    """Short remarks that only real data can make."""
    from .distill import COMPASS, _lane, _speed, _units

    _temp_unit, unit = _units(loc.get("country", ""))
    weather = (_lane(bundle, "weather") or {}).get("data") or {}
    flights = (_lane(bundle, "flights") or {}).get("data") or {}
    out, home, team = [], santa["home"], santa["team"]
    if home:
        km = geo.haversine_km(loc["lat"], loc["lon"], *home[1:])
        far = km / 1.609 if unit == "mph" else km
        if km > 60:
            out.append(f"From {home[0]} it is about {round(far, -1 if far < 1000 else -2):,.0f} {'miles' if unit == 'mph' else 'kilometres'} to here.")
        blows_to = ((weather.get("wind_dir_deg") or 0) + 180) % 360
        along = math.cos(math.radians(blows_to - (santa["comes_from"] + 180)))
        if santa["way"] == "air" and (weather.get("wind_kmh") or 0) >= 10 and weather.get("wind_dir_deg") is not None and abs(along) > 0.6:
            source = COMPASS[int((weather["wind_dir_deg"] % 360) / 45 + 0.5) % 8]
            out.append(f"The {source} wind blows at {_speed(weather['wind_kmh'], unit)}, "
                       + ("a tailwind all the way in." if along > 0 else "straight into the face on the way in."))
    if flights.get("count"):
        n, what = flights["count"], WITHOUT.get(team, "a red nose" if team.endswith("reindeer") else "hooves" if team != "on foot" else "a sack of presents")
        out.append(f"{n} aircraft {'is' if n == 1 else 'are'} flying within {flights['radius_km']} kilometres, and "
                   + (f"it does not have {what}." if n == 1 else f"not one of them has {what}."))
    if (santa["weather"].get("cloud_pct") or 0) >= 85 and team == "nine reindeer":
        out.append("The sky is thick with cloud, so the red nose goes first.")
    if santa["look"].get("hat") == "straw" and (santa["weather"].get("temp_c") or 0) >= 20:
        out.append("It stays too warm for fur tonight, hence the straw hat.")
    return out
