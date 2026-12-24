"""Santa mode: who brings the presents in each country, how, and on which night, and the
story told over the report.

Every place gets its own gift-bringer. Where a country has none we know of, Santa Claus
comes as a visitor, and the narration says so. The Christ Child is never drawn: there
only a bell rings. Everything here is a story drawn on real data, and is labelled so.
"""
from __future__ import annotations

import math
import random
import zlib
from datetime import datetime, timedelta

from . import geo, sun
from .contracts import SANTA_NOW, SANTA_OFF, SANTA_OLD, SRC_CAMERA, SRC_SATELLITE

NORTH_POLE = ("the North Pole", 90.0, 0.0)
LAPLAND = ("Korvatunturi in Lapland", 68.07, 29.32)
USTYUG = ("Veliky Ustyug", 60.76, 46.31)
CAESAREA = ("Caesarea, now Kayseri", 38.73, 35.49)
GREENLAND = ("Greenland", 72.0, -40.0)
SVANETI = ("Svaneti", 43.02, 42.70)

CHRISTMAS_EVE, NEW_YEARS_EVE, KINGS, NICHOLAS, SAMICHLAUS = (12, 24), (12, 31), (1, 5), (12, 5), (12, 6)
WHEN = {CHRISTMAS_EVE: "on Christmas Eve", NEW_YEARS_EVE: "on New Year's Eve", KINGS: "on the night of January 5",
        NICHOLAS: "on the night of December 5", SAMICHLAUS: "on the evening of December 6"}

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
         night: tuple = CHRISTMAS_EVE, short: str = "", old: dict | None = None, when: str = "", only: str = "") -> dict:
    """``old`` holds what was different around 1900, where that is known; ``when`` puts the
    night in other words; ``only`` keeps someone to one mode, for a custom that is newer or older."""
    return {"who": who, "short": short or who, "how": how, "team": team, "way": way, "look": look, "home": home, "night": night,
            "old": old, "when": when or WHEN[night], "only": only}


_OVER_THE_ROOFS = "He rides over the rooftops on a white horse, in a red cape and a bishop's mitre."
_KINGS_ES = _one("the three kings", "They ride in on camels, each with a sack of presents.", "three camels", "street", _KINGS, None, KINGS)
_CHRIST_CHILD = "Nobody ever sees who it is. Only a bell rings, so a bell is all we draw."
_UNSEEN = "Nobody ever sees who it is, so a bell is all we draw."


def _christ_child(name: str, how: str = _CHRIST_CHILD, only: str = "") -> dict:
    return _one(f"the Christ Child, {name}", how, "bell", "air", {"robe": RED}, None, short="the bell", only=only)


def _by_sleigh(who: str, how: str = "He flies in with his reindeer.") -> dict:
    """The red-suited visitor of Christmas Eve, where he is newer than the local custom."""
    return _one(who, how, only=SANTA_NOW)


_SAINT_NICOLAS = _one("Saint Nicolas", "He comes dressed as a bishop, on a donkey, and children leave a carrot out for it.", "donkey", "street",
                      _BISHOP, None, NICHOLAS)

#: Country -> its gift-bringers; with more than one, the one whose night is nearest is taken.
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
    "SE": [_one("Jultomten", "By tradition, goats pull his sleigh.", "goats", "street", dict(_SANTA, sleigh=(124, 84, 50)), None, old={
        "look": _WOOL, "how": "Around 1900 he was drawn small, in grey wool with a red cap, and goats pulled the sleigh."})],
    "NO": [_one("Julenissen", "He walks up in a long red coat and knocks at the door.", "on foot", "street", home=None, old={
        "look": dict(_WOOL, tall=0.62), "how": "Around 1900 the nisse was small and grey, with a red cap."})],
    "DK": [_one("Julemanden", "He comes by sleigh with reindeer, and many children say he lives in Greenland.", "four reindeer", home=GREENLAND)],
    "IS": [_one("the Yule Lads", "Thirteen of them come down from the mountains, one each night.", "on foot", "street", _LADS, None, short="the Yule Lads")],
    "NL": [_one("Sinterklaas", _OVER_THE_ROOFS, "white horse", "roofs", _BISHOP, None, NICHOLAS, when="on the evening of December 5"),
           _by_sleigh("the Kerstman", "He flies in with his reindeer, a newcomer next to Sinterklaas.")],
    "BE": [_one("Sinterklaas", _OVER_THE_ROOFS, "white horse", "roofs", _BISHOP, None, NICHOLAS),
           _by_sleigh("the Kerstman", "He flies in with his reindeer, a newcomer next to Sinterklaas.")],
    "DE": [_one("the Weihnachtsmann", "He comes with a sleigh and reindeer.", "two reindeer", old={
        "team": "on foot", "way": "street", "look": {"robe": (150, 56, 44), "hat": "hood", "beard": WHITE, "beard_long": 0.42, "tree": True},
        "how": "Around 1900 he came on foot, in a hooded cloak, with a little lit tree."})],
    "AT": [_christ_child("Christkind")], "CZ": [_christ_child("Ježíšek")], "SK": [_christ_child("Ježiško")], "CO": [_christ_child("Niño Dios", _UNSEEN)],
    "CH": [_one("Samichlaus", "He walks in from the forest in a hooded red robe, with a donkey beside him.", "on foot", "street", {
        "robe": (176, 28, 34), "hat": "hood", "beard": WHITE, "beard_long": 0.4, "beside": "donkey", "staff": "wood"}, None, SAMICHLAUS), _christ_child("Christkind", _UNSEEN)],
    "PL": [_one("Święty Mikołaj", "He comes dressed as a bishop, with a white horse in front of the sleigh.", "horse sleigh", "street", _BISHOP, None, NICHOLAS),
           _one("Święty Mikołaj", "In some regions it is Gwiazdor, the star man, or a little angel instead.", "horse sleigh", "street", _BISHOP, None)],
    "HU": [_one("Mikulás", "He comes on foot, dressed as a bishop, and fills the boots in the window.", "on foot", "street", _BISHOP, None, NICHOLAS),
           _christ_child("Jézuska")],
    "UA": [_one("Sviatyi Mykolai", "He comes on foot, in a bishop's robe, while the children sleep.", "on foot", "street",
                dict(_BISHOP, hat_colour=GOLD, cape=(64, 92, 160)), None, NICHOLAS)],
    "RU": [_one("Ded Moroz", "He drives a troika, three horses side by side, with his granddaughter Snegurochka.", "troika", "street", _MOROZ, USTYUG, NEW_YEARS_EVE)],
    "GE": [_one("Tovlis Babua", "The name means Grandfather Snow. He comes down from the mountains in a white felt cloak, with sweets.", "on foot", "street", {
        "robe": (238, 234, 224), "hat": "felt", "hat_colour": (206, 200, 188), "trim": (90, 80, 74), "beard": (240, 240, 238), "staff": "wood"},
        SVANETI, NEW_YEARS_EVE)],
    "AM": [_one("Dzmer Pap", "The name means Grandfather Winter. He comes in a long coat trimmed with fur.", "on foot", "street",
                {"robe": (44, 88, 168), "trim": (240, 244, 248), "beard": WHITE, "beard_long": 0.42, "hat": "fur", "staff": "wood"}, None, NEW_YEARS_EVE)],
    "IT": [_by_sleigh("Babbo Natale"), _one("La Befana", "She rides a broomstick, in a shawl and a headscarf, and fills the stockings.", "broom", look=_BEFANA, home=None, night=KINGS)],
    "ES": [_by_sleigh("Papá Noel", "He flies in with his reindeer, but many children wait for the kings."), _KINGS_ES],
    "PR": [_by_sleigh("Santa Claus"), dict(_KINGS_ES, team="three horses", how="Here they ride in on horses, each with a sack of presents.")],
    "MX": [_by_sleigh("Santa Claus", "He flies in with his reindeer. In some families it is the Niño Dios instead."), dict(_KINGS_ES, team="camel, horse and elephant", how="One rides a camel, one a horse and one an elephant.")],
    "AR": [_one("Papá Noel", "He flies in with his reindeer, in the middle of summer."), _KINGS_ES],
    "FR": [_one("Père Noël", "He flies in with his reindeer and looks for the shoes by the fireplace.", old={
        "team": "on foot", "way": "street", "look": {"robe": (150, 40, 44), "hat": "holly", "hat_colour": (150, 40, 44), "beard": WHITE, "beard_long": 0.42},
        "how": "Around 1900 he came on foot, in a long robe with holly on the hood and a basket on his back."})],
    "PT": [_one("Pai Natal", "He flies in with his reindeer.")],
    "BR": [_one("Papai Noel", "He flies in with his reindeer, in a warm December.")],
    "CL": [_one("the Viejito Pascuero", "He flies in with nine reindeer, in the middle of summer.")],
    "GR": [_one("Agios Vasilis", "He walks all the way with a staff in his hand.", "on foot", "street",
                {"robe": (112, 62, 48), "trim": (170, 140, 104), "beard": (120, 112, 104), "beard_long": 0.4, "hat": "hood", "staff": "wood"}, CAESAREA, NEW_YEARS_EVE)],
    "TR": [_one("Noel Baba", "He comes at New Year, by sleigh. Saint Nicholas himself was a bishop in Myra, on the south coast of Turkey.", night=NEW_YEARS_EVE)],
    "SY": [_one("a camel", "It walks alone, with the gifts on its back, and children put out hay and water for it.", "camel", "street", {"robe": RED},
                None, short="the camel")],
    "AU": [_one("Santa", "Christmas falls in summer here, and drawings like to put kangaroos in front of the sleigh.", "kangaroos",
                look=dict(_SANTA, hat="straw", hat_colour=STRAW))],
    "NZ": [_one("Santa", "In Maori he is Hana Koko. He has come to Waitangi by outrigger canoe, so tonight the canoe flies.", "canoe",
                look=dict(_SANTA, hat="straw", hat_colour=STRAW))],
    "JP": [_one("Santa-san", "He flies in with his reindeer.", old={
        "team": "on foot", "way": "street", "look": {"robe": (128, 60, 48), "hat": "hood", "beard": WHITE, "tree": True, "beside": "donkey"},
        "how": "A children's book of 1900 drew him in a plain hood, with a small tree and a donkey."})],
}
TRADITIONS["CY"] = TRADITIONS["GR"]
_PERE_NOEL = _by_sleigh("Père Noël", "He flies in with his reindeer and looks for the shoes by the fireplace.")


def _in(region: str, *ones: dict) -> list[dict]:
    return [dict(one, region=region) for one in ones]


#: Parts of a country with customs of their own: (country, how the names of the parts begin) -> as above.
REGIONS = {
    ("US", ("hawaii",)): _in("Hawaii", _one("Santa, or Kanakaloka", "He can arrive by outrigger canoe here, so tonight the canoe flies.", "canoe",
                                            short="Santa", look=dict(_SANTA, robe=(214, 60, 48), hat="straw", hat_colour=STRAW))),
    ("DE", ("bavaria", "bayern", "baden", "rheinland", "rhineland", "saarland", "hesse", "hessen", "north rhine", "nordrhein")):
        [_christ_child("Christkind")],
    ("BE", ("wallon",)): _in("Wallonia", _SAINT_NICOLAS, _PERE_NOEL),
    ("CH", ("fribourg", "freiburg")): _in("Fribourg", _SAINT_NICOLAS, _PERE_NOEL),
    ("CH", ("geneva", "geneve", "vaud", "neuchatel", "jura", "valais", "wallis")):
        _in("French-speaking Switzerland", _PERE_NOEL, _christ_child("Enfant Jésus", _UNSEEN, only=SANTA_OLD)),
    ("CH", ("ticino", "tessin")): _in("Ticino", _one("Babbo Natale", "He flies in with his reindeer.")),
}
#: The Yule Lads in order; the first comes in the night to December 12.
YULE_LADS = ("Sheep-Cote Clod", "Gully Gawk", "Stubby", "Spoon-Licker", "Pot-Scraper", "Bowl-Licker", "Door-Slammer",
             "Skyr-Gobbler", "Sausage-Swiper", "Window-Peeper", "Doorway-Sniffer", "Meat-Hook", "Candle-Stealer")

#: Who the last present is for.
RECEIVER = {"nine reindeer": "the reindeer with the red nose", "eight reindeer": "the reindeer out in front", "four reindeer": "the reindeer out in front",
            "two reindeer": "the reindeer", "one reindeer": "the reindeer", "troika": "the horse", "horse sleigh": "the horse", "kangaroos": "the kangaroo out in front",
            "goats": "the goat", "white horse": "the horse", "donkey": "the donkey", "three camels": "the camel out in front", "three horses": "the horse out in front",
            "camel, horse and elephant": "the camel", "broom": "the broom", "canoe": "the canoe", "camel": "the camel", "on foot": "the one who walked all night"}
NUMBERS = ("None", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve", "Thirteen")
WITHOUT = {"broom": "a broomstick", "canoe": "a paddle", "kangaroos": "a pouch", "bell": "a ribbon"}
#: What the last parcel can hold, and what the voice says about it. The bell that comes alone always gets the scarf.
PRESENTS = {"scarf": ("a scarf", "Somebody thought of the one who does the carrying."),
            "wreath": ("a green wreath with a red bow", "The one who does the carrying is dressed up now, too."),
            "bells": ("a string of small golden bells", "Now everybody can hear who does the carrying.")}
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


def _nights_ago(day: tuple, local: datetime) -> int:
    """Whole nights since the evening ``day`` last was, seen from the coming night."""
    evening = local.date() - timedelta(days=local.hour < 6)
    last = evening.replace(month=day[0], day=day[1])
    return (evening - (last if last <= evening else last.replace(year=last.year - 1))).days


def _yule_lad(local: datetime) -> tuple[str, int]:
    """Whose turn is next in Iceland, and how many nights away. As in ``_night_of``, the small
    hours belong to the evening before."""
    evening = local.date() - timedelta(days=local.hour < 6)
    since = (evening - evening.replace(month=12, day=11)).days
    return (YULE_LADS[since], 0) if 0 <= since < 13 else (YULE_LADS[0], _night_of((12, 11), local))


def _yule_lads_now(local: datetime) -> tuple[str, int]:
    """Which Yule Lads are about, in a sentence, and how many nights until one is. All thirteen
    are there on Christmas Eve; from Christmas Day one goes home each day, the last on January 6."""
    gone = _nights_ago(CHRISTMAS_EVE, local)
    if gone == 0:
        return "All thirteen are in town tonight, and from tomorrow they go home again, one each day.", 0
    if gone < 12:
        return f"{NUMBERS[13 - gone]} of them are still in town, and one goes home each day until January 6.", 0
    if gone == 12:
        return "Only one of them is still in town, and he goes home tomorrow.", 0
    lad, away = _yule_lad(local)
    return (f"Next comes {lad}. " + ("One comes tonight." if away == 0 else _until(away, 0))), away


def _yule_lads_drawn(local: datetime) -> int:
    """How many Yule Lads walk through the picture: four, or as many as are in town when that is fewer."""
    gone = _nights_ago(CHRISTMAS_EVE, local)
    if gone <= 12:
        return min(4, 13 - gone)
    evening = local.date() - timedelta(days=local.hour < 6)
    come = (evening - evening.replace(month=12, day=11)).days + 1
    return min(4, come) if come > 0 else 4                    # long before their time, four rehearse


def traveller(loc: dict, mode: str, local: datetime) -> dict:
    """Who comes to a place, as a new dict: the gift-bringer, ``away`` in nights, ``until`` in
    words, ``after`` (who else comes in the weeks after) and ``era`` ("" today, "known" or
    "unknown" around 1900)."""
    country, region = loc.get("country") or "", geo.fold(loc.get("admin1") or "")
    known = next((ones for (where, parts), ones in REGIONS.items() if where == country and region.startswith(parts)), None) \
        or TRADITIONS.get(country) or [dict(_one("Santa Claus", "", short="Santa"), visitor=True)]
    known = [t for t in known if t["only"] in ("", mode)]
    known.sort(key=lambda t: min(_night_of(t["night"], local), _nights_ago(t["night"], local) + 0.5))
    one = dict(known[0])
    one["after"] = [(t["who"], t["when"]) for t in known[1:] if _night_of(t["night"], local) <= 45]
    old, one["era"] = one.pop("old", None), ""
    if mode == SANTA_OLD:
        one.update(old or {})
        one["era"] = "known" if old else "unknown"
    one["away"] = _night_of(one["night"], local)
    one["until"] = _until(one["away"], _nights_ago(one["night"], local))
    if country == "IS":
        one["until"], one["away"] = _yule_lads_now(local)
        one["look"] = dict(one["look"], file=one["look"]["file"][:_yule_lads_drawn(local)])
    return one


def _until(away: int, ago: int) -> str:
    if away == 0:
        return "That is tonight."
    if away == 1:
        return "That is tomorrow, so tonight is the rehearsal."
    if 0 < ago <= 30:
        return "That was last night, so tonight is an encore." if ago == 1 else f"That was {ago} nights ago, so tonight is an encore."
    return f"That is {away} nights away, so tonight is a {'very early ' if away > 100 else ''}rehearsal."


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
        return when, dict(day.weather_at(hours, when), wind_dir_deg=weather.get("wind_dir_deg"), forecast=True)
    return when, dict(weather)


def bearing(a: tuple, b: tuple) -> float:
    """The compass direction from (lat, lon) ``a`` to ``b``, in degrees."""
    p, q, d = math.radians(a[0]), math.radians(b[0]), math.radians(b[1] - a[1])
    return math.degrees(math.atan2(math.sin(d) * math.cos(q), math.cos(p) * math.sin(q) - math.sin(p) * math.cos(q) * math.cos(d))) % 360


def plan(bundle: dict, mode: str, now: float, use_map: bool = True, hours: dict | None = None) -> dict | None:
    """Everything the later stages need to know about tonight's visitor, or None when off.
    ``mapped`` tells whether there is a map of the place, None when nobody has looked."""
    if mode == SANTA_OFF:
        return None
    loc = bundle["location"]
    lanes = bundle.get("lanes") or {}
    weather = (lanes.get("weather") or {}).get("data") or {}
    local = datetime.fromtimestamp(now, sun._zone(loc.get("timezone") or "UTC"))
    out = traveller(loc, mode, local)
    out["mode"] = mode
    out["at"], out["weather"] = tonight(loc, now, hours or (lanes.get("hours") or {}).get("data"), weather)
    present = "scarf" if out["team"] == "bell" else list(PRESENTS)[zlib.crc32(loc["name"].encode()) % len(PRESENTS)]
    out["look"] = dict(out["look"], present=present)         # the same in every report about the place
    somebody = out["team"] not in ("bell", "camel")          # those two come alone
    if somebody and (out["weather"].get("temp_c") or 0) >= 20 and out["look"].get("hat", "pompom") == "pompom":
        out["look"].update(hat="straw", hat_colour=STRAW)
    home = out["home"]
    out["comes_from"] = bearing((loc["lat"], loc["lon"]), home[1:]) if home else 90.0 if out["night"] == KINGS else 0.0
    out["mapped"], out["sights"] = None, []
    if use_map:
        from . import day, flight

        place = day.town(loc["lat"], loc["lon"])
        out["mapped"] = place is not None                    # the flight at the end keeps to this
        if place:
            route = flight.find_route(place)
            out["sights"], out["street"] = flight.sights_on_the_way(place, out["team"], out["look"], out["way"], route), route.street
    return out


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
    lines.append(_way_line(santa, loc))
    if santa["team"] == "bell":
        lines.append(f"{REVEAL}, with no name on it. It is a scarf, so it goes to the bell that rang all night.")
    else:
        what, why = PRESENTS[santa["look"].get("present", "scarf")]
        beside = santa["look"].get("beside")                  # an animal that walks along gets it
        lines.append(f"{REVEAL}, with no name on it. It is {what}, for {'the ' + beside if beside else RECEIVER[santa['team']]}. {why}")
    lines.append(f"And off into the dark. Sleep well, {loc['name']}." if geo.setting_of(loc) == geo.TOWN else "And off into the dark.")
    return [line for line in lines if line]


def _way_line(santa: dict, loc: dict) -> str:
    """What the flight at the end of the report crosses."""
    here, name = geo.setting_of(loc), loc["name"]
    if here != geo.TOWN and santa.get("mapped"):         # a village, or an island too small for the outlines of the Earth
        return f"Come along, over the real {'roads' if santa.get('street', True) else 'map'} out here."
    if here == geo.WATER:
        return "Come along, out over the water."
    if here == geo.LAND:
        return "Come along, across the empty land."
    if santa.get("mapped") is False:
        return f"Come along. There is no street map of {name} tonight, so the houses are made up."
    if santa.get("mapped") is None:
        return f"Come along, through the night of {name}."
    where = {"air": "over the real streets", "roofs": "over the real rooftops", "street": "down the real streets"}[santa["way"]]
    past = f", past {' and '.join(santa['sights'])}" if santa["sights"] else ""
    some = f" with {NUMBERS[len(santa['look']['file'])].lower()} of them" if loc.get("country") == "IS" else ""   # thirteen came to town
    return f"Come along{some}, {where + ' of' if santa.get('street', True) else 'right across'} {name}{past}."


def _in_a_sentence(country: str) -> str:
    return "the " + country if country.startswith(("United ", "Netherlands", "Czech Republic", "Philippines", "Dominican")) else country


def _visitor_lines(santa: dict, loc: dict) -> list[str]:
    country = santa.get("region") or (_in_a_sentence(geo.country_name(loc["country"])) if loc.get("country") else "")
    if santa.get("visitor"):
        first = (f"Santa Claus is here on a visit, with nine reindeer. If {country} has a gift-bringer of its own, we have not met yet." if country
                 else "There are no chimneys out here, but Santa Claus passes by, with nine reindeer.")
        return [first]
    if loc.get("country") == "IS":
        return [f"In {country}, the presents come with {santa['who']}.", santa["how"], santa["until"]]
    lines = [f"In {country}, the presents come with {santa['who']}, {santa['when']}. {santa['until']}", santa["how"]]
    lines += [f"And {when} {'come' if who == _KINGS_ES['who'] else 'comes'} {who}." for who, when in santa["after"]]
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
    if not today.sunset:
        return ""
    dawn = today.sunrise                                      # in midsummer the sun can set just after midnight
    if not dawn or dawn < today.sunset:
        dawn = sun.sun_day(loc["lat"], loc["lon"], loc.get("timezone", "UTC"), local + timedelta(days=1)).sunrise
    if not dawn:
        return ""
    hours = round((dawn - today.sunset).total_seconds() / 3600)
    left = "is less than an hour" if hours < 1 else "is about 1 hour" if hours == 1 else f"are about {hours} hours"
    return f"From sunset at {_clock(today.sunset)} to sunrise at {_clock(dawn)} there {left} to work in."


def _asides(bundle: dict, santa: dict, loc: dict) -> list[str]:
    """Short remarks that only real data can make."""
    from .distill import COMPASS, _distance, _lane, _speed, _units

    _temp_unit, unit = _units(loc.get("country", ""))
    weather = (_lane(bundle, "weather") or {}).get("data") or {}
    flights = (_lane(bundle, "flights") or {}).get("data") or {}
    out, home, team = [], santa["home"], santa["team"]
    if home:
        km = geo.haversine_km(loc["lat"], loc["lon"], *home[1:])
        far = km / 1.609 if unit == "mph" else km
        if km > 60:
            comma = "," if "," in home[0] else ""
            out.append(f"From {home[0]}{comma} it is about {round(far, -1 if far < 1000 else -2):,.0f} {'miles' if unit == 'mph' else 'kilometres'} to here.")
        blows_to = ((weather.get("wind_dir_deg") or 0) + 180) % 360
        along = math.cos(math.radians(blows_to - (santa["comes_from"] + 180)))
        if santa["way"] == "air" and (weather.get("wind_kmh") or 0) >= 10 and weather.get("wind_dir_deg") is not None and abs(along) > 0.6:
            source = COMPASS[int((weather["wind_dir_deg"] % 360) / 45 + 0.5) % 8]
            out.append(f"The {source} wind blows at {_speed(weather['wind_kmh'], unit)}, "
                       + ("a tailwind all the way in." if along > 0 else "straight into the face on the way in."))
    if flights.get("count"):
        n, what = flights["count"], WITHOUT.get(team, "a red nose" if team.endswith("reindeer") else "hooves" if team != "on foot" else "a sack of presents")
        out.append(f"{n} aircraft {'is' if n == 1 else 'are'} flying within {_distance(flights['radius_km'], unit)}, and "
                   + (f"it does not have {what}." if n == 1 else f"not one of them has {what}."))
    if (santa["weather"].get("cloud_pct") or 0) >= 85 and team == "nine reindeer":
        out.append(("Thick cloud is forecast for tonight" if santa["weather"].get("forecast") else "The sky is thick with cloud") + ", so the red nose goes first.")
    if santa["look"].get("hat") == "straw" and (santa["weather"].get("temp_c") or 0) >= 20:
        out.append("It stays too warm for fur tonight, hence the straw hat.")
    return out
