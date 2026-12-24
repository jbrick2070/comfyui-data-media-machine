"""AI pictures, off unless they are switched on: what to show where no real picture exists.

``brief`` gathers what the data says about a shot: the place, its hour and weather, what
the map knows of its houses, and in Santa mode who comes and how. ``write_prompts`` has a
local language model write the prompts from it, fresh for every shot: it picks the art
style, the viewpoint and the action itself. The code hands over the facts and checks that
the answer keeps to them. It never puts its own words into a prompt, except for the plain
backup used when there is no model or its answers keep failing.

The model is a small one (Qwen3.5-4B), so it gets short instructions and one question at a
time: first the still, then what moves in it.

The style must be a painting, a print or some other craft, never a photograph: a generated
picture should not pass for a live view, even before anyone reads its label.
"""
from __future__ import annotations

import calendar
import logging
import math
import re
from datetime import datetime
from typing import Callable

from . import geo, santa as customs, sun
from .contracts import GENERATED_BARE_LABEL, GENERATED_LABEL, GENERATED_SANTA_LABEL, SANTA_OLD
from .providers.feeds import rain_falls

log = logging.getLogger("data_media_machine.imagine")

BASE_TEMPERATURE, RETRY_TEMPERATURE, MAX_NEW_TOKENS = 0.9, 0.5, 260
#: Fresh tries at one prompt before the plain backup is used.
TRIES = 3
STILL_WORDS, MOTION_WORDS = (20, 130), (12, 90)
#: With a bare "Folk print" the image model made something that looked like a photo of Madrid.
STYLE_WORDS = (6, 35)

STILL_PROMPT = """You write one prompt for an AI that paints a picture. Use the facts you are given and be concrete: say what can be seen.
1. Choose an art style that belongs to this place: a folk or classic kind of painting, print or craft. Never a photo, and name no artist. In "style", name it and say how it looks: its outlines, colours and surface, in 8 to 20 words.
2. Choose a viewpoint and a distance that make the picture exciting.
3. Show the main subject in the middle of an action, looking exactly as described. Add no other travellers.
4. Around it, show the buildings, materials, colours and plants that are typical of this place. Name the place.
Keep to the hour, the season and the weather in the facts. If it is night, write that it is dark and what gives light. Leave out written words and signs.
Write 45 to 90 words in English. Reply with JSON only: {"style": "...", "still": "..."}"""

MOTION_PROMPT = """You write one prompt for an AI that turns a picture into a video of four seconds. You are given the picture.
Say what moves, in this order, in the present tense:
1. one big, clear action of the main subject
2. two small movements around it
3. one slow camera move
Only things that are in the picture move. The main subject stays whole and in view until the end. Keep the hour and the weather.
Write 25 to 60 words in English. Reply with JSON only: {"motion": "..."}"""

#: How each team travels, in words. "They" fits one traveller or several.
RIDES = {
    "nine reindeer": "in a big red sleigh full of parcels, pulled by nine reindeer in pairs, the first one with a glowing red nose",
    "eight reindeer": "in a big sleigh full of parcels, pulled by eight reindeer in pairs",
    "four reindeer": "in a sleigh full of parcels, pulled by four reindeer in pairs",
    "two reindeer": "in a sleigh full of parcels, pulled by two reindeer side by side",
    "one reindeer": "in a small sleigh, pulled by one reindeer",
    "troika": "in a painted sleigh pulled by a troika, three white horses side by side",
    "horse sleigh": "in a sleigh pulled by one white horse",
    "kangaroos": "in a red sleigh full of parcels, pulled by six brown kangaroos in pairs",
    "goats": "in a wooden sleigh full of parcels, pulled by two goats side by side",
    "white horse": "riding a white horse",
    "donkey": "riding a donkey",
    "three camels": "riding three camels, one behind the other",
    "three horses": "riding three horses, one behind the other",
    "camel, horse and elephant": "one riding a camel, one a horse and one an elephant, one behind the other",
    "broom": "riding a broomstick, with a sack of presents on it",
    "canoe": "paddling a wooden outrigger canoe full of parcels",
    "on foot": "walking, with a sack of presents",
}
#: What must stay in the picture: one word of these, per kind of team.
KEYWORDS = {"broom": ("broom",), "canoe": ("canoe",), "kangaroos": ("kangaroo",), "goats": ("goat",), "troika": ("horse", "troika"),
            "white horse": ("horse",), "horse sleigh": ("horse",), "three horses": ("horse",), "donkey": ("donkey",), "camel": ("camel",),
            "three camels": ("camel",), "camel, horse and elephant": ("camel", "elephant"), "bell": ("bell",),
            "on foot": ("walk", "foot", "step", "strid", "stroll")}
#: What the way of travelling means for the picture, in a town and out in the open.
WAYS = {"air": "flying through the air, low between the houses", "roofs": "riding over the rooftops", "street": "on the ground, coming down the street"}
WAYS_OUTSIDE = {"air": "flying low over the ground", "roofs": "flying low over the ground", "street": "on the ground, coming across the open land"}

_COLOURS = {"red": (190, 28, 34), "dark red": (120, 30, 36), "white": (242, 242, 238), "cream": (222, 206, 180), "grey": (128, 126, 128),
            "dark brown": (90, 66, 48), "brown": (132, 84, 52), "reddish brown": (150, 80, 60), "gold": (226, 180, 70), "straw": (224, 196, 128),
            "green": (40, 100, 60), "teal": (40, 110, 90), "blue": (40, 84, 170), "light blue": (150, 200, 232), "purple": (112, 44, 128),
            "dark violet": (74, 58, 76), "ochre": (200, 140, 40), "black": (30, 30, 34), "yellow": (240, 210, 120), "pink": (226, 160, 150)}
_HATS = {"pompom": "a {c} cap with a white pompom", "mitre": "a tall {c} bishop's mitre", "crown": "a golden crown", "fur": "a round {c} hat with a white fur edge",
         "scarf": "a {c} headscarf", "holly": "a crown of holly", "hood": "a {c} hood", "straw": "a straw sun hat", "horns": "a fur hood with goat horns",
         "felt": "a small felt cap"}
_STAFFS = {"crosier": "a golden bishop's staff", "ice": "a staff with an ice crystal on top", "wood": "a wooden staff"}
_CLOTHES = "robe|dress|coat|gown|cloak|mantle|vestment|garment|outfit|suit|kaftan|tunic|shawl|cassock|fur|cape|jacket|clothes"
#: Weather a picture may only show when the data has it.
_WET = {"rain": r"\brain(?!bow|deer)\w*|\bdrizzl\w*|\bdownpour|\bpuddle\w*", "snow": r"\bsnow(?!-white)\w*|\bblizzard",
        "fog": r"\bfog\w*|\bmists?\b|\bmisty\b", "thunder": r"\bthunder(?!ous)\w*|\blightning\b|\bstorm\w*"}
_SNOWFALL = r"\bfalling snow\w*|\bsnow(?: is|s)? (?:falls|falling|drifts down)|\bsnow(?:fall|flake|storm)\w*|\bblizzard\w*"
_HAS = {"snow": ("snow",), "fog": ("fog",), "thunder": ("thunder", "storm")}
#: What belongs to one season. Kyoto had cherry blossoms in December until this was checked.
_SEASONS = {"spring": r"\bblossom\w*|\bsakura|\btulips?\b", "summer": r"\bmid-?summer|\bsunflowers?\b",
            "autumn": r"\bautumn\w*|\bmaple leaves|\bfallen leaves|\bgolden leaves", "winter": r"\bmid-?winter|\bwintry"}
_NEVER = r"\bphoto\w*|\bfootage\b|\blive (?:view|camera|feed)|\bwebcam|\bcctv\b|\bwatermark"
#: A style has to be one of these, in any words.
_ART = (r"paint|illustrat|watercolou?r|gouache|engrav|etching|print|woodcut|woodblock|lithograph|drawing|drawn|sketch|\bink|pastel|charcoal|crayon|"
        r"fresco|mosaic|tapestry|embroider|textile|quilt|batik|collage|paper|papier|puppet|miniature|diorama|model|clay|ceramic|tile|porcelain|carv|wood|"
        r"felt|lacquer|enamel|stained[- ]glass|relief|mural|poster|postcard|animat|cartoon|comic|\bart\b|tempera|canvas|folk|icon|scroll|glass")
_DARK = r"\bnight|\bdark(?! (?:violet|purple|red|blue|brown|green|grey|gray))"      # "a dark violet cape" is not a night
_LAMPS = r"\bmoon|\bstar(?!t)|\blamp|\blantern|\bcandle|\bglow|\blit\b|\blights?\b|\bfire"
_BRIGHT = r"\bnight|\bmoon|\bmidnight|\bstarry"
#: What cannot be seen when clouds cover the whole sky. "The sun behind clouds" is fine.
_CLEAR = (r"\bsun(?:ny|light|lit|shine|beams?|rays?|set|rise)\b|\bgolden (?:sun\w*|hour|daylight)|\bblue sky|\bmoon\w*|"
          r"\bstars\b|\bstar(?:ry|light|lit)\b|\b(?:clear|cloudless) sk(?:y|ies)")
_HOLY = r"\bchild|\bbab(?:y|ies)\b|\binfant|\bangel|\bjesus|\bchrist\b|\bsaint|\bsanta|\bman\b|\bwoman\b|\bfigure\b|\bperson"


def colour_name(rgb) -> str:
    return min(_COLOURS, key=lambda name: math.dist(_COLOURS[name], rgb))


def _dressed(look: dict) -> str:
    """One traveller in words, from the same description the drawn figure is made of."""
    woman = look.get("hat") == "scarf" or (look.get("hair") and not look.get("beard"))
    robe = colour_name(look["robe"])
    hat = _HATS[look.get("hat", "pompom")].format(c=colour_name(look.get("hat_colour", look["robe"])))
    beard = f"a {'long' if look.get('beard_long', 0.3) >= 0.36 else 'short' if look.get('beard_long', 0.3) < 0.2 else 'full'} {colour_name(look['beard'])} beard" if look.get("beard") else ""
    small = "very small " if look.get("tall", 1) < 0.7 else ""
    who = f"{'a ' + small if small else 'an '}old woman with a kind face" if woman else f"a {small}man with {beard}" if beard else f"a {small}man"
    parts = [f"{who}, in a long {robe} {'dress and shawl' if woman else 'robe'}", hat]
    if look.get("cape"):
        parts.append(f"a {colour_name(look['cape'])} cape")
    if look.get("staff"):
        parts.append(_STAFFS[look["staff"]] + " in one hand")
    if look.get("tree"):
        parts.append("a little fir tree with lit candles in one arm")
    text = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]
    if look.get("beside"):
        text += f", with a {look['beside']} beside"
    if look.get("friend"):
        text += ", next to a young woman in a light blue coat with white fur"
    return text


def traveller_in_words(plan: dict) -> str:
    """Who is in the picture, how dressed and how travelling, from Santa mode's plan."""
    look, team = plan["look"], plan["team"]
    if team == "bell":
        return "a small golden bell with a red ribbon, ringing by itself in the air, with a few parcels floating behind it, and nobody to be seen"
    if team == "camel":
        return "a camel walking alone, with colourful parcels on its back and no rider"
    if look.get("file"):
        each = [_dressed({**look, **one}) for one in look["file"]]
        people = f"{len(each)} travellers: " + "; ".join(each) + ";"
    else:
        people = _dressed(look)
    return f"{people.rstrip(';')}; {RIDES[team]}" if look.get("file") else f"{people}, {RIDES[team]}"


def _must_say(plan: dict) -> list[list[str]]:
    """What makes this traveller recognisable, as ``[words to ask for, pattern to look for]``.
    The prompt for the still needs all of it: the image model knows nothing else about them.
    The first row is how they travel."""
    look, keys = plan["look"], KEYWORDS.get(plan["team"], ("reindeer",))
    rows = [[keys[0], "|".join(keys)]]
    if plan["team"] in ("bell", "camel"):
        return rows
    if "sleigh" in RIDES[plan["team"]]:            # Santa ran after a sleigh full of kangaroos until this was asked for
        rows.append(["sits in the sleigh", r"\b(?:s[ia]t\w*|seated|r[io]d\w+|driv\w+|drove|steer\w*|stand\w*|aboard)\b(?:\W+\w+){0,5}?\W+(?:sleigh|sled)"])
    who = plan["who"].removeprefix("the ")
    known = max(who.split(), key=len)
    rows.append([who, "|".join(dict.fromkeys(re.escape(name) for name in (known, geo.fold(known))))])
    if look.get("file"):
        count = {2: "two", 3: "three"}.get(len(look["file"]), "several")
        return [*rows, [count, f"{count}|travell?ers|kings|group"]]
    woman = look.get("hat") == "scarf" or (look.get("hair") and not look.get("beard"))
    if woman:
        rows.append(["old woman", r"\bold\b|elderly|\baged\b|grandmother"])
    if look.get("beard"):
        rows.append(["beard", "beard"])
    colour = colour_name(look["robe"]).split()[-1]
    same = {"violet": "violet|purple", "grey": "gr[ae]y", "teal": "teal|green"}.get(colour, colour)
    return [*rows, [f"{colour} {'dress' if woman else 'robe'}", rf"\b(?:{same})\b(?:\W+\w+){{0,3}}?\W+(?:{_CLOTHES})"]]


def _covered(weather: dict) -> bool:
    """Whether clouds hide the sun, the moon and the stars."""
    said, cloud = weather.get("condition") or "", weather.get("cloud_pct")
    return "overcast" in said or (cloud >= 85 if cloud is not None else any(w in said for w in ("rain", "drizzle", "shower", "snow", "fog", "thunder")))


def _light(alt: float, covered: bool = False) -> str:
    if covered:
        return "night" if alt < -8 else "dusk, grey under the clouds" if alt < 0 else "dim daylight, the low sun behind clouds" if alt < 12 else "grey daylight"
    return "night" if alt < -8 else "dusk, the sky still blue" if alt < 0 else "low golden sun" if alt < 12 else "daylight"


def _season(lat: float, month: int) -> str:
    """The season, or "" in the tropics, where the four do not fit."""
    return "" if abs(lat) < 23.5 else ("winter", "spring", "summer", "autumn")[(month % 12 // 3 + (2 if lat < 0 else 0)) % 4]


def _of_the_map(place) -> list[str]:
    """What the open map knows of the houses around here, in a few words."""
    import numpy as np

    if place is None or not place.buildings:
        return ["open land with hardly any buildings"] if place is not None else []
    near = [b for b in place.buildings if math.hypot(*b.centre) < 700 and b.height - b.base > 2.5] or place.buildings
    floors = max(1, round(float(np.median([b.height for b in near])) / 3.2))
    facts = [f"most houses here have {floors} floor{'s' if floors > 1 else ''}"]
    tallest = max(b.height for b in near)
    if tallest > 60:
        facts.append(f"the tallest building near is about {round(tallest, -1):.0f} metres high")
    sloping = [b for b in near if b.roof]
    if len(sloping) >= 8:
        facts.append("many pitched roofs" if len(sloping) > len(near) / 4 else "some pitched roofs")
    for what, colours in (("walls", [b.colour for b in near if b.colour]), ("roofs", [b.roof_colour for b in near if b.roof_colour])):
        names = [{"gold": "yellow", "straw": "light yellow"}.get(name, name) for name in map(colour_name, colours)]
        if len(names) >= 8:
            facts.append(f"{what} often {max(set(names), key=names.count)}")
    if any(np.hypot(*np.asarray(ring, float)[:, :2].T).min() < 600 for ring in place.water):
        facts.append("water close by")
    return facts


def brief(bundle: dict, place, now: float) -> dict:
    """Everything the prompts of one shot are made of. Plain data, so it travels with the shot."""
    loc, plan = bundle["location"], bundle.get("santa")
    weather = (plan or {}).get("weather") or ((bundle.get("lanes") or {}).get("weather") or {}).get("data") or {}
    at = plan["at"] if plan else now
    country = geo.country_name(loc["country"]) if loc.get("country") else ""
    old = bool(plan) and plan.get("mode") == SANTA_OLD
    local = datetime.fromtimestamp(at, sun._zone(loc.get("timezone") or "UTC"))
    here, covered = geo.setting_of(loc), _covered(weather)
    if here == geo.WATER and place is not None:
        here = geo.LAND                      # an island too small for the outlines of the Earth
    near = re.sub(r"^(?:Open water near|Near) ", "", loc["name"]) if country and here != geo.TOWN else ""
    # ``place`` is what the still has to say, ``where`` the whole of it
    if here == geo.TOWN:
        name = loc["name"]
        where = ", ".join(dict.fromkeys(p for p in (name, loc.get("admin1"), country and customs._in_a_sentence(country)) if p))
    else:
        name = "the open sea" if here == geo.WATER else "empty land" if place is None else "countryside"
        where = name + (f" near {near}, {customs._in_a_sentence(country)}" if near else "" if here == geo.WATER else " far from any town")
        name = near if near and here == geo.LAND else name
    out = {
        "place": name, "where": where, "setting": here, "near": near, "region": loc.get("admin1") or "", "country": country, "at": at,
        "position": "" if country else f"{abs(loc['lat']):.0f} degrees {'north' if loc['lat'] >= 0 else 'south'}, "
                                       f"{abs(loc['lon']):.0f} degrees {'east' if loc['lon'] >= 0 else 'west'}",
        "hour": local.strftime("%H:%M"), "month": calendar.month_name[local.month], "season": _season(loc["lat"], local.month),
        "light": _light(sun.sun_position(loc["lat"], loc["lon"], at)[0], covered), "covered": covered, "condition": weather.get("condition") or "",
        "temp_c": weather.get("temp_c"), "wind_kmh": weather.get("wind_kmh"), "snow_cm": round((weather.get("snow_m") or 0) * 100),
        "map": ["water to the horizon and no land"] if here == geo.WATER else ["open land with no town and no houses"] if here == geo.LAND and place is None
        else _of_the_map(place),
        "sights": [name for name, *_at in place.landmarks[:3]] if place is not None and not old else [], "old": old,
    }
    if plan:
        way = "gliding through the air by itself" if plan["team"] == "bell" else "flying low over the waves" if here == geo.WATER \
            else (WAYS if here == geo.TOWN else WAYS_OUTSIDE)[plan["way"]]
        out["traveller"] = {"who": plan["who"], "words": traveller_in_words(plan), "team": plan["team"], "way": way, "must": _must_say(plan)}
    return out


def _weather_known(told: dict) -> bool:
    return bool(told["condition"]) and told["condition"] != "no weather reported"


def label_for(told: dict) -> str:
    """What a picture made from this brief has to say about itself."""
    if told.get("traveller"):
        return GENERATED_SANTA_LABEL
    return GENERATED_LABEL if told["map"] and _weather_known(told) else GENERATED_BARE_LABEL


def _weather_words(told: dict, light: bool = True) -> str:
    bits = [told["light"]] if light else []
    if _weather_known(told):
        bits.append(told["condition"])
    if (told["temp_c"] if told["temp_c"] is not None else 10) <= 0:
        bits.append("freezing cold")
    if (told["wind_kmh"] or 0) >= 30:
        bits.append("strong wind")
    return ", ".join(bits) or "not known"


def _not_here(told: dict) -> list[str]:
    """The kinds of weather the data does not have. Snow may also lie on the ground."""
    has = {kind: any(word in told["condition"] for word in words) for kind, words in _HAS.items()}
    has.update(rain=rain_falls(told["condition"]), snow=has["snow"] or bool(told["snow_cm"]))
    return [kind for kind in _WET if not has[kind]]


def facts_for(told: dict) -> str:
    """The brief as the list of facts the language model gets."""
    rows = [f"Place: {told['where']}", f"Hour: {told['hour']}, {told['light']}", f"Month: {', '.join(filter(None, (told['month'], told['season'])))}",
            f"Weather: {_weather_words(told, light=False)}. " + (f"There is no {' and no '.join(_not_here(told))}" if _weather_known(told)
                                                                 else f"Show no {' and no '.join(_not_here(told))}")]
    if told["position"]:
        rows.insert(1, f"Position: {told['position']}. Show the kind of {'sea' if told['setting'] == geo.WATER else 'land'} that lies there")
    if told["covered"]:
        rows.append("Sky: covered by clouds, with no " + ("moon and no stars" if told["light"] == "night" else "sunshine") + " to be seen")
    if told["snow_cm"]:
        rows.append(f"Snow: {told['snow_cm']} centimetres lie on the ground and the roofs" + ("" if "snow" in told["condition"] else ". No snow is falling"))
    if told["temp_c"] is not None:
        rows.append(f"Temperature: {round(told['temp_c'])} degrees Celsius")
    rows += [f"From the map: {'; '.join(told['map'])}"] if told["map"] else []
    rows += [f"Sights near: {', '.join(told['sights'])}"] if told["sights"] else []
    if told["old"]:
        rows.append("Time: around 1900, with gas lamps and carriages, long before cars")
    if told.get("traveller"):
        t = told["traveller"]
        rows.append(f"Main subject: {t['who']}: {t['words']}. {t['way'].capitalize()}")
        rows.append("The still has to say: " + ", ".join([told["place"], *(row[0] for row in t["must"])]))
    else:
        rows.append("Main subject: " + _SCENES[told["setting"]][0])
    return "\n".join("- " + row for row in rows)


#: Without a traveller: the subject for the model, and for the plain still and movement.
_SCENES = {geo.TOWN: ("everyday life in this place at this hour", "Everyday life", "People pass by"),
           geo.LAND: ("the wide land and the weather over it, with nobody there", "Wide open country under a big sky", "The wind moves over the land"),
           geo.WATER: ("the waves and the weather over them, with nobody there", "Long waves under a big sky", "Waves roll past")}


def plain_still(told: dict) -> dict:
    """The backup for the still: the facts written out by code."""
    t = told.get("traveller")
    subject = f"{t['words'][0].upper()}{t['words'][1:]}, {t['way']}" if t else _SCENES[told["setting"]][1]
    return {"style": "Hand-coloured print of about 1900 with fine black outlines, flat faded colours and paper grain" if told["old"]
            else "Painted storybook illustration with clear outlines, flat warm colours and visible brushstrokes",
            "still": f"{subject}, {'on' if told['setting'] == geo.WATER else 'in'} {told['where']}. {'; '.join(told['map']).capitalize() or 'Typical houses of the place'}. {_weather_words(told).capitalize()}."}


def plain_motion(told: dict) -> dict:
    """The backup for the movement."""
    team = (told.get("traveller") or {}).get("team")
    action = "The bell swings from side to side and comes closer" if team == "bell" else "The travellers come closer and pass by" if team \
        else "People and carriages pass by" if told["old"] and told["setting"] == geo.TOWN else _SCENES[told["setting"]][2]
    return {"motion": f"{action}. The light flickers softly. The camera glides slowly forward."}


def _without_names(told: dict, text: str) -> str:
    """The text without the names the facts gave: Santa Marta is no saint in the picture,
    and the letters of Hu\u1ebf are not foreign there."""
    for name in (told["place"], told["near"], told["region"], told["country"], *told["sights"]):
        for spelt in filter(None, {name, geo.fold(name)}):
            text = re.sub(rf"(?<!\w){re.escape(spelt)}(?!\w)", " ", text, flags=re.I)
    return text


def _problem(told: dict, field: str, text, limits: tuple[int, int]) -> str | None:
    """Why one text of a reply does not keep to the facts, or None. Said so that a small
    model can put it right."""
    if not isinstance(text, str) or not text.strip():
        return f'the JSON object needs a text field "{field}"'
    count, t = len(text.split()), told.get("traveller") or {}
    if not limits[0] <= count <= limits[1]:
        return f'"{field}" has {count} words. Write between {limits[0] + 10} and {limits[1] - 20} words'
    plain = _without_names(told, text)
    if any(c.isalpha() and ord(c) > 0x24F for c in plain):
        return f'"{field}" must be in English letters only'
    if found := re.search(_NEVER, plain, re.I):
        return f'"{field}" must not say "{found.group(0)}"'
    if t.get("team") == "bell" and (found := re.search(_HOLY, plain, re.I)):
        return f'show only the bell and nobody at all: leave out "{found.group(0)}"'
    plain = plain.replace(t["who"], "") if t.get("who") else plain
    for kind in _not_here(told):
        if found := re.search(_WET[kind], plain, re.I):
            return f'the weather is "{told["condition"] or "dry"}": leave out "{found.group(0)}"'
    if "snow" not in told["condition"] and (found := re.search(_SNOWFALL, plain, re.I)):
        return f'no snow is falling: leave out "{found.group(0)}"'
    for season, pattern in _SEASONS.items():
        if told["season"] not in ("", season) and (found := re.search(pattern, plain, re.I)):
            return f'it is {told["season"]}: leave out "{found.group(0)}"'
    if "daylight" in told["light"] and (found := re.search(_BRIGHT, plain, re.I)):
        return f'it is day: leave out "{found.group(0)}"'
    if told["covered"] and (found := re.search(_CLEAR, plain, re.I)):
        return f'clouds cover the sky: leave out "{found.group(0)}"'
    # The still needs everything the traveller is known by, the movement only how they travel.
    must = t.get("must", []) if field == "still" else t.get("must", [])[:1]
    lost = [words for words, pattern in must if not re.search(pattern, text, re.I)]
    return f'"{field}" must show the main subject as described: also say ' + " and ".join(f'"{word}"' for word in lost) if lost else None


def still_check(told: dict) -> Callable[[dict], str | None]:
    """A check for one reply about the still: why it cannot be used, or None."""
    named = ["sea", "ocean", "wave"] if told["setting"] == geo.WATER else [geo.fold(n) for n in (told["place"], told["country"]) if n]
    if told["setting"] == geo.LAND and not told["near"]:
        named = [""]                         # a spot with no name

    def check(reply: dict) -> str | None:
        style = reply.get("style")
        if not isinstance(style, str) or not re.search(_ART, style, re.I):
            return '"style" must name a kind of painting, print or craft'
        if not STYLE_WORDS[0] <= len(style.split()) <= STYLE_WORDS[1]:
            return '"style" must also say how the outlines, the colours and the surface look, in 8 to 20 words'
        if found := re.search(_NEVER, style, re.I):
            return f'"style" must not say "{found.group(0)}"'
        if problem := _problem(told, "still", reply.get("still"), STILL_WORDS):
            return problem
        if told["light"] == "night" and not (re.search(_DARK, reply["still"], re.I) and re.search(_LAMPS, reply["still"], re.I)):
            return f'it is night: "still" must say that it is dark, and what gives light: {"" if told["covered"] else "the moon, "}lamps or lit windows'
        if not any(name in geo.fold(reply["still"]) for name in named):
            return f'"still" must name the place, {told["place"]}'
        return None

    return check


def motion_check(told: dict) -> Callable[[dict], str | None]:
    return lambda reply: _problem(told, "motion", reply.get("motion"), MOTION_WORDS)


def _tidy(text: str) -> str:
    text = " ".join(str(text).split())
    return text if text[-1:] in ".!?" else text + "."


def _in_style(style: str, still: str) -> str:
    """The style first and last: said once, the image model can lose it over a long scene."""
    return f"{style}. {_tidy(still)} {style}."


def _ask(gen, system: str, question: str, check) -> dict | None:
    """The first reply that passes ``check``, out of a few fresh tries, or None. Each try
    may also repair itself once: it is shown its reply and what was wrong with it."""
    from .llm.structured import StructuredCallFailed, structured_call

    for k in range(TRIES):
        try:
            return structured_call(messages=[{"role": "system", "content": system}, {"role": "user", "content": question}], generate=gen, validate=check,
                                   base_temperature=BASE_TEMPERATURE, structural_retry_temperature=RETRY_TEMPERATURE,
                                   max_new_tokens=MAX_NEW_TOKENS, max_attempts=2, helper_name="write_prompts")
        except StructuredCallFailed as exc:
            log.info("[DMM.imagine] try %d was not used: %s", k + 1, exc.last_error)
    return None


def _write(gen, briefs: list[dict], out: list[dict]) -> None:
    """Fill ``out`` shot by shot. All shots of a report share the style of the first, and
    each is told what was shown before it, so that they differ."""
    style, shown = "", []
    for i, told in enumerate(briefs):
        question = "Facts:\n" + facts_for(told)
        if style:
            question += f"\n- Art style, already chosen: {style}\n- Already shown: {' / '.join(shown)}\nShow another spot, from another distance."
        still = _ask(gen, STILL_PROMPT, question, still_check(told))
        if still:
            style = style or " ".join(still["style"].split()).rstrip(".")
            shown.append(" ".join(still["still"].split()[:25]))
            out[i].update(still=_in_style(style, still["still"]), by="ai")
        picture = "Picture: " + out[i]["still"] + "\nHour and weather: " + _weather_words(told)
        motion = _ask(gen, MOTION_PROMPT, picture, motion_check(told))
        if motion:
            out[i].update(motion=_tidy(motion["motion"]), by="ai" if still else "ai, plain still")
        elif still:
            out[i]["by"] = "ai, plain motion"


def write_prompts(briefs: list[dict], seed: int = 0, generate: Callable[..., str] | None = None) -> list[dict]:
    """``{"still", "motion", "by"}`` for every brief. ``by`` says who wrote it: "ai", or
    "plain" when the language model is missing, busy or keeps breaking the facts. Never
    raises for that. ``generate`` is a test seam, as in :mod:`dmm.llm.rewrite`."""
    from .llm.loader import ModelMissing, find_model, loaded_llm
    from .paths import redact

    out = []
    for told in briefs:
        still = plain_still(told)
        out.append({"still": _in_style(still["style"], still["still"]), "motion": plain_motion(told)["motion"], "by": "plain"})
    try:
        if generate is not None:
            _write(generate, briefs, out)
        elif find_model() is None:
            log.info("[DMM.imagine] Qwen3.5-4B is not on this computer; the prompts are written plainly")
        else:
            with loaded_llm(seed=seed) as gen:
                _write(gen, briefs, out)
    except ModelMissing as exc:
        log.info("[DMM.imagine] no language model (%s); the prompts are written plainly", exc)
    except Exception as exc:  # noqa: BLE001 -- a helper that fails must not cost the report
        log.warning("[DMM.imagine] the language model stopped (%s: %s); the rest is written plainly", type(exc).__name__, redact(str(exc)))
    return out
