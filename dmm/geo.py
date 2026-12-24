"""Place lookup: text or coordinates in, a Location record out.

Order of lookup:
  1. Coordinates ("64.14, -21.94", "64.14N 21.94W") are used as given; the
     name and time zone come from the nearest bundled city. Far from any, the
     bundled outlines of the Earth tell land from water.
  2. A place name is matched against the bundled GeoNames table (offline,
     34,000 cities over 15,000 people), optionally narrowed by a region or
     country after a comma: "Springfield, IL", "Paris, France", "Perth, AU".
  3. If nothing matches offline, Open-Meteo's geocoder is asked (keyless).

GeoNames data is CC BY 4.0 (credited on screen).
"""
from __future__ import annotations

import gzip
import math
import random
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .contracts import Location

DATA = Path(__file__).resolve().parent / "data"
GEONAMES_CREDIT = "Place names: GeoNames (CC BY 4.0)"
DEFAULT_RADIUS_KM = 50.0
NEAR_CITY_KM = 40.0          # within this, coordinates take the city's name
COAST_KM = 10.0              # beyond this, water off a town is open water
TIMEZONE_FROM_CITY_KM = 400.0  # within this, coordinates take the city's time zone
GEOCODER_HOSTS = ("geocoding-api.open-meteo.com",)
#: What is found at a place.
FEET, MILE_KM = 3.28084, 1.609344
IN_FEET = frozenset(("US", "LR", "MM", "PR", "GU", "VI", "AS", "MP"))     # and in miles and degrees Fahrenheit

TOWN, LAND, WATER = "town", "land", "water"


class LocateError(ValueError):
    pass


@dataclass(frozen=True)
class Place:
    name: str
    ascii_name: str
    lat: float
    lon: float
    country: str
    admin1: str
    population: int
    timezone: str


def fold(text: str) -> str:
    """Lowercase, strip accents and punctuation: 'Reykjavík' -> 'reykjavik'."""
    norm = unicodedata.normalize("NFKD", text)
    norm = "".join(c for c in norm if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", norm.lower()).strip()


_CITY_PARTS = re.compile(r"(Paris|Lyon|Marseille|Budapest) (\d|[IVX]+\. )")
_ASIDE = re.compile(r" \((?:Kreis \d+|balance|Estate|I & II|[^)]*Dist\.)\)")


def _plain(name: str, country: str) -> str:
    """The name a person would say. A few rows of the list are parts of a city ("Paris 15
    Vaugirard"), hold two names ("Donostia / San Sebastián") or somebody's note."""
    name = name.split(" DUPLICATE OF ")[0]
    if country == "RO" and re.fullmatch(r"Sector \d", name):
        return "Bucharest"
    part = _CITY_PARTS.match(name) if country in ("FR", "HU") else None
    if part:
        return part[1]
    if name.endswith(" (balance)"):
        name = name.removeprefix("City of ")
    halves = _ASIDE.sub("", name).split(" / ")
    return halves[0 if country == "US" else -1].replace("/", "-")


@lru_cache(maxsize=1)
def places() -> tuple[Place, ...]:
    out = []
    with gzip.open(DATA / "places.tsv.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) != 8:
                continue
            name = _plain(f[0], f[4]) if re.search(r"[/(\d]|kerület", f[0]) else f[0]
            out.append(Place(name, f[1], float(f[2]), float(f[3]), f[4], f[5], int(f[6]), f[7]))
    return tuple(out)


@lru_cache(maxsize=1)
def _name_index() -> dict[str, list[int]]:
    idx: dict[str, list[int]] = {}
    for i, p in enumerate(places()):
        for key in {fold(p.name), *map(fold, (p.ascii_name, *p.ascii_name.split(" / ")))}:
            idx.setdefault(key, []).append(i)
    return idx


@lru_cache(maxsize=1)
def admin1_names() -> dict[str, str]:
    out = {}
    with open(DATA / "admin1.tsv", encoding="utf-8") as fh:
        for line in fh:
            code, _, name = line.rstrip("\n").partition("\t")
            out[code] = name
    return out


@lru_cache(maxsize=1)
def countries() -> dict[str, tuple[str, str]]:
    """ISO2 -> (ISO3, name)."""
    out = {}
    with open(DATA / "countries.tsv", encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) == 3:
                out[f[0]] = (f[1], f[2].strip())
    return out


def country_name(iso2: str) -> str:
    return countries().get(iso2, ("", iso2))[1]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def nearest_place(lat: float, lon: float) -> tuple[Place, float]:
    best, best_d = None, float("inf")
    coslat = max(0.05, math.cos(math.radians(lat)))
    for p in places():
        # cheap equirectangular prefilter before the exact distance
        dx = (p.lon - lon + 540) % 360 - 180
        approx = 111.2 * math.hypot(p.lat - lat, dx * coslat)
        if approx < best_d + 50:
            d = haversine_km(lat, lon, p.lat, p.lon)
            if d < best_d:
                best, best_d = p, d
    if best is None:
        raise LocateError("the bundled place table is empty")
    return best, best_d


def on_land(lat: float, lon: float) -> bool:
    """Whether a point is dry on the bundled outlines (Natural Earth, 1:50 million). Small
    islands are not on them."""
    from .globe import _inside, _world

    world = _world()
    dry, lakes = (sum(_inside(lon, lat, ring) for ring in world[name].lonlat) % 2 for name in ("land50", "lakes"))
    return bool(dry and not lakes)


def setting_of(loc: Location) -> str:
    """TOWN, LAND or WATER. A location from an older version does not say."""
    return loc.get("setting") or (TOWN if loc.get("country") else WATER)


_COORD_RE = re.compile(
    r"^\s*(-?\d+(?:\.\d+)?)\s*°?\s*([NSns])?\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*°?\s*([EWew])?\s*$")


def parse_coordinates(text: str) -> tuple[float, float] | None:
    m = _COORD_RE.match(text or "")
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(3))
    if m.group(2) and m.group(2).upper() == "S":
        lat = -abs(lat)
    if m.group(4) and m.group(4).upper() == "W":
        lon = -abs(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise LocateError("coordinates out of range")
    return lat, lon


def _sea_timezone(lon: float) -> str:
    offset = round(lon / 15.0)
    if offset == 0:
        return "UTC"
    # POSIX sign convention: Etc/GMT+8 is eight hours BEHIND UTC.
    return f"Etc/GMT{'-' if offset > 0 else '+'}{abs(offset)}"


def _qualifier_matches(p: Place, qual: str) -> bool:
    q = fold(qual)
    if not q:
        return True
    iso3, cname = countries().get(p.country, ("", ""))
    if q in (p.country.lower(), iso3.lower(), fold(cname)):
        return True
    if q == p.admin1.lower() or q == fold(admin1_names().get(f"{p.country}.{p.admin1}", "")):
        return True
    aliases = {"usa": "US", "united states": "US", "uk": "GB", "england": "GB", "britain": "GB",
               "great britain": "GB", "scotland": "GB", "wales": "GB"}
    return aliases.get(q) == p.country


def search(text: str) -> list[Place]:
    """Bundled matches for 'name[, region][, country]', most populous first."""
    parts = [s.strip() for s in text.split(",") if s.strip()]
    if not parts:
        return []
    hits = [places()[i] for i in _name_index().get(fold(parts[0]), [])]
    for qual in parts[1:]:
        hits = [p for p in hits if _qualifier_matches(p, qual)]
    return sorted(hits, key=lambda p: -p.population)


def _from_place(p: Place, radius_km: float, source: str) -> Location:
    return Location(name=p.name, country=p.country,
                    admin1=admin1_names().get(f"{p.country}.{p.admin1}", ""),
                    lat=p.lat, lon=p.lon, timezone=p.timezone or "UTC",
                    radius_km=radius_km, source=source, setting=TOWN)


def _geocode_online(text: str, radius_km: float) -> Location | None:
    from . import net  # local import keeps geo usable without the net module

    name = text.split(",")[0].strip()
    url = ("https://geocoding-api.open-meteo.com/v1/search?"
           + urllib.parse.urlencode({"name": name, "count": 10, "language": "en", "format": "json"}))
    try:
        data, _ = net.fetch_json(url, allowed_hosts=GEOCODER_HOSTS, timeout=10)
    except net.FetchError:
        return None
    results = data.get("results") or []
    quals = [s.strip() for s in text.split(",")[1:] if s.strip()]
    for r in results:
        cc = (r.get("country_code") or "").upper()
        ok = all(fold(q) in (cc.lower(), fold(r.get("country", "")), fold(r.get("admin1", ""))) for q in quals)
        if ok:
            return Location(name=r.get("name", name), country=cc, admin1=r.get("admin1", "") or "",
                            lat=float(r["latitude"]), lon=float(r["longitude"]),
                            timezone=r.get("timezone") or "UTC", radius_km=radius_km,
                            source="open_meteo_geocoder", setting=TOWN)
    return None


def locate(text: str, radius_km: float = DEFAULT_RADIUS_KM, allow_online: bool = True) -> Location:
    """Resolve place text or coordinates to a Location. Raises LocateError."""
    text = (text or "").strip()
    if not text:
        raise LocateError("type a place name or coordinates")
    coords = parse_coordinates(text)
    if coords is not None:
        lat, lon = coords
        p, d = nearest_place(lat, lon)
        dry = d <= COAST_KM or on_land(lat, lon)          # the outlines are too coarse for a harbour
        here = WATER if not dry else TOWN if d <= NEAR_CITY_KM else LAND
        if here == TOWN:
            name, country, admin1 = p.name, p.country, admin1_names().get(f"{p.country}.{p.admin1}", "")
        else:
            name = f"{'Near' if here == LAND else 'Open water near'} {p.name}" if d < 300 else _describe_coords(lat, lon)
            country, admin1 = ("", "") if d >= 300 else (p.country, "")
        tz = p.timezone if d <= TIMEZONE_FROM_CITY_KM and p.timezone else _sea_timezone(lon)
        return Location(name=name, country=country, admin1=admin1, lat=lat, lon=lon,
                        timezone=tz, radius_km=radius_km, source="coordinates", setting=here)
    hits = search(text)
    if hits:
        return _from_place(hits[0], radius_km, "geonames_bundled")
    if allow_online:
        loc = _geocode_online(text, radius_km)
        if loc is not None:
            return loc
    raise LocateError(f"no place found for '{text}'; try adding a country, or type coordinates")


def random_location(seed: int, radius_km: float = DEFAULT_RADIUS_KM) -> tuple[Location, str]:
    """The town closest to a random point on Earth, and a line saying how it was
    picked. Every square kilometre is equally likely, so most points fall in the
    sea and the pick is often an island or a coast. The same seed gives the same town."""
    rng = random.Random(int(seed))  # noqa: S311 -- picking a place, not security
    lat = math.degrees(math.asin(rng.uniform(-1.0, 1.0)))
    lon = rng.uniform(-180.0, 180.0)
    town, km = nearest_place(lat, lon)
    return (_from_place(town, radius_km, "geonames_bundled"),
            f"Random pick {int(seed)}: {_describe_coords(lat, lon)}. Closest town, {km:,.0f} km away")


def _describe_coords(lat: float, lon: float) -> str:
    return f"{abs(lat):.2f}°{'N' if lat >= 0 else 'S'} {abs(lon):.2f}°{'E' if lon >= 0 else 'W'}"
