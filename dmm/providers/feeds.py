"""Keyless data adapters: weather, air, marine, quakes, alerts, hazards, flights, ground.

Each lane's ``data`` dict uses metric units and plain keys; the script stage
converts units for the audience. Every adapter rounds coordinates to 4
decimals in its URLs so recorded fixtures stay stable.
"""
from __future__ import annotations

import math
import urllib.parse
from datetime import datetime, timezone

from .. import maptiles
from ..contracts import Lane, Location
from ..geo import haversine_km
from . import base
from .base import Provider, register, unavailable

# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
WMO_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "light freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "light freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
    82: "heavy showers", 85: "light snow showers", 86: "snow showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}


#: Weather in an airport report, the most important first (its codes run together: "-SHRA").
_METAR = (("TS", "thunderstorm"), ("SHSN", "snow showers"), ("SN", "snow"), ("SG", "snow grains"), ("PL", "ice pellets"),
          ("FZRA", "freezing rain"), ("FZDZ", "freezing drizzle"), ("SH", "showers"), ("RA", "rain"), ("DZ", "drizzle"),
          ("FG", "fog"), ("BR", "mist"), ("FU", "smoke"), ("DU", "dust"), ("SA", "blowing sand"), ("HZ", "haze"))


def metar_condition(said: str) -> str:
    """The weather of an airport report in the words of WMO_CODES: "-RA BR" is light rain."""
    here = [code for code in (said or "").upper().split() if not code.startswith("VC")]      # VC: only in the vicinity
    for code, words in _METAR:
        for group in here:
            if code in group:
                falls = words not in ("thunderstorm", "fog", "mist", "smoke", "dust", "blowing sand", "haze")
                return ("light " if group[0] == "-" else "heavy " if group[0] == "+" else "") * falls + words
    return "no weather reported"


def rain_falls(condition: str) -> bool:
    """True when it rains in a weather condition of WMO_CODES. Snow showers are snow."""
    said = (condition or "").lower()
    return "snow" not in said and any(word in said for word in ("rain", "drizzle", "shower", "thunder"))


def _r4(x: float) -> str:
    return f"{round(x, 4):.4f}".rstrip("0").rstrip(".")


def _q(params: dict) -> str:
    return urllib.parse.urlencode(params, safe=",")


def _iso_to_unix(text: str | None) -> float | None:
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _num(v):
    return None if v is None else (round(v, 1) if isinstance(v, float) else v)


def relative_humidity(temp_c: float, dewpoint_c: float) -> int:
    """Magnus formula, good to about 1% in normal weather."""
    a, b = 17.625, 243.04
    rh = 100 * math.exp(a * dewpoint_c / (b + dewpoint_c) - a * temp_c / (b + temp_c))
    return int(round(max(0.0, min(100.0, rh))))


# ---------------------------------------------------------------------------
# weather
# ---------------------------------------------------------------------------
@register
class OpenMeteoWeather(Provider):
    id = "open_meteo"
    lane = "weather"
    hosts = ("api.open-meteo.com",)
    credit = "Weather: Open-Meteo.com (CC BY 4.0)"
    max_age_s = 3 * 3600

    FIELDS = ("temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,"
              "weather_code,cloud_cover,wind_speed_10m,wind_direction_10m,wind_gusts_10m,snow_depth")

    def url(self, loc: Location) -> str:
        return "https://api.open-meteo.com/v1/forecast?" + _q({
            "latitude": _r4(loc["lat"]), "longitude": _r4(loc["lon"]), "current": self.FIELDS,
            "timezone": "GMT", "timeformat": "unixtime"})

    def fetch(self, loc: Location) -> Lane:
        c = (self.get_json(self.url(loc)) or {}).get("current") or {}
        if c.get("temperature_2m") is None:
            return unavailable(self.lane, self.id, "no current weather in the response")
        code = c.get("weather_code")
        data = {
            "temp_c": _num(c.get("temperature_2m")), "feels_c": _num(c.get("apparent_temperature")),
            "humidity_pct": c.get("relative_humidity_2m"), "wind_kmh": _num(c.get("wind_speed_10m")),
            "wind_dir_deg": c.get("wind_direction_10m"), "gust_kmh": _num(c.get("wind_gusts_10m")),
            "precip_mm": _num(c.get("precipitation")), "cloud_pct": c.get("cloud_cover"), "snow_m": c.get("snow_depth"),
            "is_day": bool(c.get("is_day", 1)), "code": code,
            "condition": WMO_CODES.get(code, "unknown"), "station": "",
        }
        return self.make_lane(data, float(c["time"]) if c.get("time") else None)


@register
class OpenMeteoHours(Provider):
    """The last day hour by hour, for the shots in which the day passes."""

    id = "open_meteo_hours"
    lane = "hours"
    hosts = ("api.open-meteo.com",)
    credit = OpenMeteoWeather.credit
    max_age_s = 3 * 3600
    FIELDS = {"temp_c": "temperature_2m", "humidity_pct": "relative_humidity_2m", "code": "weather_code",
              "cloud_pct": "cloud_cover", "wind_kmh": "wind_speed_10m", "snow_m": "snow_depth"}

    ahead = 2        # hours of forecast

    def url(self, loc: Location) -> str:
        return "https://api.open-meteo.com/v1/forecast?" + _q({
            "latitude": _r4(loc["lat"]), "longitude": _r4(loc["lon"]), "hourly": ",".join(self.FIELDS.values()),
            "past_hours": 30, "forecast_hours": self.ahead, "timezone": "GMT", "timeformat": "unixtime"})

    def fetch(self, loc: Location) -> Lane:
        h = (self.get_json(self.url(loc)) or {}).get("hourly") or {}
        times = h.get("time") or []
        if len(times) < 24 or not any(v is not None for v in h.get("temperature_2m") or []):
            return unavailable(self.lane, self.id, "no hourly weather in the response")
        data = {"time": times, **{name: h.get(field) or [] for name, field in self.FIELDS.items()}}
        return self.make_lane(data, float(max((t for t in times if t <= base.now()), default=times[0])))


@register
class AviationWeatherMetar(Provider):
    """Fallback: the nearest airport's METAR observation (US NOAA, worldwide)."""

    id = "aviationweather_metar"
    lane = "weather"
    hosts = ("aviationweather.gov",)
    credit = ""
    max_age_s = 3 * 3600

    def url(self, loc: Location) -> str:
        d = max(0.5, min(3.0, loc["radius_km"] / 50.0))
        bbox = ",".join(_r4(v) for v in (loc["lat"] - d, loc["lon"] - d, loc["lat"] + d, loc["lon"] + d))
        return "https://aviationweather.gov/api/data/metar?" + _q({"bbox": bbox, "format": "json"})

    def fetch(self, loc: Location) -> Lane:
        obs = self.get_json(self.url(loc)) or []
        obs = [o for o in obs if o.get("temp") is not None and o.get("lat") is not None]
        if not obs:
            return unavailable(self.lane, self.id, "no airport report nearby")
        o = min(obs, key=lambda o: haversine_km(loc["lat"], loc["lon"], o["lat"], o["lon"]))
        temp, dew = float(o["temp"]), o.get("dewp")
        wspd = o.get("wspd") if isinstance(o.get("wspd"), (int, float)) else None
        data = {
            "temp_c": round(temp, 1), "feels_c": None,
            "humidity_pct": relative_humidity(temp, float(dew)) if dew is not None else None,
            "wind_kmh": round(wspd * 1.852, 1) if wspd is not None else None,
            "wind_dir_deg": o.get("wdir") if isinstance(o.get("wdir"), (int, float)) else None,
            "gust_kmh": round(o["wgst"] * 1.852, 1) if isinstance(o.get("wgst"), (int, float)) else None,
            "precip_mm": None, "cloud_pct": None, "is_day": None, "code": None,
            "condition": metar_condition(o.get("wxString")),
            "station": o.get("name") or o.get("icaoId", ""),
        }
        return self.make_lane(data, float(o["obsTime"]) if o.get("obsTime") else None)


# ---------------------------------------------------------------------------
# air quality and sea
# ---------------------------------------------------------------------------
@register
class OpenMeteoAir(Provider):
    id = "open_meteo_air"
    lane = "air"
    hosts = ("air-quality-api.open-meteo.com",)
    credit = "Air quality: Open-Meteo.com, CAMS (CC BY 4.0)"
    max_age_s = 6 * 3600

    def url(self, loc: Location) -> str:
        return "https://air-quality-api.open-meteo.com/v1/air-quality?" + _q({
            "latitude": _r4(loc["lat"]), "longitude": _r4(loc["lon"]),
            "current": "us_aqi,european_aqi,pm2_5,pm10,uv_index,ozone",
            "timezone": "GMT", "timeformat": "unixtime"})

    def fetch(self, loc: Location) -> Lane:
        c = (self.get_json(self.url(loc)) or {}).get("current") or {}
        if c.get("us_aqi") is None and c.get("pm2_5") is None:
            return unavailable(self.lane, self.id, "no air data in the response")
        data = {"us_aqi": c.get("us_aqi"), "eu_aqi": c.get("european_aqi"), "pm2_5": _num(c.get("pm2_5")),
                "pm10": _num(c.get("pm10")), "uv_index": _num(c.get("uv_index")), "ozone": _num(c.get("ozone"))}
        return self.make_lane(data, float(c["time"]) if c.get("time") else None)


@register
class OpenMeteoMarine(Provider):
    id = "open_meteo_marine"
    lane = "marine"
    hosts = ("marine-api.open-meteo.com",)
    credit = "Sea state: Open-Meteo.com (CC BY 4.0)"
    max_age_s = 6 * 3600

    def url(self, loc: Location) -> str:
        return "https://marine-api.open-meteo.com/v1/marine?" + _q({
            "latitude": _r4(loc["lat"]), "longitude": _r4(loc["lon"]),
            "current": "wave_height,wave_direction,wave_period,sea_surface_temperature",
            "timezone": "GMT", "timeformat": "unixtime"})

    def fetch(self, loc: Location) -> Lane:
        c = (self.get_json(self.url(loc)) or {}).get("current") or {}
        if c.get("wave_height") is None:
            return unavailable(self.lane, self.id, "no sea data at this spot")
        data = {"wave_m": _num(c.get("wave_height")), "wave_dir_deg": c.get("wave_direction"),
                "wave_period_s": _num(c.get("wave_period")), "sea_temp_c": _num(c.get("sea_surface_temperature"))}
        return self.make_lane(data, float(c["time"]) if c.get("time") else None)


# ---------------------------------------------------------------------------
# hazards
# ---------------------------------------------------------------------------
@register
class UsgsQuakes(Provider):
    id = "usgs"
    lane = "quakes"
    hosts = ("earthquake.usgs.gov",)
    credit = ""
    max_age_s = float("inf")  # an event list, not an observation
    WINDOW_DAYS = 7

    def search_km(self, loc: Location) -> float:
        return float(min(1000.0, max(300.0, loc["radius_km"] * 6)))

    def url(self, loc: Location) -> str:
        # No starttime: USGS returns the last 30 days, so the URL is stable and
        # the 7-day window is applied here against base.now().
        return "https://earthquake.usgs.gov/fdsnws/event/1/query?" + _q({
            "format": "geojson", "latitude": _r4(loc["lat"]), "longitude": _r4(loc["lon"]),
            "maxradiuskm": int(self.search_km(loc)), "minmagnitude": "2.5", "orderby": "time", "limit": 1000})

    def fetch(self, loc: Location) -> Lane:
        feats = (self.get_json(self.url(loc)) or {}).get("features") or []
        cutoff = base.now() - self.WINDOW_DAYS * 86400
        quakes = []
        for f in feats:
            p, g = f.get("properties") or {}, (f.get("geometry") or {}).get("coordinates") or []
            t = (p.get("time") or 0) / 1000.0
            if t < cutoff or p.get("mag") is None or len(g) < 2:
                continue
            quakes.append({"mag": round(float(p["mag"]), 1), "place": p.get("place") or "",
                           "time": t, "distance_km": round(haversine_km(loc["lat"], loc["lon"], g[1], g[0]))})
        quakes.sort(key=lambda q: -q["mag"])
        data = {"count": len(quakes), "window_days": self.WINDOW_DAYS, "radius_km": int(self.search_km(loc)),
                "largest": quakes[0] if quakes else None, "recent": quakes[:5]}
        return self.make_lane(data, None)


@register
class NwsAlerts(Provider):
    id = "nws"
    lane = "alerts"
    hosts = ("api.weather.gov",)
    credit = ""
    max_age_s = float("inf")
    extra_headers = {"Accept": "application/geo+json"}

    def covers(self, loc: Location) -> bool:
        return loc.get("country") == "US"

    def url(self, loc: Location) -> str:
        return "https://api.weather.gov/alerts/active?" + _q({"point": f"{_r4(loc['lat'])},{_r4(loc['lon'])}"})

    def fetch(self, loc: Location) -> Lane:
        feats = (self.get_json(self.url(loc)) or {}).get("features") or []
        alerts = []
        for f in feats:
            p = f.get("properties") or {}
            alerts.append({"event": p.get("event") or "", "severity": p.get("severity") or "",
                           "headline": (p.get("headline") or "")[:200], "ends": p.get("ends") or p.get("expires")})
        order = {"Extreme": 0, "Severe": 1, "Moderate": 2, "Minor": 3}
        alerts.sort(key=lambda a: order.get(a["severity"], 9))
        return self.make_lane({"count": len(alerts), "alerts": alerts[:5]}, None)


@register
class GdacsHazards(Provider):
    id = "gdacs"
    lane = "hazards"
    hosts = ("www.gdacs.org",)
    credit = "Hazards: GDACS (European Commission JRC)"
    max_age_s = float("inf")
    timeout_s = 15.0
    NEAR_KM = 1000.0
    TYPES = {"EQ": "earthquake", "TC": "tropical cyclone", "FL": "flood", "VO": "volcano",
             "DR": "drought", "WF": "wildfire", "TS": "tsunami"}

    def url(self, loc: Location) -> str:  # one global list, same URL everywhere
        return "https://www.gdacs.org/gdacsapi/api/events/geteventlist/EVENTS4APP"

    def fetch(self, loc: Location) -> Lane:
        feats = (self.get_json(self.url(loc)) or {}).get("features") or []
        events = []
        for f in feats:
            p, g = f.get("properties") or {}, (f.get("geometry") or {}).get("coordinates") or []
            if len(g) < 2 or str(p.get("iscurrent", "true")).lower() != "true":
                continue
            d = haversine_km(loc["lat"], loc["lon"], float(g[1]), float(g[0]))
            if d > self.NEAR_KM:
                continue
            sev = p.get("severitydata") or {}
            events.append({"type": self.TYPES.get(p.get("eventtype"), p.get("eventtype") or "event"),
                           "name": p.get("name") or "", "alert": p.get("alertlevel") or "",
                           "distance_km": round(d), "severity": sev.get("severitytext") or "",
                           "from": p.get("fromdate") or ""})
        rank = {"Red": 0, "Orange": 1, "Green": 2}
        events.sort(key=lambda e: (rank.get(e["alert"], 9), e["distance_km"]))
        return self.make_lane({"count": len(events), "radius_km": int(self.NEAR_KM), "events": events[:5]}, None)


# ---------------------------------------------------------------------------
# flights (ADS-B)
# ---------------------------------------------------------------------------
def _flight_radius_km(loc: Location) -> float:
    return float(min(100.0, max(25.0, loc["radius_km"])))


def _summarise_aircraft(loc: Location, rows: list[dict]) -> dict:
    airborne = [r for r in rows if r.get("alt_ft") is not None]
    airborne.sort(key=lambda r: r["distance_km"])
    highest = max(airborne, key=lambda r: r["alt_ft"], default=None)
    return {"count": len(airborne), "radius_km": int(_flight_radius_km(loc)),
            "nearest": airborne[:5], "highest": highest}


class _ReadsbStyle(Provider):
    """adsb.fi and airplanes.live share the readsb JSON format."""

    lane = "flights"
    max_age_s = 10 * 60
    list_key = "aircraft"

    def fetch(self, loc: Location) -> Lane:
        payload = self.get_json(self.url(loc)) or {}
        rows = []
        for a in payload.get(self.list_key) or payload.get("ac") or payload.get("aircraft") or []:
            alt = a.get("alt_baro")
            if alt in (None, "ground") or a.get("lat") is None:
                continue
            rows.append({"callsign": (a.get("flight") or "").strip(), "type": a.get("desc") or a.get("t") or "",
                         "alt_ft": int(alt), "speed_kt": _num(a.get("gs")),
                         "distance_km": round(haversine_km(loc["lat"], loc["lon"], a["lat"], a["lon"]), 1)})
        observed = payload.get("now")
        observed = observed / 1000.0 if isinstance(observed, (int, float)) and observed > 1e11 else observed
        return self.make_lane(_summarise_aircraft(loc, rows), float(observed) if observed else None)


@register
class AdsbFi(_ReadsbStyle):
    id = "adsb_fi"
    hosts = ("opendata.adsb.fi",)
    credit = "Flight data: adsb.fi"

    def url(self, loc: Location) -> str:
        nm = max(1, min(250, int(round(_flight_radius_km(loc) / 1.852))))
        return f"https://opendata.adsb.fi/api/v2/lat/{_r4(loc['lat'])}/lon/{_r4(loc['lon'])}/dist/{nm}"


@register
class AirplanesLive(_ReadsbStyle):
    id = "airplanes_live"
    hosts = ("api.airplanes.live",)
    credit = "Flight data: airplanes.live"
    list_key = "ac"

    def url(self, loc: Location) -> str:
        nm = max(1, min(250, int(round(_flight_radius_km(loc) / 1.852))))
        return f"https://api.airplanes.live/v2/point/{_r4(loc['lat'])}/{_r4(loc['lon'])}/{nm}"


@register
class OpenSky(Provider):
    id = "opensky"
    lane = "flights"
    hosts = ("opensky-network.org",)
    credit = "Flight data: The OpenSky Network"
    max_age_s = 10 * 60
    timeout_s = 15.0

    def url(self, loc: Location) -> str:
        r = _flight_radius_km(loc)
        dlat = r / 111.2
        dlon = r / (111.2 * max(0.1, math.cos(math.radians(loc["lat"]))))
        return "https://opensky-network.org/api/states/all?" + _q({
            "lamin": _r4(loc["lat"] - dlat), "lomin": _r4(loc["lon"] - dlon),
            "lamax": _r4(loc["lat"] + dlat), "lomax": _r4(loc["lon"] + dlon)})

    def fetch(self, loc: Location) -> Lane:
        payload = self.get_json(self.url(loc)) or {}
        rows = []
        for s in payload.get("states") or []:
            if len(s) < 11 or s[8] or s[5] is None or s[6] is None or s[7] is None:
                continue
            rows.append({"callsign": (s[1] or "").strip(), "type": "", "alt_ft": int(s[7] * 3.28084),
                         "speed_kt": round(s[9] * 1.94384, 1) if s[9] is not None else None,
                         "distance_km": round(haversine_km(loc["lat"], loc["lon"], s[6], s[5]), 1)})
        return self.make_lane(_summarise_aircraft(loc, rows), float(payload["time"]) if payload.get("time") else None)


@register
class TerrainTiles(Provider):
    """The land and the sea floor around the place, for the slice that ends a report."""
    id = "terrain_tiles"
    lane = "ground"
    hosts = maptiles.DEM_HOSTS + maptiles.TILE_HOSTS
    credit = maptiles.DEM_CREDIT

    def url(self, loc: Location) -> str:
        """The tile under the place; ``ground.load`` reads the ones around it as well."""
        x, y = maptiles.lonlat_to_tile(loc["lon"], loc["lat"], 10)
        return maptiles.DEM_URL.format(z=10, x=int(x), y=int(y))

    def fetch(self, loc: Location) -> Lane:
        from .. import ground

        return self.make_lane(ground.facts(ground.load(loc["lat"], loc["lon"])), None)
