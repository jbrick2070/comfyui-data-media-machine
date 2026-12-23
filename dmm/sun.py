"""Sunrise and sunset anywhere, from NOAA's solar equations (no network).

Works in UTC and converts with the location's IANA time zone, so it is right
for any place, not only the machine's own zone. Polar day and polar night are
reported as such instead of inventing times.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache

log = logging.getLogger("data_media_machine.sun")


@dataclass
class SunDay:
    sunrise: datetime | None     # aware, local time zone
    sunset: datetime | None
    state: str                   # "normal", "polar_day", "polar_night"


@lru_cache(maxsize=None)
def _zone(tz: str):
    """The IANA zone, or UTC with a warning (once per zone). Windows has no zone
    data of its own: it comes from the ``tzdata`` package in requirements.txt."""
    if not tz or tz == "UTC":
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(tz)
    except Exception as exc:  # noqa: BLE001 -- a report in UTC beats no report
        log.warning("[DMM] No data for time zone %s, so times are shown in UTC. Fix: install the tzdata "
                    "package in ComfyUI's Python (%s)", tz, exc)
        return timezone.utc


def _julian_day(d: date) -> float:
    return d.toordinal() + 1721424.5


def _event_utc_minutes(lat: float, lon: float, d: date, rising: bool) -> float | None:
    """Minutes after 00:00 UTC of the event on date d (NOAA spreadsheet method)."""
    jd = _julian_day(d)
    t = (jd - 2451545.0) / 36525.0
    l0 = (280.46646 + t * (36000.76983 + 0.0003032 * t)) % 360
    m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    mr = math.radians(m)
    c = (math.sin(mr) * (1.914602 - t * (0.004817 + 0.000014 * t)) + math.sin(2 * mr) * (0.019993 - 0.000101 * t)
         + math.sin(3 * mr) * 0.000289)
    true_long = l0 + c
    omega = 125.04 - 1934.136 * t
    app_long = true_long - 0.00569 - 0.00478 * math.sin(math.radians(omega))
    eps0 = 23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60) / 60
    eps = eps0 + 0.00256 * math.cos(math.radians(omega))
    decl = math.degrees(math.asin(math.sin(math.radians(eps)) * math.sin(math.radians(app_long))))
    y = math.tan(math.radians(eps / 2)) ** 2
    l0r = math.radians(l0)
    eq_time = 4 * math.degrees(y * math.sin(2 * l0r) - 2 * e * math.sin(mr) + 4 * e * y * math.sin(mr)
                               * math.cos(2 * l0r) - 0.5 * y * y * math.sin(4 * l0r) - 1.25 * e * e * math.sin(2 * mr))
    cos_h = (math.cos(math.radians(90.833)) / (math.cos(math.radians(lat)) * math.cos(math.radians(decl)))
             - math.tan(math.radians(lat)) * math.tan(math.radians(decl)))
    if cos_h > 1:
        return math.inf   # sun never rises
    if cos_h < -1:
        return -math.inf  # sun never sets
    ha = math.degrees(math.acos(cos_h))
    noon = 720 - 4 * lon - eq_time
    return noon - 4 * ha if rising else noon + 4 * ha


def sun_day(lat: float, lon: float, tz: str, when: datetime) -> SunDay:
    """Sunrise and sunset for the local calendar day containing ``when``."""
    zone = _zone(tz)
    local = when.astimezone(zone)
    d = local.date()
    out = {}
    for rising in (True, False):
        # Try the UTC dates around the local date and keep the event on the local date.
        best = None
        for offset in (-1, 0, 1):
            dd = d + timedelta(days=offset)
            mins = _event_utc_minutes(lat, lon, dd, rising)
            if mins is None or math.isinf(mins):
                if offset == 0:
                    best = mins
                continue
            ev = (datetime(dd.year, dd.month, dd.day, tzinfo=timezone.utc) + timedelta(minutes=mins)).astimezone(zone)
            if ev.date() == d:
                best = ev
                break
        out[rising] = best
    rise, sset = out[True], out[False]
    if isinstance(rise, float) or isinstance(sset, float):
        state = "polar_night" if (rise == math.inf or sset == math.inf) else "polar_day"
        return SunDay(None, None, state)
    return SunDay(rise, sset, "normal")


def next_event(lat: float, lon: float, tz: str, when: datetime) -> tuple[str, datetime] | None:
    """The next sunrise or sunset after ``when`` (within two days)."""
    for days in range(0, 3):
        sd = sun_day(lat, lon, tz, when + timedelta(days=days))
        for name, ev in (("sunrise", sd.sunrise), ("sunset", sd.sunset)):
            if ev is not None and ev > when:
                return name, ev
    return None


def golden_hour(lat: float, lon: float, tz: str, when: datetime, minutes: int = 60) -> bool:
    nxt = next_event(lat, lon, tz, when)
    return bool(nxt and nxt[0] == "sunset" and (nxt[1] - when).total_seconds() <= minutes * 60)


def subsolar_point(unix: float) -> tuple[float, float]:
    """(lat, lon) where the sun is straight overhead at this moment
    (low-precision almanac formula, good to a small fraction of a degree)."""
    d = unix / 86400.0 + 2440587.5 - 2451545.0
    g = math.radians((357.529 + 0.98560028 * d) % 360)
    q = (280.459 + 0.98564736 * d) % 360
    lam = math.radians(q + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 0.00000036 * d)
    ra = math.degrees(math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam)))
    gmst = (280.46061837 + 360.98564736629 * d) % 360
    return math.degrees(math.asin(math.sin(eps) * math.sin(lam))), (ra - gmst + 540) % 360 - 180


def sun_position(lat: float, lon: float, unix: float) -> tuple[float, float]:
    """(altitude, azimuth) of the sun in degrees; azimuth clockwise from north."""
    slat, slon = subsolar_point(unix)
    p, s, h = math.radians(lat), math.radians(slat), math.radians(lon - slon)
    alt = math.asin(math.sin(p) * math.sin(s) + math.cos(p) * math.cos(s) * math.cos(h))
    az = math.atan2(-math.sin(h) * math.cos(s), math.sin(s) * math.cos(p) - math.cos(s) * math.sin(p) * math.cos(h))
    return math.degrees(alt), math.degrees(az) % 360
