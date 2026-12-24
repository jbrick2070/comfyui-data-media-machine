"""Public camera adapters, found by distance.

A camera is picked by (provider, id) only. The image address always comes
from the provider's own station list, never from a node input, and must start
with one of the adapter's ``image_prefixes`` (host allowlists alone are not
enough where images sit on a shared host such as Amazon S3).

Station lists are cached in the state dir for ``list_ttl_s`` seconds.
"""
from __future__ import annotations

import calendar
import concurrent.futures as cf
import json
import math
import string
import threading
import time
from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
from typing import ClassVar

from .. import net, paths
from ..geo import haversine_km
from . import base
from .feeds import _iso_to_unix


@dataclass
class Camera:
    provider: str
    id: str
    name: str
    lat: float
    lon: float
    image_url: str
    view: str = ""
    observed_at: float | None = None
    distance_km: float = 0.0


@dataclass
class Frame:
    camera: Camera
    jpeg: bytes
    observed_at: float | None


class CameraNotFound(LookupError):
    pass


class CameraProvider:
    id: ClassVar[str] = ""
    name: ClassVar[str] = ""
    hosts: ClassVar[tuple[str, ...]] = ()
    image_prefixes: ClassVar[tuple[str, ...]] = ()
    credit: ClassVar[str] = ""
    bbox: ClassVar[tuple[float, float, float, float]] = (-90, -180, 90, 180)  # lat0, lon0, lat1, lon1
    drives_on_left: ClassVar[bool] = False
    list_ttl_s: ClassVar[float] = 24 * 3600
    headers: ClassVar[dict] = {}
    timeout_s: ClassVar[float] = 15.0

    # ---- implemented by each adapter ----
    def fetch_list(self, lat: float, lon: float, radius_km: float) -> list[Camera]:
        raise NotImplementedError

    # ---- shared behaviour ----
    def credit_on(self, day: str) -> str:
        """The credit owed for pictures fetched on a local date (YYYY-MM-DD)."""
        return self.credit

    def history(self, camera_id: str, now: float) -> list[tuple[float | None, str]]:
        """Older pictures from the same camera, oldest first, as (time taken, address).
        The time is None where only the picture's own header tells it."""
        return []

    def covers_point(self, lat: float, lon: float, margin_km: float = 0.0) -> bool:
        lat0, lon0, lat1, lon1 = self.bbox
        m = margin_km / 111.0
        return lat0 - m <= lat <= lat1 + m and lon0 - m <= lon <= lon1 + m

    def get_json(self, url: str):
        data, _ = net.fetch_json(url, allowed_hosts=self.hosts, timeout=self.timeout_s, headers=dict(self.headers))
        return data

    def _cache_path(self, key: str):
        return paths.sub_dir("cache", "cameras") / f"{self.id}_{key}.json"

    def cameras(self, lat: float, lon: float, radius_km: float, cache_key: str = "all") -> list[Camera]:
        path = self._cache_path(cache_key)
        if path.exists() and base.now() - path.stat().st_mtime < self.list_ttl_s and self.list_ttl_s > 0:
            try:
                with open(path, encoding="utf-8") as fh:
                    return [Camera(**c) for c in json.load(fh)]
            except (OSError, ValueError, TypeError):
                pass
        cams = self.fetch_list(lat, lon, radius_km)
        if self.list_ttl_s > 0:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump([asdict(c) for c in cams], fh)
        return cams

    def list_near(self, lat: float, lon: float, radius_km: float) -> list[Camera]:
        if not self.covers_point(lat, lon, margin_km=radius_km):
            return []
        out = []
        for c in self.cameras(lat, lon, radius_km):
            d = haversine_km(lat, lon, c.lat, c.lon)
            if d <= radius_km:
                c.distance_km = round(d, 2)
                out.append(c)
        return sorted(out, key=lambda c: c.distance_km)

    def check_image_url(self, url: str) -> None:
        if not any(url.startswith(p) for p in self.image_prefixes):
            raise net.HostNotAllowed(f"{self.id}: image address is outside this provider's allowed paths")

    def fetch_frame(self, camera: Camera) -> Frame:
        if camera.provider != self.id:
            raise CameraNotFound("camera belongs to another provider")
        self.check_image_url(camera.image_url)
        resp = net.fetch(camera.image_url, allowed_hosts=self.hosts, timeout=self.timeout_s,
                         max_bytes=6 * 1024 * 1024, headers=dict(self.headers))
        observed = camera.observed_at
        lm = resp.headers.get("Last-Modified") or resp.headers.get("last-modified")
        if lm:
            try:
                observed = parsedate_to_datetime(lm).timestamp()
            except (TypeError, ValueError):
                pass
        return Frame(camera=camera, jpeg=resp.body, observed_at=observed)


#: provider id -> adapter instance
CAMERA_PROVIDERS: dict[str, CameraProvider] = {}


def register_camera(cls: type[CameraProvider]) -> type[CameraProvider]:
    if not cls.id or not cls.hosts or not cls.image_prefixes:
        raise ValueError(f"{cls.__name__} must set id, hosts and image_prefixes")
    for prefix in cls.image_prefixes:
        host = prefix.split("/")[2]
        if not prefix.startswith("https://") or host not in cls.hosts:
            raise ValueError(f"{cls.__name__}: image prefix {prefix} is not on its host list")
    CAMERA_PROVIDERS[cls.id] = cls()
    return cls


def cameras_near(lat: float, lon: float, radius_km: float) -> tuple[list[Camera], list[str]]:
    """Every camera within the radius, nearest first, plus per-provider errors."""
    found, errors = [], []
    for prov in CAMERA_PROVIDERS.values():
        try:
            found.extend(prov.list_near(lat, lon, radius_km))
        except Exception as exc:  # a broken list never stops the run
            errors.append(f"{prov.id}: {paths.redact(str(exc))}")
    return sorted(found, key=lambda c: c.distance_km), errors


# ---------------------------------------------------------------------------
# United States: Caltrans CCTV (California)
# ---------------------------------------------------------------------------
@register_camera
class Caltrans(CameraProvider):
    id = "caltrans"
    name = "Caltrans"
    hosts = ("cwwp2.dot.ca.gov",)
    image_prefixes = ("https://cwwp2.dot.ca.gov/data/",)
    credit = "Traffic cameras: Caltrans"
    bbox = (32.4, -124.6, 42.1, -114.0)
    #: approximate district centres, to fetch only the lists that can matter
    DISTRICTS = {1: (40.8, -124.0), 2: (40.9, -121.6), 3: (39.2, -121.3), 4: (37.7, -122.2),
                 5: (35.6, -120.9), 6: (36.4, -119.4), 7: (34.1, -118.3), 8: (34.4, -116.4),
                 9: (37.0, -118.2), 10: (37.9, -120.5), 11: (32.9, -116.6), 12: (33.7, -117.8)}

    def districts_near(self, lat: float, lon: float, radius_km: float) -> list[int]:
        return [d for d, (dlat, dlon) in self.DISTRICTS.items()
                if haversine_km(lat, lon, dlat, dlon) <= radius_km + 220]

    def cameras(self, lat, lon, radius_km, cache_key="all"):
        out = []
        for d in self.districts_near(lat, lon, radius_km):
            self._district = d
            out.extend(super().cameras(lat, lon, radius_km, cache_key=f"d{d:02d}"))
        return out

    def fetch_list(self, lat, lon, radius_km):
        d = self._district
        data = self.get_json(f"https://cwwp2.dot.ca.gov/data/d{d}/cctv/cctvStatusD{d:02d}.json")
        cams = []
        for row in data.get("data") or []:
            c = row.get("cctv") or {}
            if str(c.get("inService", "")).lower() != "true":
                continue
            loc = c.get("location") or {}
            url = ((c.get("imageData") or {}).get("static") or {}).get("currentImageURL") or ""
            try:
                la, lo = float(loc["latitude"]), float(loc["longitude"])
            except (KeyError, TypeError, ValueError):
                continue
            if not url.startswith(self.image_prefixes[0]):
                continue
            cams.append(Camera(provider=self.id, id=f"d{d}-{c.get('index')}", name=loc.get("locationName") or "",
                               lat=la, lon=lo, image_url=url, view=loc.get("direction") or ""))
        return cams

    def history(self, camera_id, now):
        """The 12 pictures before the current one, 15 minutes apart, which sit in a
        "previous" folder beside it."""
        self._district = int(camera_id[1:].split("-")[0])
        lat, lon = self.DISTRICTS[self._district]
        cams = CameraProvider.cameras(self, lat, lon, 0.0, cache_key=f"d{self._district:02d}")
        url = next((c.image_url for c in cams if c.id == camera_id), "")
        if not url.endswith(".jpg"):
            return []
        folder, name = url[:-4].rsplit("/", 1)
        return [(None, f"{folder}/previous/{name}-{n}.jpg") for n in range(12, 0, -1)] + [(None, url)]


# ---------------------------------------------------------------------------
# Finland: Fintraffic Digitraffic weather cameras
# ---------------------------------------------------------------------------
@register_camera
class Digitraffic(CameraProvider):
    id = "digitraffic"
    name = "Fintraffic Digitraffic"
    hosts = ("tie.digitraffic.fi", "weathercam.digitraffic.fi")
    image_prefixes = ("https://weathercam.digitraffic.fi/",)
    credit = "Weather cameras: Fintraffic / digitraffic.fi (CC BY 4.0)"
    bbox = (59.3, 19.0, 70.2, 31.7)
    headers = {"Digitraffic-User": "DataMediaMachine"}

    def fetch_list(self, lat, lon, radius_km):
        data = self.get_json("https://tie.digitraffic.fi/api/weathercam/v1/stations")
        cams = []
        for f in data.get("features") or []:
            p, g = f.get("properties") or {}, (f.get("geometry") or {}).get("coordinates") or []
            if len(g) < 2 or p.get("collectionStatus") != "GATHERING":
                continue
            for preset in p.get("presets") or []:
                if not preset.get("inCollection"):
                    continue
                pid = str(preset.get("id", ""))
                if not pid.isalnum():
                    continue
                cams.append(Camera(provider=self.id, id=pid, name=p.get("name") or pid, lat=float(g[1]),
                                   lon=float(g[0]), image_url=f"https://weathercam.digitraffic.fi/{pid}.jpg"))
        return cams

    def history(self, camera_id, now):
        """The last 24 hours, one picture every 20 minutes (they take one every 10)."""
        if not camera_id.isalnum():
            return []
        data = self.get_json(f"https://tie.digitraffic.fi/api/weathercam/v1/stations/{camera_id[:6]}/history")
        for preset in data.get("presets") or []:
            if preset.get("id") == camera_id:
                rows = [(_iso_to_unix(r.get("lastModified")), r.get("imageUrl") or "") for r in preset.get("history") or []]
                return sorted(r for r in rows if r[0] and r[1])[::-2][::-1]
        return []


# ---------------------------------------------------------------------------
# Singapore: LTA traffic images via data.gov.sg
# ---------------------------------------------------------------------------
@register_camera
class DataGovSg(CameraProvider):
    id = "data_gov_sg"
    name = "LTA via data.gov.sg"
    hosts = ("api.data.gov.sg", "images.data.gov.sg")
    image_prefixes = ("https://images.data.gov.sg/api/traffic-images/",)
    credit = "Traffic images: LTA via data.gov.sg (Singapore Open Data Licence)"
    bbox = (1.15, 103.55, 1.50, 104.15)
    drives_on_left = True
    list_ttl_s = 60  # image addresses rotate every minute
    _lock = threading.Lock()
    _lists: tuple = (None, [])

    def fetch_list(self, lat, lon, radius_km):
        data = self.get_json("https://api.data.gov.sg/v1/transport/traffic-images")
        cams = []
        for item in (data.get("items") or [])[:1]:
            for c in item.get("cameras") or []:
                loc = c.get("location") or {}
                url = c.get("image") or ""
                if not url.startswith(self.image_prefixes[0]) or loc.get("latitude") is None:
                    continue
                cams.append(Camera(provider=self.id, id=str(c.get("camera_id")), name=f"LTA camera {c.get('camera_id')}",
                                   lat=float(loc["latitude"]), lon=float(loc["longitude"]), image_url=url,
                                   observed_at=_iso_to_unix(c.get("timestamp"))))
        return cams

    def history(self, camera_id, now):
        """The last 24 hours, one picture every 30 minutes. One answer lists every
        camera, so the answers are kept for the next camera of the same report."""
        with self._lock:
            if self._lists[0] != now:
                stamps = [time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now - k * 1800 + 8 * 3600))
                          for k in range(48, -1, -1)]
                with cf.ThreadPoolExecutor(6) as pool:
                    self._lists = (now, list(pool.map(self._cameras_at, stamps)))
            rows = [(_iso_to_unix(c.get("timestamp")), c.get("image") or "") for cams in self._lists[1] for c in cams
                    if str(c.get("camera_id")) == camera_id]
        return [r for r in rows if r[0] and r[1].startswith(self.image_prefixes[0])]

    def _cameras_at(self, local: str) -> list:
        try:
            data = self.get_json("https://api.data.gov.sg/v1/transport/traffic-images?date_time=" + local)
        except net.FetchError:
            return []
        return [c for item in (data.get("items") or [])[:1] for c in item.get("cameras") or []]


# ---------------------------------------------------------------------------
# United Kingdom: Transport for London JamCams
# ---------------------------------------------------------------------------
@register_camera
class TflJamCams(CameraProvider):
    id = "tfl_jamcams"
    name = "Transport for London"
    hosts = ("api.tfl.gov.uk", "s3-eu-west-1.amazonaws.com")
    image_prefixes = ("https://s3-eu-west-1.amazonaws.com/jamcams.tfl.gov.uk/",)
    credit = "Powered by TfL Open Data"
    bbox = (51.25, -0.62, 51.75, 0.35)
    drives_on_left = True

    def fetch_list(self, lat, lon, radius_km):
        data = self.get_json("https://api.tfl.gov.uk/Place/Type/JamCam")
        cams = []
        for c in data or []:
            props = {p.get("key"): p.get("value") for p in c.get("additionalProperties") or []}
            url = props.get("imageUrl") or ""
            if str(props.get("available", "true")).lower() != "true" or not url.startswith(self.image_prefixes[0]):
                continue
            if c.get("lat") is None or c.get("lon") is None:
                continue
            cams.append(Camera(provider=self.id, id=str(c.get("id")), name=c.get("commonName") or "",
                               lat=float(c["lat"]), lon=float(c["lon"]), image_url=url, view=props.get("view") or ""))
        return cams


# ---------------------------------------------------------------------------
# Iceland: road cameras of the Road and Coastal Administration
# ---------------------------------------------------------------------------
@register_camera
class Vegagerdin(CameraProvider):
    """The licence names road cameras, and asks for the owner, the dataset, the
    date fetched and the licence, with any change to the picture made clear."""

    id = "vegagerdin"
    name = "Icelandic Road Administration"
    hosts = ("gagnaveita.vegagerdin.is", "www.vegagerdin.is")
    image_prefixes = ("https://www.vegagerdin.is/vgdata/vefmyndavelar/",)
    credit = "Road cameras: Icelandic Road and Coastal Administration (IRCA), CC BY 4.0"
    bbox = (63.2, -24.7, 66.7, -13.3)

    def credit_on(self, day: str) -> str:
        return f"{self.credit}, fetched {day}, picture edited"

    def fetch_list(self, lat, lon, radius_km):
        cams = []
        for c in self.get_json("https://gagnaveita.vegagerdin.is/api/vefmyndavelar2014_1") or []:
            url = c.get("Slod") or ""
            if not url.startswith(self.image_prefixes[0]) or c.get("Breidd") is None or c.get("Lengd") is None:
                continue
            cams.append(Camera(provider=self.id, id=url.rsplit("/", 1)[1].rsplit(".", 1)[0],
                               name=c.get("Myndavel") or "", lat=float(c["Breidd"]), lon=float(c["Lengd"]),
                               image_url=url, view=c.get("Skyring") or ""))
        return cams


# ---------------------------------------------------------------------------
# United States: City of Austin, Texas
# ---------------------------------------------------------------------------
@register_camera
class Austin(CameraProvider):
    """Public domain by the city's open data terms, which ask for credit. Some
    pictures stop updating for days; the frame age check drops those."""

    id = "austin"
    name = "City of Austin"
    hosts = ("data.austintexas.gov", "cctv.austinmobility.io")
    image_prefixes = ("https://cctv.austinmobility.io/image/",)
    credit = "Traffic cameras: City of Austin, Transportation and Public Works"
    bbox = (30.0, -98.1, 30.65, -97.4)

    def fetch_list(self, lat, lon, radius_km):
        data = self.get_json("https://data.austintexas.gov/resource/b4k4-adkb.json?$limit=5000"
                             "&$select=camera_id,location_name,camera_status,screenshot_address,location")
        cams = []
        for c in data or []:
            url, point = c.get("screenshot_address") or "", (c.get("location") or {}).get("coordinates") or []
            if c.get("camera_status") != "TURNED_ON" or not url.startswith(self.image_prefixes[0]) or len(point) < 2:
                continue
            cams.append(Camera(provider=self.id, id=str(c.get("camera_id")),
                               name=string.capwords(c.get("location_name") or ""),
                               lat=float(point[1]), lon=float(point[0]), image_url=url))
        return cams


# ---------------------------------------------------------------------------
# Wide shot anywhere: NASA GIBS true colour
# ---------------------------------------------------------------------------
GIBS_HOSTS = ("gibs.earthdata.nasa.gov",)
GIBS_CREDIT = "Satellite imagery: NASA GIBS / Worldview"
GIBS_LAG_S = 6 * 3600        # by then NASA has published a daily picture
#: Tried in order. MODIS Terra and SNPP layers came back empty for 2026 dates
#: when checked on 2026-12-19; NOAA-20 answered.
GIBS_LAYERS = ("VIIRS_NOAA20_CorrectedReflectance_TrueColor", "VIIRS_NOAA21_CorrectedReflectance_TrueColor",
               "VIIRS_SNPP_CorrectedReflectance_TrueColor")


def gibs_urls(lat: float, lon: float, day: str, half_km: float = 60.0, width: int = 1280, height: int = 736,
              layer: str = GIBS_LAYERS[0]) -> list[str]:
    """WMS GetMap for a true-colour picture around a point (EPSG:4326, lat-lon order).
    Two addresses, left and right, where it crosses the 180 degree line: NASA leaves
    everything past the line black. Its days begin and end on that line, so of a daily
    picture the right part is filed one day before the left; ``day`` is the place's own."""
    dlat = half_km / 111.0 * height / width
    dlon = half_km / (111.0 * max(0.1, math.cos(math.radians(lat))))
    west, east = lon - dlon, lon + dlon
    parts = [(west, east, width, day)]
    left = round(width * ((180 if east > 180 else -180) - west) / (east - west))
    if 0 < left < width:
        days = [day, day]
        if len(day) == 10:                                    # a date alone: one picture a day
            noon = calendar.timegm(time.strptime(day, "%Y-%m-%d")) + 43200
            days = [gibs_date(noon + (86400 if lon < 0 else 0)), gibs_date(noon - (86400 if lon >= 0 else 0))]
        parts = [(west + 360 if west < -180 else west, 180.0, left, days[0]),
                 (-180.0, east - 360 if east > 180 else east, width - left, days[1])]
    return ["https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0"
            f"&LAYERS={layer}&STYLES=&FORMAT=image/jpeg&CRS=EPSG:4326&BBOX={lat - dlat:.4f},{a:.4f},{lat + dlat:.4f},{b:.4f}"
            f"&WIDTH={wide}&HEIGHT={height}&TIME={when}" for a, b, wide, when in parts]


def gibs_date(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(t))


def gibs_passes(lon: float, count: int, now: float | None = None) -> list[tuple[float, str]]:
    """The last daily pictures of a place, oldest first: (when the satellite passed, the
    UTC day NASA files it under). They pass at about 13:30 by the sun, which in the far
    west is after that day has ended. Today's picture is often incomplete."""
    now = now if now is not None else base.now()
    passed = (13.5 - lon / 15) * 3600
    last = min(now // 86400 - 1, (now - passed - GIBS_LAG_S) // 86400)
    return [(day * 86400 + passed, gibs_date(day * 86400)) for day in (last - k for k in reversed(range(count)))]
