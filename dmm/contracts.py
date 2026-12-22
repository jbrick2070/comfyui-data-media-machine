"""The records that flow between DMM stages. Plain dicts on the wire (ComfyUI
passes them between nodes and the run record stores them as JSON); these
TypedDicts document the keys and the constants keep spellings in one place.

Stage order: Locate -> Gather -> SceneSource -> Script/Voice -> Render -> Assemble.
"""
from __future__ import annotations

from typing import Literal, TypedDict

# ---- ComfyUI socket type names (one spelling, used by every node) ----
T_LOCATION = "DMM_LOCATION"
T_BUNDLE = "DMM_BUNDLE"
T_SHOTS = "DMM_SHOTS"
T_SCRIPT = "DMM_SCRIPT"
T_VOICE = "DMM_VOICE"
T_CLIPS = "DMM_CLIPS"

# ---- lane status ----
LIVE = "live"
STALE = "stale"
UNAVAILABLE = "unavailable"
LaneStatus = Literal["live", "stale", "unavailable"]

# ---- shot source kinds ----
SRC_CAMERA = "camera"
SRC_SATELLITE = "satellite"
SRC_SYNTHETIC = "synthetic"
SRC_MAP = "map"
SourceKind = Literal["camera", "satellite", "synthetic", "map"]

#: Burned onto every shot that is not a live camera frame. Cannot be turned off.
SYNTHETIC_LABEL = "No live view nearby, scene drawn from data"
SATELLITE_LABEL = "Satellite view, NASA GIBS"
#: Starts the label of every camera shot: the picture is real, its movement is not.
CAMERA_LABEL = "Live camera still, motion generated:"
MAP_LABEL = "Animated map drawn from open data, not a live view"

# ---- VRAM tiers ----
TIER_16GB = "16gb"
TIER_24GB = "24gb"
TIER_8GB_LITE = "8gb_lite"
TIERS = (TIER_16GB, TIER_24GB, TIER_8GB_LITE)


class Location(TypedDict):
    name: str            # "Reykjavik"
    country: str         # ISO 3166-1 alpha-2, "" when at sea
    admin1: str          # state / region, may be ""
    lat: float
    lon: float
    timezone: str        # IANA name, "UTC" when unknown
    radius_km: float     # search radius for nearby feeds
    source: str          # "geonames_bundled", "open_meteo_geocoder", "coordinates"


class Lane(TypedDict):
    lane: str            # "weather", "air", "marine", "quakes", "alerts", "hazards", "flights", "metar"
    status: LaneStatus
    source: str          # provider id, e.g. "open_meteo"
    fetched_at: float    # unix seconds when we fetched
    observed_at: float | None  # provider timestamp of the data, when given
    data: dict           # normalised facts for this lane (empty when unavailable)
    error: str           # short reason when not live, "" otherwise


class Bundle(TypedDict):
    run_id: str          # names the run folder under the state dir ("" if unrecorded)
    location: Location
    lanes: dict[str, Lane]
    credits: list[str]   # on-screen credits owed (e.g. "Flight data: adsb.fi")
    created_at: float


class Shot(TypedDict):
    shot_id: str             # "s01"
    role: str                # "wide", "street", "detail"
    source_kind: SourceKind
    still_path: str          # path RELATIVE to the DMM state dir
    label: str               # on-screen label; required for satellite and synthetic
    camera: dict             # {"provider", "id", "name", "distance_km", "observed_at"} or {}
    prompt: str              # motion prompt for the video model
    frames: int              # legal clip length from the frame contract


class Script(TypedDict):
    facts: list[str]         # one fact per line, from the distiller
    narration: str           # the text that is spoken
    rewritten: bool          # True when the LLM rewrite passed the number check
    numbers: list[str]       # every number in the facts, as written


class Voice(TypedDict):
    wav_path: str            # RELATIVE to the DMM state dir
    seconds: float
    sample_rate: int


class Clip(TypedDict):
    shot_id: str
    mp4_path: str            # RELATIVE to the DMM state dir; silent bt709 MP4
    frames: int
    fps: float
    source_kind: SourceKind
    label: str
    seconds_to_render: float
    peak_vram_gib: float     # 0.0 when not measured (CPU or test)
