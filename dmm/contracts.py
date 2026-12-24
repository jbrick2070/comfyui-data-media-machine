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
SRC_GENERATED = "generated"
SourceKind = Literal["camera", "satellite", "synthetic", "map", "generated"]

#: Burned onto every shot that is not a live camera frame. Cannot be turned off.
SYNTHETIC_LABEL = "No live view nearby, scene drawn from data"
SATELLITE_LABEL = "Satellite view, NASA GIBS"
#: The same for a day drawn hour by hour, with and without a map of the place.
DAY_MAP_LABEL = "24 hours drawn from map, sun and weather data, not a live view"
DAY_SKY_LABEL = "24 hours drawn from sun and weather data, not a live view"
#: The same with the traveller of Santa mode in it.
DAY_MAP_SANTA_LABEL = "24 hours drawn from map, sun and weather data, traveller added, not a live view"
DAY_SKY_SANTA_LABEL = "24 hours drawn from sun and weather data, traveller added, not a live view"
SYNTHETIC_LABELS = (SYNTHETIC_LABEL, DAY_MAP_LABEL, DAY_SKY_LABEL, DAY_MAP_SANTA_LABEL, DAY_SKY_SANTA_LABEL)
#: Starts the label of every camera shot: the picture is real, its movement is not.
CAMERA_LABEL = "Live camera still, motion generated:"
#: The same for a camera shot that is only zoomed: nothing in it was generated.
CAMERA_ZOOM_LABEL = "Live camera still, slow zoom:"
#: Real pictures from one camera, played in order.
CAMERA_FILM_LABEL = "Real camera pictures, time-lapse:"
#: One live still, whole and unmoved, over the drawn town.
CAMERA_INSET_LABEL = "Live camera still on a drawn map:"
#: Both again, with the traveller of Santa mode drawn into the picture.
CAMERA_FILM_SANTA_LABEL = "Real camera pictures, traveller drawn in:"
CAMERA_INSET_SANTA_LABEL = "Live camera still on a drawn map, traveller drawn in:"
CAMERA_LABELS = (CAMERA_LABEL, CAMERA_ZOOM_LABEL, CAMERA_FILM_LABEL, CAMERA_INSET_LABEL, CAMERA_FILM_SANTA_LABEL,
                 CAMERA_INSET_SANTA_LABEL)
MAP_LABEL = "Animated map drawn from open data, not a live view"
#: The same for the ground cut open.
SLICE_LABEL = "Slice through the ground, drawn from height data, not a live view"
#: The flight of Santa mode, over the map or, where there is none, over open water.
SANTA_LABEL = "Santa mode: a story drawn on the real map, not a live view"
SANTA_SKY_LABEL = "Santa mode: a story drawn from sun and weather data, not a live view"
#: The opener with the traveller's way from home on the globe.
MAP_SANTA_LABEL = "Animated map drawn from open data, gold trail added, not a live view"
MAP_LABELS = (MAP_LABEL, MAP_SANTA_LABEL, SLICE_LABEL, SANTA_LABEL, SANTA_SKY_LABEL)
#: A picture an AI model made up. The data chose what is in it, nobody saw it.
GENERATED_LABEL = "Picture made by AI from map and weather data, not a live view"
GENERATED_SANTA_LABEL = "Santa mode: a story picture made by AI, not a live view"
#: The same where the map or the weather of the place is missing.
GENERATED_BARE_LABEL = "Picture made by AI, not a live view"
GENERATED_LABELS = (GENERATED_LABEL, GENERATED_SANTA_LABEL, GENERATED_BARE_LABEL)
#: Ends the label of a satellite film with the traveller's trail on it.
TRAIL_NOTE = ", gold trail drawn in"
DUSK_NOTE = " (black: the winter sun is too low there)"

# ---- what moves the picture ----
MOVE_MODEL = "model"  # the video model animates the still
MOVE_FILM = "film"    # real pictures of one view, played in order
MOVE_DRAW = "draw"    # a drawing in which the day passes
MOVE_ZOOM = "zoom"    # a plain camera move over the still, when nothing else is possible

# ---- Santa mode ----
SANTA_OFF = "off"
SANTA_NOW = "today"
SANTA_OLD = "around 1900"
SANTA_MODES = (SANTA_OFF, SANTA_NOW, SANTA_OLD)

# ---- VRAM tiers ----
TIER_16GB = "16gb"
TIER_24GB = "24gb"
TIER_8GB_LITE = "8gb_lite"
TIERS = (TIER_16GB, TIER_24GB, TIER_8GB_LITE)

# ---- what moves the camera pictures ----
MODEL_FAST = "fast (no AI)"  # older pictures from the same camera, or the still on a drawn map
MODEL_AUTO = "auto"  # LTX-2.5 on 16gb and 24gb, LTX-Video 2B on 8gb_lite
MODEL_LTX25 = "LTX-2.5"
MODEL_LTX_2B = "LTX-Video 2B"
VIDEO_MODELS = (MODEL_FAST, MODEL_AUTO, MODEL_LTX25, MODEL_LTX_2B)


class Location(TypedDict):
    name: str            # "Reykjavik"
    country: str         # ISO 3166-1 alpha-2, "" when at sea
    admin1: str          # state / region, may be ""
    lat: float
    lon: float
    timezone: str        # IANA name, "UTC" when unknown
    radius_km: float     # search radius for nearby feeds
    source: str          # "geonames_bundled", "open_meteo_geocoder", "coordinates"
    setting: str         # "town", "land" (far from any town) or "water"; read it with geo.setting_of


class Lane(TypedDict):
    lane: str            # "weather", "hours", "air", "marine", "quakes", "alerts", "hazards", "flights", "ground"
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
    santa: dict          # Santa mode only: dmm.santa.plan's answer, else absent


class Shot(TypedDict):
    shot_id: str             # "s01"
    role: str                # "wide", "street", "detail"
    source_kind: SourceKind
    still_path: str          # path RELATIVE to the DMM state dir
    label: str               # on-screen label; required for satellite and synthetic
    camera: dict             # {"provider", "id", "name", "distance_km", "observed_at"} or {}
    prompt: str              # motion prompt for the video model, "" for every other shot
    motion: str              # MOVE_MODEL, MOVE_FILM, MOVE_DRAW or MOVE_ZOOM
    film: dict               # MOVE_FILM: {"clip" (relative path), "frames", "fps", "times", "show", "clock"}
    drawing: dict            # MOVE_DRAW and camera shots: a job for dmm.day, without its size and count
    ai: dict                 # a brief of dmm.imagine when the shot is to be generated instead of drawn, else absent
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
    text: str                # what is said, for the captions; may be absent


class Clip(TypedDict):
    shot_id: str
    mp4_path: str            # RELATIVE to the DMM state dir; silent bt709 MP4
    frames: int
    fps: float
    source_kind: SourceKind
    label: str
    seconds_to_render: float
    peak_vram_gib: float     # 0.0 when not measured (CPU or test)
    film: dict               # when time passes in the clip: {"times", "show", "clock"}, else absent
    prompts: dict            # generated clips: {"still", "motion", "by"}, else absent
