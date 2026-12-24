"""DMM_Locate and DMM_Gather: the first two stages of a report."""
from __future__ import annotations

import logging
import time

from ..contracts import SANTA_MODES, SANTA_OFF, T_BUNDLE, T_LOCATION, T_SHOTS

CATEGORY = "DataMediaMachine"
log = logging.getLogger("dmm.locate")


def _show_on_node(text: str, node_id) -> None:
    """Show the chosen place on the node itself. Only a display: outside ComfyUI
    there is nothing to show it on, and an older ComfyUI has no such call."""
    if node_id is None:
        return
    try:
        from server import PromptServer

        PromptServer.instance.send_progress_text(text, node_id)
    except (ImportError, AttributeError) as exc:
        log.debug("[DMM.locate] place not shown on the node: %s", exc)


class DMMLocate:
    """Turn a place name or coordinates into a Location."""

    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (T_LOCATION, "STRING")
    RETURN_NAMES = ("location", "summary")
    DESCRIPTION = ("Type a city (add a region or country after a comma if needed) or coordinates "
                   "such as 64.14, -21.94. Uses a bundled GeoNames table first, offline. Or turn on "
                   "random_place: a random point on Earth, then the closest town to it.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "place": ("STRING", {"default": "Los Angeles, US", "multiline": False,
                                     "tooltip": "City name, 'City, Region', 'City, Country', or 'lat, lon'"}),
                "radius_km": ("FLOAT", {"default": 50.0, "min": 5.0, "max": 300.0, "step": 5.0,
                                        "tooltip": "How far to look for cameras and local feeds"}),
                "allow_online_lookup": ("BOOLEAN", {"default": True,
                                                    "tooltip": "Ask Open-Meteo's geocoder when the offline table has no match"}),
            },
            "optional": {
                "random_place": ("BOOLEAN", {"default": False,
                                             "tooltip": "Ignore the typed place: pick a random point on Earth and "
                                                        "go to the closest town"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                                 "tooltip": "Which random place. The same number always gives the same town; set the "
                                            "control below to randomize for a new one each run"}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def run(self, place, radius_km, allow_online_lookup, random_place=False, seed=0, unique_id=None):
        from ..geo import LAND, LocateError, country_name, locate, random_location, setting_of

        picked = ""
        if random_place:
            loc, picked = random_location(seed, radius_km=float(radius_km))
        else:
            try:
                loc = locate(place, radius_km=float(radius_km), allow_online=bool(allow_online_lookup))
            except LocateError as exc:
                raise ValueError(f"[DMM] {exc}") from None
        text = (f"{loc['name']}, {loc['admin1'] + ', ' if loc['admin1'] else ''}{country_name(loc['country']) if loc['country'] else 'far from any town' if setting_of(loc) == LAND else 'at sea'} "
                f"({loc['lat']:.4f}, {loc['lon']:.4f}), {loc['timezone']}, via {loc['source']}")
        if picked:
            text = f"{picked}: {text}"
            log.info("[DMM.locate] %s", text)
        _show_on_node(text, unique_id)
        return (loc, text)


class DMMGather:
    """Fetch every data lane for a Location, in parallel, never failing the run."""

    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (T_BUNDLE, "STRING")
    RETURN_NAMES = ("bundle", "summary")
    DESCRIPTION = "Weather, air, sea, quakes, alerts, hazards and flights from free keyless feeds."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "location": (T_LOCATION,),
                "deadline_s": ("INT", {"default": 30, "min": 5, "max": 120,
                                       "tooltip": "Hard limit for the whole gather stage"}),
                "include_flights": ("BOOLEAN", {"default": True, "tooltip":
                                    "The flight feeds allow non-commercial use only. Turn off for commercial work, and "
                                    "see the README: Open-Meteo's free weather service has the same limit."}),
            }
        }

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        return time.time()  # always fetch fresh data

    def run(self, location, deadline_s, include_flights=True):
        from ..gather import gather, summary
        from ..providers import base
        from ..record import new_run_id, write_stage

        lanes = None if include_flights else [ln for ln in base.lanes() if ln != "flights"]
        bundle = gather(location, lanes=lanes, deadline_s=float(deadline_s))
        if not include_flights:
            bundle["lanes"]["flights"] = base.unavailable("flights", "", "turned off")
        bundle["run_id"] = new_run_id(location["name"])
        write_stage(bundle["run_id"], "gather", dict(bundle))
        from ..stagelog import set_current_run

        set_current_run(bundle["run_id"])
        return (bundle, summary(bundle))


def _with_santa(bundle: dict, mode: str, use_map: bool) -> dict:
    """A copy of the bundle with tonight's traveller in it, and the weather forecast for the night."""
    from .. import santa
    from ..contracts import LIVE
    from ..providers import base
    from ..providers.feeds import OpenMeteoHours

    feed = OpenMeteoHours()
    feed.ahead = 26
    lanes, credits = dict(bundle["lanes"]), list(bundle.get("credits", []))
    try:
        lane = feed.fetch(bundle["location"])
        if lane["status"] == LIVE:
            lanes["hours"] = lane
            if feed.credit not in credits:           # Gather's own request may have failed
                credits.append(feed.credit)
    except Exception as exc:  # noqa: BLE001 -- the weather of right now will do
        log.info("[DMM.santa] no forecast for tonight: %s", exc)
    out = dict(bundle, lanes=lanes, credits=credits)
    out["santa"] = santa.plan(out, mode, bundle.get("created_at") or base.now(), use_map)
    log.info("[DMM.santa] %s, %s, %s", out["santa"]["who"], out["santa"]["team"], mode)
    return out


class DMMSceneSource:
    """Pick the picture for each shot: live camera, satellite, or a labelled
    scene drawn from data. The synthetic label cannot be turned off."""

    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (T_SHOTS, T_BUNDLE, "STRING")
    RETURN_NAMES = ("shots", "bundle", "summary")
    DESCRIPTION = ("Nearest healthy public camera first. With none, the shot is drawn from the data and "
                   "always labelled 'No live view nearby, scene drawn from data'.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle": (T_BUNDLE,),
                "shots": ("INT", {"default": 3, "min": 1, "max": 6}),
                "use_cameras": ("BOOLEAN", {"default": True}),
                "use_satellite": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
                "use_map": ("BOOLEAN", {"default": True, "tooltip":
                            "Draw the real streets and buildings (OpenStreetMap) when there is no camera"}),
            },
            # Optional and last, so graphs saved before Santa mode still load.
            "optional": {
                "santa_mode": (list(SANTA_MODES), {"default": SANTA_OFF, "tooltip":
                               "Tells the report as a story: the gift-bringer of that country travels through the real "
                               "streets at night, drawn in and labelled. around 1900 uses the older customs where "
                               "they are known."}),
                "ai_pictures": ("BOOLEAN", {"default": False, "tooltip":
                                "Shots without a real picture are painted by local AI from the place's real data and "
                                "then moved by the video model, instead of drawn, and labelled as made by AI. Real "
                                "camera and satellite films stay as they are. Needs the Z-Image Turbo and LTX files."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        return time.time()  # camera frames change every minute

    def run(self, bundle, shots, use_cameras, use_satellite, seed, use_map=True, santa_mode=SANTA_OFF, ai_pictures=False):
        from ..record import write_stage
        from ..scene import choose_scenes

        if santa_mode != SANTA_OFF:
            bundle = _with_santa(bundle, santa_mode, bool(use_map))
        shot_list, credits, notes = choose_scenes(bundle, n_shots=int(shots), use_cameras=bool(use_cameras),
                                                  use_satellite=bool(use_satellite), seed=int(seed), use_map=bool(use_map),
                                                  ai_pictures=bool(ai_pictures))
        out = dict(bundle)
        out["credits"] = list(bundle.get("credits", [])) + [c for c in credits if c not in bundle.get("credits", [])]
        if bundle.get("run_id"):
            record = {"shots": shot_list, "credits": out["credits"], "notes": notes}
            write_stage(bundle["run_id"], "scenes", dict(record, santa=bundle["santa"]) if bundle.get("santa") else record)
        lines = [f"{s['shot_id']} {s['role']:6} {s['source_kind']:9} {s['label']}" for s in shot_list]
        lines += [f"note: {n}" for n in notes]
        return (shot_list, out, "\n".join(lines))
