"""DMM_Locate and DMM_Gather: the first two stages of a report."""
from __future__ import annotations

import time

from ..contracts import T_BUNDLE, T_LOCATION, T_SHOTS

CATEGORY = "DataMediaMachine"


class DMMLocate:
    """Turn a place name or coordinates into a Location."""

    CATEGORY = CATEGORY
    FUNCTION = "run"
    RETURN_TYPES = (T_LOCATION, "STRING")
    RETURN_NAMES = ("location", "summary")
    DESCRIPTION = ("Type a city (add a region or country after a comma if needed) or coordinates "
                   "such as 64.14, -21.94. Uses a bundled GeoNames table first, offline.")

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
            }
        }

    def run(self, place, radius_km, allow_online_lookup):
        from ..geo import LocateError, locate

        try:
            loc = locate(place, radius_km=float(radius_km), allow_online=bool(allow_online_lookup))
        except LocateError as exc:
            raise ValueError(f"[DMM] {exc}") from None
        text = (f"{loc['name']}, {loc['admin1'] + ', ' if loc['admin1'] else ''}{loc['country'] or 'at sea'} "
                f"({loc['lat']:.4f}, {loc['lon']:.4f}), {loc['timezone']}, via {loc['source']}")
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
                                    "The flight feeds allow non-commercial use only. Turn off for commercial work."}),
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
            }
        }

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        return time.time()  # camera frames change every minute

    def run(self, bundle, shots, use_cameras, use_satellite, seed, use_map=True):
        from ..record import write_stage
        from ..scene import choose_scenes

        shot_list, credits, notes = choose_scenes(bundle, n_shots=int(shots), use_cameras=bool(use_cameras),
                                                  use_satellite=bool(use_satellite), seed=int(seed), use_map=bool(use_map))
        out = dict(bundle)
        out["credits"] = list(bundle.get("credits", [])) + [c for c in credits if c not in bundle.get("credits", [])]
        if bundle.get("run_id"):
            write_stage(bundle["run_id"], "scenes", {"shots": shot_list, "credits": out["credits"], "notes": notes})
        lines = [f"{s['shot_id']} {s['role']:6} {s['source_kind']:9} {s['label']}" for s in shot_list]
        lines += [f"note: {n}" for n in notes]
        return (shot_list, out, "\n".join(lines))
