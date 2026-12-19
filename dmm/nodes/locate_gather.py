"""DMM_Locate and DMM_Gather: the first two stages of a report."""
from __future__ import annotations

import time

from ..contracts import T_BUNDLE, T_LOCATION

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
            }
        }

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        return time.time()  # always fetch fresh data

    def run(self, location, deadline_s):
        from ..gather import gather, summary
        from ..record import new_run_id, write_stage

        bundle = gather(location, deadline_s=float(deadline_s))
        bundle["run_id"] = new_run_id(location["name"])
        write_stage(bundle["run_id"], "gather", dict(bundle))
        return (bundle, summary(bundle))
