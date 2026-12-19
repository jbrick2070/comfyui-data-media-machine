"""DMM Render: turn shots (stills + motion prompts) into silent video clips.

Runs the local LTX lane picked by ``tier``. Nothing heavy is imported at module
scope: torch, ComfyUI and the lane load inside ``execute``.
"""
from __future__ import annotations

from .. import contracts


class DMMRender:
    CATEGORY = "DataMediaMachine"
    RETURN_TYPES = (contracts.T_CLIPS,)
    RETURN_NAMES = ("clips",)
    FUNCTION = "execute"
    DESCRIPTION = (
        "Animates each shot's still into a silent clip on the local LTX video "
        "model. 16gb and 24gb use LTX 2.5 (two-stage, 1664x960); 8gb_lite uses "
        "LTX-Video 0.9.8 2B at 512x288. Model files must already be on disk: "
        "run `python scripts/dmm_provision.py` first."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "shots": (contracts.T_SHOTS,),
                "tier": (list(contracts.TIERS), {"default": contracts.TIER_16GB}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
            }
        }

    def execute(self, shots, tier, seed):
        from .._video.render import render_shots
        from ..stagelog import stage

        with stage("render_" + tier):
            clips = render_shots(list(shots or []), tier, int(seed))
        return (clips,)


NODE_CLASS_MAPPINGS = {"DMMRender": DMMRender}
NODE_DISPLAY_NAME_MAPPINGS = {"DMMRender": "DMM Render"}
