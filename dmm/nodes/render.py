"""DMM Render: turn shots into silent video clips.

By default nothing is generated: films of real pictures and drawings in which
the day passes. ``video_model`` can hand the camera stills to a local AI video
model instead. Nothing heavy is imported at module scope: torch, ComfyUI and the
lane load inside ``execute``.
"""
from __future__ import annotations

from .. import contracts


class DMMRender:
    CATEGORY = "DataMediaMachine"
    RETURN_TYPES = (contracts.T_CLIPS,)
    RETURN_NAMES = ("clips",)
    FUNCTION = "execute"
    DESCRIPTION = (
        "Turns each shot into a silent clip. fast (no AI) plays real satellite and "
        "camera pictures as a time-lapse and draws 24 hours of the real town; it "
        "needs no video model and no GPU. The other choices animate the camera "
        "stills with AI: auto uses LTX-2.5 (1664x960) on 16gb and 24gb, and "
        "LTX-Video 0.9.8 2B (768x448) on 8gb_lite. Their files must already be on "
        "disk: run `python scripts/dmm_provision.py` from the GitHub copy first."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "shots": (contracts.T_SHOTS,),
                "tier": (list(contracts.TIERS), {"default": contracts.TIER_16GB}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
            },
            # Optional and last, so graphs saved before the picker still load.
            # Such a graph has no value for it and gets the default.
            "optional": {
                "video_model": (list(contracts.VIDEO_MODELS), {
                    "default": contracts.MODEL_FAST,
                    "tooltip": "What moves the camera pictures. fast (no AI) shows real older pictures from the same "
                               "camera. auto picks the AI model for the tier.",
                }),
            },
        }

    def execute(self, shots, tier, seed, video_model=contracts.MODEL_FAST):
        from .._video.render import render_shots
        from ..stagelog import stage

        with stage("render_" + tier):
            clips = render_shots(list(shots or []), tier, int(seed), video_model=video_model)
        return (clips,)
