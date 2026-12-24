"""DMM_Voice: speak the script's narration with local Kokoro (kokoro-onnx).

Heavy imports (numpy, onnxruntime, kokoro_onnx) happen inside ``execute``
only; this module imports the standard library and DMM's own constants.
"""
from __future__ import annotations

from ..contracts import T_SCRIPT, T_VOICE

#: Mirrors dmm.voice.kokoro.ENGLISH_VOICES (imported lazily there; a test
#: keeps the two equal).
VOICE_CHOICES = [
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole",
    "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
    "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]


class DMMVoice:
    CATEGORY = "DataMediaMachine"
    FUNCTION = "execute"
    RETURN_TYPES = (T_VOICE,)
    RETURN_NAMES = ("voice",)
    DESCRIPTION = ("Voices the script's narration locally with Kokoro (ONNX, CPU or GPU). "
                   "The voice, about 340 MB, is never downloaded here; run get_models.py in this pack's folder once.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "script": (T_SCRIPT,),
                "voice": (VOICE_CHOICES, {"default": "af_heart"}),
                "speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, voice="af_heart"):
        """ComfyUI asks this when Run is pressed, before the pictures are made: a minute
        or two sooner than execute() would find the voice missing."""
        if voice is not None and voice not in VOICE_CHOICES:      # asked for here, so ComfyUI leaves the check to us
            return "the voice %r is not in the list" % (voice,)
        from ..voice import why_silent

        return why_silent(voice) or True      # None: another node will choose the voice, and which one is not known yet

    def execute(self, script, voice, speed):
        from ..stagelog import stage
        from ..voice import speak

        text = (script or {}).get("narration", "")
        with stage("voice"):
            out = speak(text, voice, float(speed))
        return (out,)
