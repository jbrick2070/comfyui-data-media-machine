"""DMM_Assemble: join the silent clips, lay the narration (and ducked music)
under them, and write the finished report MP4 to ComfyUI's output folder.

Heavy imports (numpy for the optional music input, the ffmpeg helpers) happen
inside ``execute`` only.
"""
from __future__ import annotations

from ..contracts import T_BUNDLE, T_CLIPS, T_VOICE


def _music_to_wav(music) -> str | None:
    """A ComfyUI AUDIO dict -> a float WAV in the state folder (relative path)."""
    if not music:
        return None
    import hashlib

    import numpy as np

    from .. import paths
    from ..voice.wav import write_float_wav

    waveform = music.get("waveform")
    rate = int(music.get("sample_rate") or 0)
    if waveform is None or rate <= 0:
        return None
    data = waveform.detach().cpu().float().numpy() if hasattr(waveform, "detach") else np.asarray(waveform)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 3:   # [batch, channels, samples] -> first item
        data = data[0]
    if data.ndim == 2:   # [channels, samples] -> [samples, channels]
        data = data.T
    digest = hashlib.sha256(data.tobytes()[:1 << 20] + str(data.shape).encode("utf-8")).hexdigest()[:16]
    out = paths.sub_dir("assemble", "music") / ("music_%s.wav" % digest)
    if not out.is_file():
        write_float_wav(out, data, rate)
    return paths.to_rel(out)


class DMMAssemble:
    CATEGORY = "DataMediaMachine"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report_path",)
    OUTPUT_NODE = True
    DESCRIPTION = ("Joins the clips with a short crossfade, adds the narration and optional ducked music, "
                   "and writes the report MP4 plus a manifest to the output folder. Returns the path "
                   "relative to the output folder.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clips": (T_CLIPS,),
                "voice": (T_VOICE,),
                "filename": ("STRING", {"default": "dmm_report"}),
                "hud_style": (["minimal", "terminal"], {"default": "minimal"}),
                "music": (["data ambient", "off"], {"default": "data ambient",
                                                   "tooltip": "A quiet score from the weather, ducked under the voice. "
                                                              "A connected music_audio input takes its place."}),
            },
            "optional": {
                "bundle": (T_BUNDLE,),
                "music_audio": ("AUDIO",),
            },
        }

    def execute(self, clips, voice, filename="dmm_report", hud_style="minimal", music="data ambient",
                bundle=None, music_audio=None):
        from ..acceptance import check_clips
        from ..assemble import mux_report
        from ..hud import burn_overlays

        from ..stagelog import read as read_stages
        from ..stagelog import stage

        run_id = (bundle or {}).get("run_id", "")
        with stage("assemble", run_id):
            # The label overlay is part of assembly, not an option: a synthetic or
            # satellite shot can never reach the output unlabelled.
            burned = burn_overlays(list(clips or []), bundle=bundle, style=hud_style)
            check_clips(burned)
            music_wav = _music_to_wav(music_audio)
            if music_wav is None and music == "data ambient":
                from ..music import write_bed

                weather = ((bundle or {}).get("lanes", {}).get("weather") or {}).get("data") or {}
                total = sum(float(c.get("frames", 0)) / float(c.get("fps") or 24) for c in burned)
                music_wav = write_bed(max(total, float(voice.get("seconds", 0))) + 2.0, weather)
            rel = mux_report(burned, voice, music_wav, filename)
        if run_id:
            from ..record import write_stage

            write_stage(run_id, "assemble", {"report": rel, "clips": burned,
                                             "stages": read_stages(run_id)})
        return {"ui": {"text": [rel]}, "result": (rel,)}
