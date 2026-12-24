"""DMM_Assemble: join the silent clips, lay the narration (and ducked music)
under them, and write the finished report MP4 to ComfyUI's output folder.

Heavy imports (numpy for the optional music input, the ffmpeg helpers) happen
inside ``execute`` only.
"""
from __future__ import annotations

import logging
import math

from ..contracts import T_BUNDLE, T_CLIPS, T_VOICE

log = logging.getLogger("data_media_machine.assemble")
CLOSING_ZOOM_S = 8.0  # about how long each closing picture stays up
SHORTEST_VIEW_S = 4.0  # less than this is not worth a flight over the town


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


def _closing_zooms(run_id: str, seconds: float, size: tuple, fps: float) -> list:
    """The last resort with no network: slow zooms over this run's own pictures,
    satellite first, for ``seconds`` once joined."""
    import time

    from .. import paths, record
    from ..assemble.mux import CROSSFADE_S
    from ..contracts import CAMERA_LABEL, CAMERA_ZOOM_LABEL, SRC_SATELLITE
    from ..still_zoom import write_zoom

    try:
        shots = record.read_stage(run_id, "scenes")["shots"]
        shots = [s for s in shots if paths.from_rel(s["still_path"]).is_file()]
    except (OSError, ValueError, KeyError):
        return []
    shots.sort(key=lambda s: s["source_kind"] != SRC_SATELLITE)
    count = max(1, round(seconds / CLOSING_ZOOM_S)) if shots else 0
    clips = []
    for i in range(count):
        started, shot = time.perf_counter(), shots[i % len(shots)]
        out = paths.sub_dir("clips", run_id) / f"closing{i + 1}.mp4"
        frames = math.ceil((seconds + CROSSFADE_S * (count - 1)) / count * fps)
        write_zoom(paths.from_rel(shot["still_path"]), out, size, frames, fps, inward=i % 2 == 0)
        clips.append({"shot_id": f"closing{i + 1}", "mp4_path": paths.to_rel(out), "frames": frames, "fps": fps,
                      "source_kind": shot["source_kind"],
                      "label": shot["label"].replace(CAMERA_LABEL, CAMERA_ZOOM_LABEL, 1),
                      "seconds_to_render": round(time.perf_counter() - started, 3), "peak_vram_gib": 0.0})
    return clips


def _closing(bundle: dict, now: float, seconds: float, size: tuple, fps: float) -> tuple[list, list]:
    """Where there is no map to fly over: the whole region from space over the last
    24 hours, else a sky and sea drawn from the data. Returns (clips, credits)."""
    import time

    from .. import day, drawing, films, globe, paths
    from ..contracts import SRC_SATELLITE, SRC_SYNTHETIC, SYNTHETIC_LABEL
    from ..geo import setting_of
    from ..providers.cameras import GIBS_CREDIT

    started, loc, run_id = time.perf_counter(), bundle["location"], bundle.get("run_id", "")
    if not loc:
        return [], []
    out = paths.sub_dir("clips", run_id) / "closing.mp4"
    clip = {"shot_id": "closing", "mp4_path": paths.to_rel(out), "peak_vram_gib": 0.0}
    try:
        film, label, _last = films.satellite_day(loc, now, size, out, films.WIDE_HALF_KM, seconds)
        clip.update(frames=film["frames"], fps=film["fps"], source_kind=SRC_SATELLITE, label=label,
                    film={k: film[k] for k in ("times", "show", "clock")})
        credits = [GIBS_CREDIT, films.GEOCOLOR_CREDIT]
    except films.NoFilm as exc:
        log.info("[DMM.assemble] no wide satellite film: %s", exc)
        lanes, credits = bundle.get("lanes") or {}, []
        weather = (lanes.get("weather") or {}).get("data") or {}
        if not weather:
            return [], []
        held = max(1, round(fps / 12.5))
        job = {"kind": "sky_day", "lat": loc["lat"], "lon": loc["lon"], "start": now, "end": now + 1, "part": [0, 1],
               "hours": {"time": [now - 3600, now + 3600], **{k: [weather.get(k)] * 2 for k in day.SERIES}},
               "marine": (lanes.get("marine") or {}).get("data"), "setting": setting_of(loc), "seed": 1, "size": list(size),
               "count": max(2, math.ceil(seconds * fps / held))}
        frames = globe._write_clip(drawing.pictures(job), size, fps, held, out)
        clip.update(frames=frames, fps=fps, source_kind=SRC_SYNTHETIC, label=SYNTHETIC_LABEL)
    return [dict(clip, seconds_to_render=round(time.perf_counter() - started, 3))], credits


def _from_above(bundle: dict, now: float, seconds: float, size: tuple, fps: float) -> tuple[list, list]:
    """The town from the air, or the region from space where there is none, or the pictures
    of this run once more. Returns (clips, credits)."""
    from .. import globe

    loc, run_id = bundle["location"], bundle.get("run_id", "")
    weather = (bundle.get("lanes", {}).get("weather") or {}).get("data") or {}
    made = globe.render_flyover(loc, weather, now, seconds, size, fps, run_id)
    if made:
        return [made[0]], list(made[1])
    clips, owed = _closing(bundle, now, seconds, size, fps)
    return clips or _closing_zooms(run_id, seconds, size, fps), owed


def _ending(bundle: dict, now: float, missing: float, size: tuple, fps: float) -> tuple[list, list]:
    """Clips for the narration that outlasts the shots: the town from the air (or
    the region from space where there is none), then the ground under it cut open.
    Returns (clips, credits)."""
    from .. import ground
    from ..assemble.mux import CROSSFADE_S

    loc, run_id, need, below = bundle["location"], bundle.get("run_id", ""), missing + CROSSFADE_S + 0.5, None
    if loc and missing >= ground.LEAST_S:
        alone = need < ground.SLICE_S + SHORTEST_VIEW_S
        below = ground.render_slice(loc, need if alone else ground.SLICE_S, size, fps, run_id)
        if below and alone:
            return [below[0]], below[1]
        if below:
            need += CROSSFADE_S - ground.SLICE_S
    clips, owed = _from_above(bundle, now, need, size, fps)
    if below:
        clips, owed = [*clips, below[0]], owed + below[1]
    return clips, owed


def _reveal(run_id: str, voice: dict) -> float | None:
    """The second of the narration at which the last present is opened."""
    from .. import record
    from ..santa import REVEAL

    try:
        text = record.read_stage(run_id, "script")["narration"]
    except (OSError, ValueError, KeyError):
        return None
    at = text.find(REVEAL)
    return float(voice.get("seconds", 0)) * at / len(text) if at > 0 else None


def _with_map_clips(clips: list, voice: dict, bundle: dict | None, opener: bool, fill: bool) -> tuple[list, dict | None]:
    """Add the shared globe opener, and the ending when the narration is longer
    than the picture. Returns new clips and a bundle with their credits."""
    if not clips or not bundle or not (opener or fill or bundle.get("santa")):
        return clips, bundle
    import time

    from .. import globe, paths
    from ..assemble.mux import CROSSFADE_S, _video_size

    size = _video_size(paths.from_rel(clips[0]["mp4_path"]))
    fps = float(clips[0].get("fps") or 24)
    loc, now, run_id = bundle["location"], bundle.get("created_at") or time.time(), bundle.get("run_id", "")
    out, credits = list(clips), list(bundle.get("credits", []))

    def still_missing() -> float:
        shown = sum(float(c.get("frames", 0)) / float(c.get("fps") or fps) for c in out) - CROSSFADE_S * (len(out) - 1)
        return float(voice.get("seconds", 0)) - shown

    if opener:
        clip, owed = globe.render_opener(loc, now, size, fps, run_id, (bundle.get("santa") or {}).get("home"))
        out.insert(0, clip)
        credits += [c for c in owed if c not in credits]
    if fill or bundle.get("santa"):
        missing = still_missing()
        if bundle.get("santa"):              # the flight is the end of the story, so it always comes
            from .. import flight

            rest = missing + CROSSFADE_S + 0.8 - flight.LONGEST_S
            if fill and rest > 0:            # few shots: a look from above first, not one endless flight
                more, owed = _from_above(bundle, now, max(SHORTEST_VIEW_S, rest + CROSSFADE_S), size, fps)
                out += more
                credits += [c for c in owed if c not in credits]
                missing = still_missing()
            reveal = _reveal(run_id, voice)
            begins = float(voice.get("seconds", 0)) - missing - CROSSFADE_S
            clip, owed = flight.render_flight(bundle, now, missing + CROSSFADE_S + 0.8, size, fps,
                                              None if reveal is None else reveal - begins)
            out.append(clip)
            credits += [c for c in owed if c not in credits]
        elif missing > 1.0:
            more, owed = _ending(bundle, now, missing, size, fps)
            out += more
            for credit in owed:
                if credit not in credits:
                    credits.append(credit)
    return out, dict(bundle, credits=credits)


def _postcard(clip: dict, report: str, credits: list) -> None:
    """A still of the stop next to the report, with its label and the credits it owes."""
    from PIL import Image

    from .. import paths
    from ..assemble.mux import _ffmpeg, _run
    from ..hud import overlay_image

    out = (paths.output_dir() / report).with_name((paths.output_dir() / report).stem + "_postcard.jpg")
    still = paths.sub_dir("clips_hud") / (out.stem + ".png")
    end = clip["frames"] / float(clip["fps"]) - clip["credits_s"] - 1.0
    _run([_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-ss", "%.2f" % max(0.0, min(clip["postcard_s"], end)),
          "-i", str(paths.from_rel(clip["mp4_path"])), "-frames:v", "1", str(still)], "saving the postcard")
    owed = " \u00b7 ".join(c for c in credits if c.startswith(("Place names", "Weather:", "Elevation", "Map")))
    with Image.open(still) as src:
        img = src.convert("RGBA")
    Image.alpha_composite(img, overlay_image(img.size, "", credits=owed)).convert("RGB").save(out, quality=92)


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
                "opener": (["globe", "off"], {"default": "globe", "tooltip":
                           "Every report opens on the same globe, which turns and zooms down to the place. "
                           "Needs the bundle input."}),
                "flyover_fill": ("BOOLEAN", {"default": True, "tooltip":
                                 "When the narration outlasts the shots, fly around the real buildings, then cut "
                                 "the ground open to show the hills and the sea floor. Needs the bundle input."}),
            },
            "optional": {
                "bundle": (T_BUNDLE,),
                "music_audio": ("AUDIO",),
            },
        }

    def execute(self, clips, voice, filename="dmm_report", hud_style="minimal", music="data ambient",
                opener="globe", flyover_fill=True, bundle=None, music_audio=None):
        from ..acceptance import check_clips
        from ..assemble import mux_report
        from ..hud import burn_overlays
        from ..paths import redact
        from ..stagelog import read as read_stages
        from ..stagelog import stage

        run_id = (bundle or {}).get("run_id", "")
        with stage("assemble", run_id):
            # The label overlay is part of assembly, not an option: a synthetic or
            # satellite shot can never reach the output unlabelled.
            clips, bundle = _with_map_clips(list(clips or []), voice, bundle, opener == "globe", bool(flyover_fill))
            burned = burn_overlays(clips, bundle=bundle, style=hud_style)
            check_clips(burned)
            music_wav = _music_to_wav(music_audio)
            if music_wav is None and music == "data ambient":
                from ..music import write_bed

                weather = ((bundle or {}).get("lanes", {}).get("weather") or {}).get("data") or {}
                total = sum(float(c.get("frames", 0)) / float(c.get("fps") or 24) for c in burned)
                music_wav = write_bed(max(total, float(voice.get("seconds", 0))) + 2.0, weather, bells=bool((bundle or {}).get("santa")))
            rel = mux_report(burned, voice, music_wav, filename, (bundle or {}).get("credits") or ())
            if (bundle or {}).get("santa"):
                try:
                    _postcard(burned[-1], rel, bundle.get("credits", []))
                except Exception as exc:  # noqa: BLE001 -- the report itself is finished
                    log.warning("[DMM.assemble] no postcard: %s: %s", type(exc).__name__, redact(str(exc)))
        if run_id:
            from ..record import write_stage

            write_stage(run_id, "assemble", {"report": rel, "clips": burned,
                                             "stages": read_stages(run_id)})
        return {"ui": {"text": [rel]}, "result": (rel,)}
