"""Render DMM shots into silent clips on the local LTX lane.

``render_shots(shots, tier, seed, video_model=...)`` turns each :class:`~dmm.contracts.Shot`
into a silent bt709 MP4 under the DMM state folder's ``clips/`` and returns one
:class:`~dmm.contracts.Clip` per shot.

A shot with a brief (``ai``) is painted first: :mod:`dmm.imagine` writes its prompts,
:mod:`dmm._video.ai_still` makes the still, and the video model moves it. Of the
others only camera shots can go to a video model, and only when one is picked. With
``MODEL_FAST`` a camera shot is a film of the camera's own older pictures, or its
still over the drawn town. Satellite films, drawings and zooms never need a
model or a GPU (:mod:`dmm.films`, :mod:`dmm.day`, :mod:`dmm.still_zoom`).

Three model lanes, keyed by VRAM tier:

* ``16gb``     -- LTX 2.5 Distilled, two-stage, mix4x8 DiT (OTR ``ltx25_video``)
* ``24gb``     -- the same graph on the int8 DiT
* ``8gb_lite`` -- LTX-Video 0.9.8 distilled 2B, single pass, 768x448

``video_model`` can pick another lane than the tier's own (:func:`lane_tier`).

Order of work, and why:

1. Validate the tier, every shot's frame count against the lane's frame
   contract, and every still -- before anything heavy, so a bad shot list
   costs nothing.
2. Check the weights on disk (:mod:`dmm._video.weights`). A missing or
   truncated file raises :class:`~dmm._video.errors.ModelFilesMissing`, which
   names the file and says to run ``python scripts/dmm_provision.py``. Nodes
   never download.
3. Evict other heavy models (:func:`evict_other_heavy_models`) and only then
   let the lane take the shared GPU lease and load.
4. Render shot by shot; always tear the lane down, success or failure.

Cold-import clean: torch and ComfyUI are imported lazily, and only on the real
render path.
"""
from __future__ import annotations

import logging
import os
import shutil
import time

from .. import paths as dmm_paths
from ..contracts import (CAMERA_INSET_LABEL, CAMERA_INSET_SANTA_LABEL, CAMERA_LABEL, CAMERA_ZOOM_LABEL, MODEL_AUTO, MODEL_FAST,
                         MODEL_LTX25, MODEL_LTX_2B, MOVE_DRAW, MOVE_FILM, MOVE_MODEL, SRC_CAMERA, SRC_GENERATED, TIER_8GB_LITE, TIER_16GB, TIER_24GB, TIERS, VIDEO_MODELS)

_LOG = logging.getLogger("DMM.video.render")

#: The default clip length: 97 frames at 25 fps (3.88 s), the one length the
#: locked LTX 2.5 recipe renders and a legal 8n+1 length on the 8 GB lane.
DEFAULT_FRAMES = 97
#: The size of the clips each lane delivers, so the other shots match them.
CLIP_SIZE = {TIER_16GB: (1664, 960), TIER_24GB: (1664, 960), TIER_8GB_LITE: (768, 448)}
#: The size on every card when no model is used.
FAST_SIZE = (1664, 960)
FPS = 25.0
#: A drawing shows 12.5 pictures a second, each for two video frames.
HELD = 2
INSET_S = 5.0


def _lane_classes():
    """Tier -> engine class. Imported here, not at module scope, so importing
    this module stays light."""
    from .eng_ltx25 import Ltx25Video24gbEngine, Ltx25VideoEngine
    from .eng_ltx_8gb import Ltx8gbEngine
    return {
        TIER_16GB: Ltx25VideoEngine,
        TIER_24GB: Ltx25Video24gbEngine,
        TIER_8GB_LITE: Ltx8gbEngine,
    }


def lane_class(tier: str):
    if tier not in TIERS:
        raise ValueError("unknown tier %r; expected one of %s"
                         % (tier, ", ".join(TIERS)))
    return _lane_classes()[tier]


def lane_tier(tier: str, video_model: str = MODEL_AUTO) -> str:
    """The tier whose lane runs ``video_model`` on a ``tier`` card."""
    lane_class(tier)
    if video_model not in VIDEO_MODELS:
        raise ValueError("unknown video model %r; expected one of %s" % (video_model, ", ".join(VIDEO_MODELS)))
    if video_model == MODEL_LTX_2B:
        return TIER_8GB_LITE
    if video_model == MODEL_LTX25 and tier == TIER_8GB_LITE:
        raise ValueError("%s needs the 16gb or 24gb tier; on 8gb_lite pick %s or %s"
                         % (MODEL_LTX25, MODEL_AUTO, MODEL_LTX_2B))
    return tier


def _make_lane(tier: str):
    return lane_class(tier)()


def _require_weights(tier: str):
    from . import weights
    return weights.require_files(tier)


def evict_other_heavy_models(reason: str = "DMM video render") -> dict:
    """Make room before the LTX lane loads.

    Two things, both best-effort:

    * Detach every model ComfyUI still holds in this process
      (:func:`dmm._video.vram_levers.free_pipeline_residue`).
    * Report who holds the shared cross-process GPU lease. The lease is a
      lock, not an evictor: it cannot unload another process's model. The lane
      waits on it in ``prepare`` and fails with a clear timeout if another
      heavy job never lets go.
    """
    report = {"lease_held": False, "lease_owner": None, "residue": None}
    try:
        from .._shared import gpu_residency
        report["lease_held"] = bool(gpu_residency.is_held())
        if report["lease_held"]:
            report["lease_owner"] = gpu_residency.read_owner()
            _LOG.info("[DMM video] GPU lease is held by %r; the lane will wait for it",
                      report["lease_owner"])
    except Exception as exc:  # noqa: BLE001 - reporting only
        _LOG.debug("[DMM video] lease check failed: %s", exc)
    try:
        from .vram_levers import free_pipeline_residue
        report["residue"] = free_pipeline_residue(reason=reason)
    except Exception as exc:  # noqa: BLE001 - eviction is best-effort
        _LOG.warning("[DMM video] residue free failed (non-fatal): %s", exc)
    return report


def _frames_for(shot, contract) -> int:
    raw = shot.get("frames") or 0
    try:
        frames = int(raw)
    except (TypeError, ValueError):
        raise ValueError("shot %r: frames=%r is not a whole number"
                         % (shot.get("shot_id"), raw)) from None
    if frames <= 0:
        frames = DEFAULT_FRAMES
    if not contract.is_legal_length(frames):
        legal = contract.largest_legal_at_most(frames)
        nxt = contract.smallest_legal_at_least(frames)
        raise ValueError(
            "shot %r asks for %d frames, which this lane cannot render "
            "(nearest legal lengths: %s and %s)"
            % (shot.get("shot_id"), frames, legal, nxt))
    return frames


def _still_for(shot) -> str:
    rel = shot.get("still_path") or ""
    if not rel:
        raise ValueError("shot %r has no still_path" % (shot.get("shot_id"),))
    path = dmm_paths.from_rel(rel)
    if not path.is_file():
        raise FileNotFoundError("shot %r: still %s is missing"
                                % (shot.get("shot_id"), rel))
    return str(path)


def _request_for(shot, lane, frames: int, seed: int, still: str) -> dict:
    w, h = tuple(getattr(lane, "render_canvas", (832, 480)))
    return {
        "shot_id": shot.get("shot_id") or "shot",
        "text_prompt": shot.get("prompt") or "",
        "camera": not shot.get("ai"),
        "timing": {"target_frame_count": int(frames)},
        "seed_bundle": {"request_seed": int(seed)},
        "asset_refs": {"init_image": still},
        "canvas": {"w": int(w), "h": int(h), "aspect_policy": "crop"},
    }


def _torch_cuda():
    """``torch.cuda`` when torch is already importable and a GPU is there."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda
    except Exception:  # noqa: BLE001 - no torch, no GPU: peak reads 0.0
        return None
    return None


def _reset_peak(cuda) -> None:
    if cuda is None:
        return
    try:
        cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001 - telemetry only
        pass


def _peak_gib(cuda) -> float:
    if cuda is None:
        return 0.0
    try:
        return round(float(cuda.max_memory_allocated()) / float(1 << 30), 3)
    except Exception:  # noqa: BLE001 - telemetry only
        return 0.0


def _safe_name(text: str) -> str:
    keep = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(text))
    return keep[:48] or "shot"


def _make_progress(progress, total: int):
    """Accept a callable ``progress(done, total)``, an object with ``at(n)``,
    or ``None`` (then a ComfyUI bar when running inside ComfyUI)."""
    if progress is None:
        try:
            from .._shared.node_progress import NodeProgress
            bar = NodeProgress(total, label="DMM render")
            return lambda done: bar.at(done)
        except Exception:  # noqa: BLE001 - display only
            return lambda done: None
    if callable(getattr(progress, "at", None)):
        return lambda done: progress.at(done)
    if callable(progress):
        return lambda done: progress(done, total)
    return lambda done: None


def render_shots(shots, tier: str, seed: int, progress=None, video_model: str = MODEL_AUTO) -> list:
    """Render every shot; return one Clip per shot, in order.

    ``seed`` is the run seed; shot ``i`` renders with ``seed + i`` so two shots
    on the same still still differ, and a re-run with the same seed repeats.
    """
    shots = list(shots or [])
    tier = lane_tier(tier, video_model)
    size = FAST_SIZE if video_model == MODEL_FAST else CLIP_SIZE[tier]
    contract = lane_class(tier).frame_contract
    modelled, others = [], []
    painted = [(i, shot) for i, shot in enumerate(shots) if shot.get("ai")]
    # The camera films stay real with MODEL_FAST; only what is generated anyway needs a model then.
    ai_tier = lane_tier(tier, MODEL_AUTO) if video_model == MODEL_FAST else tier
    for i, shot in enumerate(shots):
        still, motion = _still_for(shot), shot.get("motion") or MOVE_MODEL
        if shot.get("ai"):
            continue
        if motion == MOVE_MODEL and video_model != MODEL_FAST:
            modelled.append((i, shot, _frames_for(shot, contract), still))
        else:
            others.append((i, shot, still))
    if modelled:
        _require_weights(tier)
    still_files = None
    if painted:
        from . import ai_still
        still_files = ai_still.find_files()
        _require_weights(ai_tier)
    tick = _make_progress(progress, len(shots)) if shots else None
    clips = _camera_films([(i, shot) for i, shot, _still in others if shot.get("source_kind") == SRC_CAMERA], tier, size)
    for i, shot, still in others:
        if i not in clips:
            clips[i] = _clip_without_model(i, shot, still, tier, size)
        tick(len(clips))
    if painted:
        for i, shot in _paint(painted, still_files, seed):
            if shot.get("ai"):
                modelled.append((i, shot, _frames_for(shot, lane_class(ai_tier).frame_contract), _still_for(shot)))
            else:                                       # no picture came out: the drawing of the place
                clips[i] = _clip_without_model(i, shot, _still_for(shot), tier, size)
    if modelled:
        done_before = len(clips)
        try:
            clips.update(_render_with_model(modelled, ai_tier, seed, lambda done: tick(done_before + done), size))
        except Exception as exc:  # noqa: BLE001 -- the model could not start; AI shots have a drawing ready
            if not all(shot.get("ai") for _i, shot, _frames, _still in modelled):
                raise
            for i, shot, _frames, _still in modelled:
                clips[i] = _drawing_instead(i, shot, tier, size, exc)
            tick(len(clips))
    return [clips[i] for i in range(len(shots))]


def _drawing_instead(index: int, shot, tier: str, size: tuple, exc: Exception | None = None) -> dict:
    """The drawn clip of the place, for an AI shot that could not be moved."""
    why = " (%s: %s)" % (type(exc).__name__, dmm_paths.redact(str(exc))) if exc else ""
    _LOG.warning("[DMM video] %s: using the drawing of the place%s", shot.get("shot_id"), why)
    return _clip_without_model(index, shot["drawn"], _still_for(shot["drawn"]), tier, size)


def _paint(rows: list, files: dict, seed: int) -> list:
    """Each ``(index, shot)`` with a generated still, its label and its motion prompt, or as
    the plain drawn shot where no still came out."""
    from PIL import Image

    from .. import imagine
    from . import ai_still

    evict_other_heavy_models(reason="DMM AI pictures")
    prompts = imagine.write_prompts([shot["ai"] for _i, shot in rows], seed=int(seed))
    for (_i, shot), words in zip(rows, prompts):
        _LOG.info("[DMM video] %s, still by %s: %s", shot.get("shot_id"), words["by"], words["still"])
        _LOG.info("[DMM video] %s, motion: %s", shot.get("shot_id"), words["motion"])
    pictures = ai_still.make(files, [(words["still"], int(seed) + i) for (i, _shot), words in zip(rows, prompts)])
    out = []
    for (i, shot), words, picture in zip(rows, prompts, pictures):
        drawn = {name: value for name, value in shot.items() if name != "ai"}
        if picture is None:
            out.append((i, drawn))
            continue
        path = dmm_paths.from_rel(shot["still_path"])
        path = path.with_name(path.stem + "_ai.jpg")
        Image.fromarray(picture).save(path, "JPEG", quality=93)
        told = shot["ai"]
        out.append((i, dict(shot, still_path=dmm_paths.to_rel(path), prompt=words["motion"], prompts=words, motion=MOVE_MODEL, frames=DEFAULT_FRAMES,
                            source_kind=SRC_GENERATED, label=imagine.label_for(told), drawn=drawn)))
    return out


def _clip_path(index: int, shot, tier: str):
    """Where a clip goes: a folder for each report, as two of them may be on their way at once."""
    home = (shot.get("still_path") or "").replace("\\", "/").split("/")
    run = [_safe_name(home[1])] if home[0] == "runs" and len(home) > 2 else []
    return dmm_paths.sub_dir("clips", *run) / ("%02d_%s_%s.mp4" % (index, _safe_name(shot.get("shot_id")), tier))


def _clip_record(shot, dst, frames: int, started: float, label: str, film: dict | None = None) -> dict:
    clip = {
        "shot_id": shot.get("shot_id") or "", "mp4_path": dmm_paths.to_rel(dst), "frames": frames, "fps": FPS,
        "source_kind": shot.get("source_kind"), "label": label,
        "seconds_to_render": round(time.perf_counter() - started, 3), "peak_vram_gib": 0.0,
    }
    if film:
        clip["film"] = {name: film[name] for name in ("times", "show", "clock")}
    return clip


def _camera_films(rows: list, tier: str, size: tuple) -> dict:
    """Clips made of each camera's own older pictures, by index; a camera that
    keeps none is left out. The wait is for the network, so they run together."""
    from concurrent.futures import ThreadPoolExecutor

    from .. import films, visitor

    def make(row):
        index, shot = row
        started, dst, job = time.perf_counter(), _clip_path(index, shot, tier), shot.get("drawing")
        if not job or shot.get("motion") != MOVE_MODEL:
            return None
        through = visitor.through_the_sky(dict(job["santa"], turn=job["index"]), job["lat"], job["lon"], size, FPS) if job.get("santa") else None
        try:
            film, label = films.camera_film(shot["camera"], job["now"], _zone(job["timezone"]), size, dst, through)
        except Exception as exc:  # noqa: BLE001 - the live still is shown instead
            _LOG.info("[DMM video] %s: no camera film: %s", shot.get("shot_id"), dmm_paths.redact(str(exc)))
            return None
        return index, _clip_record(shot, dst, film["frames"], started, label, film)

    with ThreadPoolExecutor(3) as pool:
        return dict(made for made in pool.map(make, rows) if made)


def _clip_without_model(index: int, shot, still: str, tier: str, size: tuple) -> dict:
    """A satellite film, a drawing, a live still over a drawing, or at last a plain zoom."""
    from .. import day, drawing
    from ..globe import _write_clip
    started, dst, label = time.perf_counter(), _clip_path(index, shot, tier), shot.get("label", "")
    motion, job = shot.get("motion"), dict(shot.get("drawing") or {})
    if motion == MOVE_FILM:
        film = shot["film"]
        _resize(dmm_paths.from_rel(film["clip"]), size, dst)
        return _clip_record(shot, dst, film["frames"], started, label, film)
    if motion == MOVE_MODEL and shot.get("source_kind") == SRC_CAMERA and job:
        day.town(job["lat"], job["lon"])         # saves the map, so the helpers do not all fetch it
        seen = job.get("santa") and job["santa"]["way"] != "street"
        label = label.replace(CAMERA_LABEL, CAMERA_INSET_SANTA_LABEL if seen else CAMERA_INSET_LABEL, 1)
        job["count"] = round(INSET_S * FPS / HELD)
    elif motion == MOVE_DRAW:
        job["count"] = max(2, int(shot["frames"]) // HELD)
    else:
        return _zoom_clip(index, shot, int(shot.get("frames") or DEFAULT_FRAMES), still, tier, size)
    job["size"] = list(size)
    count = _write_clip(drawing.pictures(job), size, FPS, HELD, dst)
    film = {"times": day.times(job), "show": HELD, "clock": "minute"} if motion == MOVE_DRAW else None
    return _clip_record(shot, dst, count, started, label, film)


def _zone(name: str):
    from ..sun import _zone as find
    return find(name)


def _resize(src, size: tuple, dst) -> None:
    from ..assemble.mux import _ffmpeg, _run, _video_size
    if tuple(_video_size(src)) == tuple(size):
        shutil.copyfile(src, dst)
        return
    _run([_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-an", "-vf",
          "scale=%d:%d:flags=lanczos,format=yuv420p" % tuple(size), "-c:v", "libx264", "-preset", "medium", "-crf", "17",
          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart",
          str(dst)], "resizing a film")


def _zoom_clip(index: int, shot, frames: int, still: str, tier: str, size: tuple) -> dict:
    from ..still_zoom import write_zoom
    started, dst = time.perf_counter(), _clip_path(index, shot, tier)
    count = write_zoom(still, dst, size, frames, FPS)
    return _clip_record(shot, dst, count, started, shot.get("label", "").replace(CAMERA_LABEL, CAMERA_ZOOM_LABEL, 1))


def _render_faithful(lane, request: dict, prepared, still: str) -> dict | None:
    """The lane's clip, or None when it does not show the scene the camera saw.

    Only a lane that sets ``check_scene`` is checked; the bigger model keeps to
    the still on its own."""
    raw = lane.render_clip(request, prepared)
    clip = (raw or {}).get("out_path") or ""
    if not getattr(lane, "check_scene", False) or not os.path.isfile(clip):
        return raw
    from . import faithful
    changed, moving = faithful.measure(clip, still, lane.render_canvas)
    problem = faithful.verdict(changed, moving)
    _LOG.info("[DMM video] %s: %.0f%% of the background changed, movement across %.0f%%%s", request["shot_id"],
              changed * 100, moving * 100, "; not used, " + problem if problem else "")
    if not problem:
        return raw
    os.unlink(clip)
    return None


def _render_with_model(plan: list, tier: str, seed: int, tick, size: tuple | None = None) -> dict:
    """Render ``(index, shot, frames, still)`` rows on the tier's lane; clips by index, in
    the lane's own size or in ``size``."""
    size = size or CLIP_SIZE[tier]
    evict_other_heavy_models(reason="DMM render %s" % tier)

    lane = _make_lane(tier)
    if callable(getattr(lane, "assert_usable", None)):
        lane.assert_usable(None, {})
    cuda = _torch_cuda()
    clips = {}
    prepared = None
    scope_token = None
    try:
        prepared = lane.prepare(None, {}, {})
        begin = getattr(lane, "begin_encoder_scope", None)
        if callable(begin):
            scope_token = begin()
        for done, (index, shot, frames, still) in enumerate(plan, 1):
            shot_seed = int(seed) + index
            request = _request_for(shot, lane, frames, shot_seed, still)
            _reset_peak(cuda)
            started = time.perf_counter()
            raw = problem = None
            try:
                raw = _render_faithful(lane, request, prepared, still)
                if shot.get("ai") and raw is not None and not os.path.isfile(raw.get("out_path") or ""):
                    raise RuntimeError("the lane returned no clip file")
            except Exception as exc:  # noqa: BLE001 -- out of memory included; only AI shots have a drawing ready
                if not shot.get("ai"):
                    raise
                raw, problem = None, exc.with_traceback(None)      # the traceback would keep the model's tensors
            elapsed = time.perf_counter() - started
            if raw is None and shot.get("ai"):
                clips[index] = _drawing_instead(index, shot, tier, size, problem)
                tick(done)
                continue
            if raw is None:
                _LOG.warning("[DMM video] %s: using a plain zoom of the camera picture", shot.get("shot_id"))
                clips[index] = dict(_zoom_clip(index, shot, frames, still, tier, size),
                                    seconds_to_render=round(elapsed, 3), peak_vram_gib=_peak_gib(cuda))
                tick(done)
                continue
            src = (raw or {}).get("out_path") or ""
            if not src or not os.path.isfile(src):
                raise RuntimeError("shot %r: the lane returned no clip file"
                                   % (shot.get("shot_id"),))
            dst = _clip_path(index, shot, tier)
            if tuple(size) == CLIP_SIZE[tier]:
                shutil.move(src, str(dst))
            else:
                _resize(src, size, dst)
                os.unlink(src)
            vram_peak = _peak_gib(cuda)
            raw_peak_mb = (raw or {}).get("vram_peak_mb")
            if raw_peak_mb is not None:
                try:
                    vram_peak = max(vram_peak, round(float(raw_peak_mb) / 1024.0, 3))
                except (TypeError, ValueError):
                    pass
            clips[index] = {
                "shot_id": shot.get("shot_id") or "",
                "mp4_path": dmm_paths.to_rel(dst),
                "frames": int((raw or {}).get("frame_count") or frames),
                "fps": float(getattr(lane, "target_fps", 25)),
                "source_kind": shot.get("source_kind"),
                "label": shot.get("label", ""),
                "seconds_to_render": round(elapsed, 3),
                "peak_vram_gib": vram_peak,
            }
            if shot.get("ai"):
                clips[index]["prompts"] = shot["prompts"]
                if shot["ai"].get("traveller"):          # the night of the flight, not the weather of now
                    clips[index]["film"] = {"times": [shot["ai"]["at"]], "show": clips[index]["frames"], "clock": "minute"}
            _LOG.info("[DMM video] %s rendered %s in %.1f s", tier,
                      shot.get("shot_id"), elapsed)
            tick(done)
    finally:
        end = getattr(lane, "end_encoder_scope", None)
        if callable(end) and scope_token is not None:
            try:
                end(scope_token)
            except Exception as exc:  # noqa: BLE001 - never mask the render error
                _LOG.warning("[DMM video] encoder scope close failed: %s", exc)
        if prepared is not None:
            try:
                lane.teardown(prepared)
            except Exception as exc:  # noqa: BLE001 - never mask the render error
                _LOG.warning("[DMM video] lane teardown failed: %s", exc)
        try:
            from .vram_levers import flush_comfy_models
            flush_comfy_models(reason="DMM render %s teardown" % tier)
        except Exception as exc:  # noqa: BLE001 - never mask the render error
            _LOG.warning("[DMM video] post-episode flush failed: %s", exc)
    return clips


__all__ = ["DEFAULT_FRAMES", "render_shots", "evict_other_heavy_models", "lane_class", "lane_tier"]
