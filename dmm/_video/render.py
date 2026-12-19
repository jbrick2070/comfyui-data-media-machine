"""Render DMM shots into silent clips on the local LTX lane.

``render_shots(shots, tier, seed)`` turns each :class:`~dmm.contracts.Shot`
(a still plus a motion prompt) into a silent bt709 MP4 under the DMM state
folder's ``clips/`` and returns one :class:`~dmm.contracts.Clip` per shot.

Three lanes, keyed by VRAM tier:

* ``16gb``     -- LTX 2.5 Distilled, two-stage, mix4x8 DiT (OTR ``ltx25_video``)
* ``24gb``     -- the same graph on the int8 DiT
* ``8gb_lite`` -- LTX-Video 0.9.8 distilled 2B, single pass, 512x288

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
from ..contracts import TIER_8GB_LITE, TIER_16GB, TIER_24GB, TIERS

_LOG = logging.getLogger("DMM.video.render")

#: The default clip length: 97 frames at 25 fps (3.88 s), the one length the
#: locked LTX 2.5 recipe renders and a legal 8n+1 length on the 8 GB lane.
DEFAULT_FRAMES = 97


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


def render_shots(shots, tier: str, seed: int, progress=None) -> list:
    """Render every shot on ``tier``'s lane; return one Clip per shot, in order.

    ``seed`` is the run seed; shot ``i`` renders with ``seed + i`` so two shots
    on the same still still differ, and a re-run with the same seed repeats.
    """
    shots = list(shots or [])
    cls = lane_class(tier)
    contract = cls.frame_contract
    plan = [(shot, _frames_for(shot, contract), _still_for(shot)) for shot in shots]
    if not plan:
        return []

    _require_weights(tier)
    evict_other_heavy_models(reason="DMM render %s" % tier)

    lane = _make_lane(tier)
    if callable(getattr(lane, "assert_usable", None)):
        lane.assert_usable(None, {})
    tick = _make_progress(progress, len(plan))
    clips_dir = dmm_paths.sub_dir("clips")
    cuda = _torch_cuda()
    clips = []
    prepared = None
    scope_token = None
    try:
        prepared = lane.prepare(None, {}, {})
        begin = getattr(lane, "begin_encoder_scope", None)
        if callable(begin):
            scope_token = begin()
        tick(0)
        for index, (shot, frames, still) in enumerate(plan):
            shot_seed = int(seed) + index
            request = _request_for(shot, lane, frames, shot_seed, still)
            _reset_peak(cuda)
            started = time.perf_counter()
            raw = lane.render_clip(request, prepared)
            elapsed = time.perf_counter() - started
            src = (raw or {}).get("out_path") or ""
            if not src or not os.path.isfile(src):
                raise RuntimeError("shot %r: the lane returned no clip file"
                                   % (shot.get("shot_id"),))
            dst = clips_dir / ("%02d_%s_%s.mp4" % (index, _safe_name(shot.get("shot_id")), tier))
            shutil.move(src, str(dst))
            clips.append({
                "shot_id": shot.get("shot_id") or "",
                "mp4_path": dmm_paths.to_rel(dst),
                "frames": int((raw or {}).get("frame_count") or frames),
                "fps": float(getattr(lane, "target_fps", 25)),
                "source_kind": shot.get("source_kind"),
                "label": shot.get("label", ""),
                "seconds_to_render": round(elapsed, 3),
                "peak_vram_gib": _peak_gib(cuda),
            })
            _LOG.info("[DMM video] %s rendered %s in %.1f s", tier,
                      shot.get("shot_id"), elapsed)
            tick(index + 1)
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
    return clips


__all__ = ["DEFAULT_FRAMES", "render_shots", "evict_other_heavy_models", "lane_class"]
