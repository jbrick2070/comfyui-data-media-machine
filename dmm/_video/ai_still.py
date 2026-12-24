# The recipe (split files, Qwen3 text encoder, AuraFlow shift 3.0, 8 steps, cfg 1.0) is from ComfyUI-OldTimeRadio
# nodes/_otr_image_engines/z_image_turbo.py at OTR commit eaecb1433 (2026-12-23), where it was measured on real renders.
"""Stills by Z-Image Turbo (Apache-2.0), for shots that have no real picture.

ComfyUI's own nodes do the work, inside this process, through
:mod:`dmm._video.wrapper_bridge`. The shared GPU lease is held for the whole batch, and
everything is unloaded before the video model needs the card.

Cold-import clean: torch and ComfyUI are imported only when a still is made.
"""
from __future__ import annotations

import logging
import time

from . import weights
from .errors import ModelFilesMissing

log = logging.getLogger("data_media_machine.ai_still")

#: The size of the stills the rest of the pack makes, so every lane can use them.
SIZE = (1664, 960)
STEPS, CFG, SHIFT = 8, 1.0, 3.0
LEASE_TIMEOUT_S = 120.0
NODES = {"unet": ("UNETLoader",), "clip": ("CLIPLoader",), "vae": ("VAELoader",), "sampling": ("ModelSamplingAuraFlow",),
         "words": ("CLIPTextEncode",), "nothing": ("ConditioningZeroOut",), "latent": ("EmptySD3LatentImage",), "sampler": ("KSampler",),
         "decode": ("VAEDecode",)}


def _runs_fp4() -> bool:
    """Whether the card computes in 4-bit floating point (NVIDIA Blackwell and later)."""
    try:
        import torch
        return bool(torch.cuda.is_available()) and torch.cuda.get_device_capability(0) >= (12, 0)
    except Exception:  # noqa: BLE001 -- no torch, no such card
        return False


def find_files(fp4: bool | None = None) -> dict:
    """``{"unet", "clip", "vae"}`` as file names: the smallest installed ones this card can
    run. Raises :class:`ModelFilesMissing` when a part has none."""
    fp4 = _runs_fp4() if fp4 is None else fp4
    picked, missing = {}, []
    for part, choices in weights.STILL_FILES.items():
        usable = [f for f in choices if fp4 or "fp4" not in f.name]
        problems = {f.name: weights.problem_with(f) for f in usable}
        found = next((f.name for f in usable if not problems[f.name]), None)
        if found:
            picked[part] = found
        else:
            wanted = next(f for f in usable if f.fetch)
            missing.append((wanted.name, wanted.subfolder, problems[wanted.name]))
    if missing:
        raise ModelFilesMissing("AI pictures", missing, "--ai-pictures --no-video")
    return picked


def graph(files: dict, prompt: str, seed: int, wire) -> dict:
    """The nodes for one still. At cfg 1.0 a negative prompt does nothing, so there is none."""
    return {
        "unet": {"class": "unet", "inputs": {"unet_name": files["unet"], "weight_dtype": "default"}},
        "clip": {"class": "clip", "inputs": {"clip_name": files["clip"], "type": "qwen_image"}},
        "vae": {"class": "vae", "inputs": {"vae_name": files["vae"]}},
        "sampling": {"class": "sampling", "inputs": {"model": wire("unet", 0), "shift": SHIFT}},
        "words": {"class": "words", "inputs": {"text": prompt, "clip": wire("clip", 0)}},
        "nothing": {"class": "nothing", "inputs": {"conditioning": wire("words", 0)}},
        "latent": {"class": "latent", "inputs": {"width": SIZE[0], "height": SIZE[1], "batch_size": 1}},
        "sampler": {"class": "sampler", "inputs": {
            "seed": int(seed), "steps": STEPS, "cfg": CFG, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
            "model": wire("sampling", 0), "positive": wire("words", 0), "negative": wire("nothing", 0), "latent_image": wire("latent", 0)}},
        "decode": {"class": "decode", "inputs": {"samples": wire("sampler", 0), "vae": wire("vae", 0)}},
    }


def _looks_empty(picture) -> bool:
    """A failed render is one flat colour, or noise-free black."""
    return float(picture.std()) < 6.0


def without_margin(picture):
    """The picture without the paper edge that prints and paintings are often given: where
    the outermost pixels are all one colour, everything up to the painted part is cut off.
    Same size and proportions as before."""
    import numpy as np
    from PIL import Image

    H, W = picture.shape[:2]
    rim = np.concatenate([picture[:4].reshape(-1, 3), picture[-4:].reshape(-1, 3), picture[:, :4].reshape(-1, 3), picture[:, -4:].reshape(-1, 3)])
    paper = np.median(rim, axis=0)
    if (np.abs(rim - paper).max(axis=1) < 24).mean() < 0.7:
        return picture
    painted = np.abs(picture.astype(np.int16) - paper).max(axis=2) > 32
    rows, columns = (np.flatnonzero(painted.mean(axis=axis) > 0.25) for axis in (1, 0))
    if len(rows) < H * 0.5 or len(columns) < W * 0.5:       # a drawing on open paper, not a framed one
        return picture
    inset, most = round(H * 0.014), round(H * 0.08)         # rough and rounded edges; snow can look like paper
    top, bottom = min(rows[0] + inset, most), max(rows[-1] + 1 - inset, H - most)
    left, right = min(columns[0] + inset, most), max(columns[-1] + 1 - inset, W - most)
    scale = min((bottom - top) / H, (right - left) / W)
    h, w = round(H * scale), round(W * scale)
    top, left = (top + bottom - h) // 2, (left + right - w) // 2
    return np.asarray(Image.fromarray(picture[top:top + h, left:left + w]).resize((W, H), Image.LANCZOS))


def make(files: dict, jobs: list[tuple[str, int]]) -> list:
    """One RGB array per ``(prompt, seed)``, or None where the model failed. Never raises for
    that, whatever goes wrong: the drawing of the place is shown instead."""
    from ..paths import redact

    out: list = []
    try:
        _make_all(files, jobs, out)
    except Exception as exc:  # noqa: BLE001 -- a busy card or a missing node must not cost the report
        log.warning("[DMM.ai_still] the image model could not run (%s: %s)", type(exc).__name__, redact(str(exc)))
    return out + [None] * (len(jobs) - len(out))


def _make_all(files: dict, jobs: list[tuple[str, int]], out: list) -> None:
    from .._shared import gpu_residency
    from . import wrapper_bridge as bridge

    classes = bridge.resolve_graph_classes(NODES)
    lease = gpu_residency.acquire(timeout_s=LEASE_TIMEOUT_S)
    try:
        for n, (prompt, seed) in enumerate(jobs, 1):
            started = time.perf_counter()
            try:
                images = bridge.run_graph(graph(files, prompt, seed, bridge.Wire), classes, terminal="decode",
                                          free_after_use=True, keep={"unet"}, evict_after_use={"clip"})[0]
                picture = bridge.images_to_uint8(images)[0]
                if _looks_empty(picture):
                    raise RuntimeError("the picture came out empty")
                out.append(without_margin(picture))
                log.info("[DMM.ai_still] still %d of %d in %.1f s", n, len(jobs), time.perf_counter() - started)
            except Exception as exc:  # noqa: BLE001 -- the drawing of the place is shown instead
                from ..paths import redact
                log.warning("[DMM.ai_still] still %d of %d failed (%s: %s)", n, len(jobs), type(exc).__name__, redact(str(exc)))
                out.append(None)
            finally:
                bridge.reclaim_idle_models(reason="DMM still")
    finally:
        try:
            from .vram_levers import flush_comfy_models
            flush_comfy_models(reason="DMM stills")
        finally:
            gpu_residency.release(lease)


__all__ = ["SIZE", "find_files", "graph", "make", "without_margin"]
