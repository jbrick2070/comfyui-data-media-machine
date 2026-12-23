"""The model files each DMM video tier needs, and the check that they are there.

Source of truth: ComfyUI-OldTimeRadio ``scripts/otr_fetch_lane_weights.py``
(lanes ``ltx25_16gb`` / ``ltx25_24gb`` / ``ltx_8gb``), ``scripts/otr_provision.py``
and ``scripts/_otr_headless_model_paths.yaml`` at OTR commit
b6d272690984006dfaf44fa4ed09083434b81ee1. Sizes and SHA-256 digests are copied
from there. ``t5xxl_fp16.safetensors``, which OTR never pinned, was pinned from
the Hugging Face Hub on 2026-12-19. ``TO_PIN`` is kept for future entries.

This module never downloads anything. ``require_files`` only looks at the disk
and raises :class:`~dmm._video.errors.ModelFilesMissing`, whose message tells
the user to run ``python scripts/dmm_provision.py``.

Stdlib only at module scope; ``folder_paths`` is imported lazily and is
optional.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from ..contracts import TIER_8GB_LITE, TIER_16GB, TIER_24GB
from .errors import ModelFilesMissing

TO_PIN = "TO_PIN"


@dataclass(frozen=True)
class ModelFile:
    """One weight file. ``subfolder`` is the ComfyUI ``models/`` folder it goes
    in; ``folder_keys`` are the ``folder_paths`` keys the loader resolves it by
    (first match wins)."""

    name: str
    subfolder: str
    size: int
    sha256: str
    repo: str
    revision: str
    repo_path: str
    folder_keys: tuple = ()

    def keys(self):
        return self.folder_keys or (self.subfolder,)


_LTX25_QUANT_REPO = "joeygambino/LTX-2.5-Quantized"
_LTX25_QUANT_REV = "00f505424717d526f7b00f51c415de789c3f661c"
#: Byte-identical mirror of Lightricks' gated LTX-2.5 VAE/upscaler files.
_LTX25_MIRROR_REPO = "yuvraj108c/LTX-2.5"
_LTX25_MIRROR_REV = "9a165b41a60dd72000d756c71c32ff30a52e6ffa"

_LTX25_TEXT_ENCODER = ModelFile(
    name="gemma4-12b-ltx25-comfy-w4a8.safetensors",
    subfolder="text_encoders", size=10_604_342_914,
    sha256="bdd2d205d795b9692d2beea357dd28f3c530cccadcdf88ce64f5d978e3573a68",
    repo=_LTX25_QUANT_REPO, revision=_LTX25_QUANT_REV,
    repo_path="gemma4-12b-ltx25-comfy-w4a8.safetensors",
    folder_keys=("text_encoders", "clip"))
_LTX25_VIDEO_VAE = ModelFile(
    name="ltx-2.5-video-vae-bf16.safetensors",
    subfolder="vae", size=1_472_223_346,
    sha256="847e14ca7f3355debca0cea4eaa24ac0fbcdf0061da054ac89ca638a869ddba3",
    repo=_LTX25_MIRROR_REPO, revision=_LTX25_MIRROR_REV,
    repo_path="ltx-2.5-video-vae-bf16.safetensors")
_LTX25_AUDIO_VAE = ModelFile(
    name="ltx-2.5-audio-vae-bf16.safetensors",
    subfolder="vae", size=364_866_540,
    sha256="c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5",
    repo=_LTX25_MIRROR_REPO, revision=_LTX25_MIRROR_REV,
    repo_path="ltx-2.5-audio-vae-bf16.safetensors")
_LTX25_UPSCALER = ModelFile(
    name="ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    subfolder="latent_upscale_models", size=995_778_752,
    sha256="eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8",
    repo=_LTX25_MIRROR_REPO, revision=_LTX25_MIRROR_REV,
    repo_path="ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")

WEIGHTS = {
    TIER_16GB: (
        ModelFile(
            name="LTX25-distilled-DiT-comfy-mix4x8-13.8GB.safetensors",
            subfolder="diffusion_models", size=13_810_250_240,
            sha256="00c0d93a9223a25d78b08dd1828b9846d81b654cf42acb8c209055529d391fba",
            repo=_LTX25_QUANT_REPO, revision=_LTX25_QUANT_REV,
            repo_path="LTX25-distilled-DiT-comfy-mix4x8-13.8GB.safetensors",
            folder_keys=("diffusion_models", "unet")),
        _LTX25_TEXT_ENCODER, _LTX25_VIDEO_VAE, _LTX25_AUDIO_VAE, _LTX25_UPSCALER,
    ),
    TIER_24GB: (
        ModelFile(
            name="LTX25-distilled-DiT-comfy-int8.safetensors",
            subfolder="diffusion_models", size=21_504_050_168,
            sha256="a9adb1c33604ea90c2023f7855bc5b5300b5156b257a6aa3756a2b34ba8d0326",
            repo=_LTX25_QUANT_REPO, revision=_LTX25_QUANT_REV,
            repo_path="LTX25-distilled-DiT-comfy-int8.safetensors",
            folder_keys=("diffusion_models", "unet")),
        _LTX25_TEXT_ENCODER, _LTX25_VIDEO_VAE, _LTX25_AUDIO_VAE, _LTX25_UPSCALER,
    ),
    TIER_8GB_LITE: (
        ModelFile(
            name="ltxv-2b-0.9.8-distilled.safetensors",
            subfolder="checkpoints", size=6_340_744_492,
            sha256="76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f",
            repo="Lightricks/LTX-Video",
            revision="8984fa25007f376c1a299016d0957a37a2f797bb",
            repo_path="ltxv-2b-0.9.8-distilled.safetensors"),
        ModelFile(
            name="t5xxl_fp16.safetensors",
            subfolder="text_encoders", size=9_787_841_024,
            sha256="6e480b09fae049a72d2a8c5fbccb8d3e92febeb233bbe9dfe7256958a9167635",
            repo="comfyanonymous/flux_text_encoders",
            revision="6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5",
            repo_path="t5xxl_fp16.safetensors",
            folder_keys=("text_encoders", "clip")),
    ),
}

_models_root_override = None


def set_models_root_for_tests(path):
    """Point the fallback ``models/`` folder somewhere else and stop asking
    ``folder_paths`` (tests and scripts only). ``None`` restores the default."""
    global _models_root_override
    _models_root_override = None if path is None else str(path)


def _default_models_root():
    """<ComfyUI>/models, for a pack at <ComfyUI>/custom_nodes/<pack>/dmm/_video."""
    here = os.path.abspath(__file__)
    pack = os.path.dirname(os.path.dirname(os.path.dirname(here)))
    return os.path.join(os.path.dirname(os.path.dirname(pack)), "models")


def resolve(entry: ModelFile):
    """Absolute path of ``entry`` on this machine, or ``None``.

    Asks ComfyUI's ``folder_paths`` first (so ``extra_model_paths.yaml`` is
    honoured), then falls back to ``<models root>/<subfolder>/<name>``.
    """
    if _models_root_override is None:
        try:
            import folder_paths  # type: ignore  # provided by ComfyUI
        except Exception:
            folder_paths = None
        if folder_paths is not None:
            for key in entry.keys():
                try:
                    hit = folder_paths.get_full_path(key, entry.name)
                except Exception:
                    hit = None
                if hit and os.path.isfile(hit):
                    return hit
    root = _models_root_override or _default_models_root()
    path = os.path.join(root, entry.subfolder, entry.name)
    return path if os.path.isfile(path) else None


def files_for(tier: str):
    try:
        return WEIGHTS[tier]
    except KeyError:
        raise ValueError("unknown video tier %r; expected one of %s"
                         % (tier, ", ".join(sorted(WEIGHTS)))) from None


def check_files(tier: str):
    """``[(name, subfolder, problem), ...]`` for every file that is absent or
    smaller than its expected size. Empty means the tier can start. Sizes only:
    hashing 20 GB on every run would cost more than the render; the provision
    script verifies digests."""
    problems = []
    for entry in files_for(tier):
        path = resolve(entry)
        if path is None:
            problems.append((entry.name, entry.subfolder, "not found"))
            continue
        try:
            size = os.path.getsize(path)
        except OSError:
            size = -1
        if size < entry.size:
            problems.append((entry.name, entry.subfolder,
                             "%d of %d bytes: truncated download" % (max(size, 0), entry.size)))
    return problems


def require_files(tier: str):
    """Raise :class:`ModelFilesMissing` unless every file ``tier`` needs is on
    disk at full size. Returns ``{name: path}`` on success."""
    problems = check_files(tier)
    if problems:
        raise ModelFilesMissing(tier, problems)
    return {entry.name: resolve(entry) for entry in files_for(tier)}


__all__ = ["TO_PIN", "ModelFile", "WEIGHTS", "files_for", "check_files",
           "require_files", "resolve", "set_models_root_for_tests"]
