# Copied from ComfyUI-OldTimeRadio nodes/_otr_vram_levers.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for DMM: dropped OTR's writer-LLM and Bark cache steps (DMM has neither) and the post-prompt release; renamed free_otr_pipeline_residue to free_pipeline_residue; no sys.path bootstrap.
"""Free VRAM residue before the LTX lane loads ("Lever 1").

By the time DMM renders video, the earlier stages (gather, still
generation, voice) are finished, but ComfyUI may still hold their models on
the GPU. This drains them in one pass before the heavy LTX weights load:
DETACH every ComfyUI-tracked patcher (weights to the offload device), then
``gc.collect`` and flush the allocator so the free figure is real.

It deliberately does NOT call ``unload_all_models`` -- the targeted detach is
the actual VRAM move.

Every step is best-effort: a missing API on an older torch / Comfy combo, or
a model that was never loaded, is a no-op, never a raise. With no ComfyUI and
no torch (tests) the whole call is a cheap no-op that returns a report.
"""
from __future__ import annotations

import logging

log = logging.getLogger("DMM.video.vram_levers")


def _vram_snapshot() -> dict:
    """Best-effort ``(allocated, reserved, free, total)`` in MB.

    Every field is ``float('nan')`` when no accelerator can be probed
    (headless test runs). Pure telemetry -- never raises.
    """
    snap = {
        "alloc_mb": float("nan"),
        "reserved_mb": float("nan"),
        "free_mb": float("nan"),
        "total_mb": float("nan"),
    }
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            snap["alloc_mb"] = torch.cuda.memory_allocated() / (1024 ** 2)
            snap["reserved_mb"] = torch.cuda.memory_reserved() / (1024 ** 2)
            free_b, total_b = torch.cuda.mem_get_info()
            snap["free_mb"] = free_b / (1024 ** 2)
            snap["total_mb"] = total_b / (1024 ** 2)
            return snap
    except Exception:  # noqa: BLE001
        return snap
    try:
        if torch.backends.mps.is_available():
            ceiling_b = float(torch.mps.recommended_max_memory())
            held_b = float(torch.mps.driver_allocated_memory())
            snap["alloc_mb"] = float(torch.mps.current_allocated_memory()) / (1024 ** 2)
            snap["reserved_mb"] = held_b / (1024 ** 2)
            if ceiling_b > 0:
                snap["total_mb"] = ceiling_b / (1024 ** 2)
                snap["free_mb"] = max(0.0, ceiling_b - held_b) / (1024 ** 2)
    except Exception:  # noqa: BLE001 -- older torch without torch.mps: stay nan
        pass
    return snap


def free_pipeline_residue(*, reason: str = "") -> dict:
    """Free every ComfyUI-tracked model left resident before the LTX lane.

    Steps:
      1. detach tracked patchers    -- weights -> offload device
      2. ``gc.collect()``
      3. ``mm.soft_empty_cache(force=True)``
      4. ``torch.cuda.synchronize() / empty_cache() / ipc_collect()``

    Returns a report dict with before/after VRAM telemetry and the steps that
    ran / failed. Best-effort: never raises.
    """
    import gc

    steps_run: list = []
    steps_failed: list = []
    before = _vram_snapshot()

    mm = None
    try:
        import comfy.model_management as mm  # type: ignore
    except Exception as exc:  # noqa: BLE001
        steps_failed.append(f"import comfy.model_management ({exc})")
        mm = None
    if mm is not None:
        # Walk ``current_loaded_models`` and ``detach(unpatch_all=True)`` each
        # patcher: it mutates the SHARED patcher object, which moves its
        # weights to the offload device even when another strong reference
        # (the executor's cached node outputs) keeps the Python wrapper alive.
        try:
            _tracked = list(getattr(mm, "current_loaded_models", None) or [])
        except Exception:  # noqa: BLE001
            _tracked = []
        _detached = 0
        for _lm in _tracked:
            # current_loaded_models holds LoadedModel wrappers; the
            # ModelPatcher is on .model (fall back to the entry itself).
            _patcher = getattr(_lm, "model", _lm)
            try:
                _detach = getattr(_patcher, "detach", None)
                if callable(_detach):
                    try:
                        _detach(unpatch_all=True)
                    except TypeError:
                        _detach()  # older signature: no kwargs
                    _detached += 1
                    continue
            except Exception:  # noqa: BLE001
                pass
            # Fallback: move the underlying nn.Module weights to CPU.
            try:
                _inner = getattr(_patcher, "model", None)
                if _inner is not None and hasattr(_inner, "to"):
                    _inner.to("cpu")
                    _detached += 1
            except Exception:  # noqa: BLE001
                pass
        if _detached:
            steps_run.append(f"detach_patchers({_detached})")

    try:
        gc.collect()
        steps_run.append("gc.collect")
    except Exception as exc:  # noqa: BLE001
        steps_failed.append(f"gc.collect ({exc})")

    if mm is not None:
        try:
            mm.soft_empty_cache(force=True)
            steps_run.append("soft_empty_cache")
        except Exception as exc:  # noqa: BLE001
            steps_failed.append(f"soft_empty_cache ({exc})")

    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            steps_run.append("cuda.synchronize")
            torch.cuda.empty_cache()
            steps_run.append("cuda.empty_cache")
            torch.cuda.ipc_collect()
            steps_run.append("cuda.ipc_collect")
    except Exception as exc:  # noqa: BLE001
        steps_failed.append(f"cuda flush ({exc})")

    after = _vram_snapshot()
    free_mb_after = after["free_mb"]
    report = {
        "reason": reason,
        "steps_run": steps_run,
        "steps_failed": steps_failed,
        "before_alloc_mb": before["alloc_mb"],
        "after_alloc_mb": after["alloc_mb"],
        "before_reserved_mb": before["reserved_mb"],
        "after_reserved_mb": after["reserved_mb"],
        "free_gb_after": (
            free_mb_after / 1024.0 if free_mb_after == free_mb_after else float("nan")
        ),
        "total_gb": (
            after["total_mb"] / 1024.0
            if after["total_mb"] == after["total_mb"] else float("nan")
        ),
    }
    tag = f" ({reason})" if reason else ""
    log.info(
        "[VRAMLevers] free_pipeline_residue%s: ran=%s failed=%s | free=%.0f MB",
        tag, steps_run, steps_failed, after["free_mb"],
    )
    return report


def flush_comfy_models(*, reason: str = "") -> dict:
    """Full DynamicVRAM + pinned-RAM teardown through ComfyUI's own manager.

    Order matters (matches ``comfy/model_management.py``):
      1. ``mm.reset_cast_buffers()`` FIRST while models are still listed in
         ``mm.current_loaded_models`` -- bounces ``DIRTY_MMAPS``, clears
         ``CROSS_STEP_STATE`` and ``STREAM_*_CAST_BUFFERS``, and resets
         ``patches*`` ``HostBuffer`` allocations.
      2. ``mm.unload_all_models()`` -- pops each ``LoadedModel`` and calls
         ``partially_unload(1e32)`` + ``partially_unload_ram(1e32)``.
      3. ``mm.cleanup_ephemeral_models()`` (if available).
      4. ``gc.collect()``.
      5. ``mm.cleanup_models()`` and ``mm.cleanup_models_gc()`` (if available).
      6. ``mm.soft_empty_cache(force=True)`` and CUDA synchronize / empty / IPC collect.

    Uses ``except Exception`` (never ``BaseException``) so ComfyUI's
    ``InterruptProcessingException`` is never swallowed. Best-effort: never raises.
    """
    import gc

    steps_run: list = []
    steps_failed: list = []
    before = _vram_snapshot()

    mm = None
    try:
        import comfy.model_management as mm  # type: ignore
    except Exception as exc:  # noqa: BLE001
        steps_failed.append(f"import comfy.model_management ({exc})")
        mm = None

    if mm is not None:
        for name in ("reset_cast_buffers", "unload_all_models", "cleanup_ephemeral_models"):
            fn = getattr(mm, name, None)
            if not callable(fn):
                continue
            try:
                fn()
                steps_run.append(name)
            except Exception as exc:  # noqa: BLE001
                steps_failed.append(f"{name} ({exc})")

    try:
        gc.collect()
        steps_run.append("gc.collect")
    except Exception as exc:  # noqa: BLE001
        steps_failed.append(f"gc.collect ({exc})")

    if mm is not None:
        for name in ("cleanup_models", "cleanup_models_gc"):
            fn = getattr(mm, name, None)
            if not callable(fn):
                continue
            try:
                fn()
                steps_run.append(name)
            except Exception as exc:  # noqa: BLE001
                steps_failed.append(f"{name} ({exc})")
        try:
            mm.soft_empty_cache(force=True)
            steps_run.append("soft_empty_cache")
        except Exception as exc:  # noqa: BLE001
            steps_failed.append(f"soft_empty_cache ({exc})")

    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            steps_run.append("cuda.synchronize")
            torch.cuda.empty_cache()
            steps_run.append("cuda.empty_cache")
            torch.cuda.ipc_collect()
            steps_run.append("cuda.ipc_collect")
    except Exception as exc:  # noqa: BLE001
        steps_failed.append(f"cuda flush ({exc})")

    after = _vram_snapshot()
    free_mb_after = after["free_mb"]
    report = {
        "reason": reason,
        "steps_run": steps_run,
        "steps_failed": steps_failed,
        "before_alloc_mb": before["alloc_mb"],
        "after_alloc_mb": after["alloc_mb"],
        "before_reserved_mb": before["reserved_mb"],
        "after_reserved_mb": after["reserved_mb"],
        "free_gb_after": (
            free_mb_after / 1024.0 if free_mb_after == free_mb_after else float("nan")
        ),
        "total_gb": (
            after["total_mb"] / 1024.0
            if after["total_mb"] == after["total_mb"] else float("nan")
        ),
    }
    tag = f" ({reason})" if reason else ""
    log.info(
        "[VRAMLevers] flush_comfy_models%s: ran=%s failed=%s | free=%.0f MB",
        tag, steps_run, steps_failed, after["free_mb"],
    )
    return report


__all__ = ["free_pipeline_residue", "flush_comfy_models"]
