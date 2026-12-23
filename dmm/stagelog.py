"""Per-stage timing and VRAM log for a run.

Each heavy stage (script, voice, render, assemble) is wrapped in ``stage()``.
It records wall time and, when torch with CUDA is already loaded by ComfyUI,
the peak VRAM the stage reached and what was still allocated after it.  Lines
go to ``runs/<id>/stages.json`` in the state dir and to the log, so a soak run
on a 16 GB card shows which stage came closest to the limit.

Torch is never imported here: if ComfyUI has not loaded it, VRAM is recorded
as None.
"""
from __future__ import annotations

import contextlib
import json
import logging
import sys
import time

_LOG = logging.getLogger("dmm.stages")
_CURRENT = {"run_id": ""}


def set_current_run(run_id: str) -> None:
    """Gather calls this so stages without a bundle (Render, Voice) still log."""
    _CURRENT["run_id"] = run_id or ""


def current_run() -> str:
    return _CURRENT["run_id"]


def _cuda():
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            return torch.cuda
    except Exception:  # noqa: BLE001 - a broken CUDA probe must not stop a run
        return None
    return None


def _gib(n) -> float:
    return round(float(n) / 2**30, 3)


def read(run_id: str) -> list:
    from .record import run_dir

    target = run_dir(run_id) / "stages.json"
    if not target.is_file():
        return []
    with open(target, encoding="utf-8") as fh:
        return list(json.load(fh).get("stages", []))


def _append(run_id: str, entry: dict) -> None:
    from .record import run_dir, write_stage

    run_dir(run_id)
    write_stage(run_id, "stages", {"stages": read(run_id) + [entry]})


@contextlib.contextmanager
def stage(name: str, run_id: str = ""):
    """Time a stage and record its VRAM peak; never raises from the logging."""
    run_id = run_id or current_run()
    cuda = _cuda()
    probe = None
    if cuda is not None:
        with contextlib.suppress(Exception):
            cuda.reset_peak_memory_stats()
        try:
            from ._video.motion_common import VramPeakProbe

            probe = VramPeakProbe(interval_s=0.5).start()
        except Exception:  # noqa: BLE001 - telemetry only
            probe = None
    started = time.perf_counter()
    ok = False
    try:
        yield
        ok = True
    finally:
        card_peak_mb = None
        if probe is not None:
            with contextlib.suppress(Exception):
                card_peak_mb = probe.stop()
        entry = {"stage": name, "seconds": round(time.perf_counter() - started, 3),
                 "ok": ok, "peak_vram_gib": None, "after_vram_gib": None,
                 "card_peak_vram_gib": (round(float(card_peak_mb) / 1024.0, 3)
                                        if card_peak_mb is not None else None)}
        if cuda is not None:
            with contextlib.suppress(Exception):
                entry["peak_vram_gib"] = _gib(cuda.max_memory_allocated())
                entry["after_vram_gib"] = _gib(cuda.memory_allocated())
        _LOG.info("[DMM stage] %s %s in %.1f s, torch peak %s GiB, card peak %s GiB", name,
                  "done" if ok else "failed", entry["seconds"], entry["peak_vram_gib"],
                  entry["card_peak_vram_gib"])
        if run_id:
            try:
                _append(run_id, entry)
            except Exception as exc:  # noqa: BLE001 - logging must not mask the stage result
                _LOG.warning("[DMM stage] could not write stage log: %s", exc)
