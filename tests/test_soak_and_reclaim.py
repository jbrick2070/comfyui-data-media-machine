"""Tests for DynamicVRAM/RAM flush, stage card-peak telemetry, and soak polling."""
from __future__ import annotations

import importlib.util
import sys
import types
import urllib.error
from pathlib import Path

import pytest

from dmm import contracts, paths, stagelog
from dmm._video import render, vram_levers, weights
from dmm.record import new_run_id

REPO = Path(__file__).resolve().parent.parent


def _load_soak():
    spec = importlib.util.spec_from_file_location("dmm_soak", REPO / "scripts" / "dmm_soak.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dmm_soak"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_flush_comfy_models_runs_in_required_order(monkeypatch):
    calls = []
    fake_mm = types.SimpleNamespace(
        reset_cast_buffers=lambda: calls.append("reset_cast_buffers"),
        unload_all_models=lambda: calls.append("unload_all_models"),
        cleanup_ephemeral_models=lambda: calls.append("cleanup_ephemeral_models"),
        cleanup_models=lambda: calls.append("cleanup_models"),
        cleanup_models_gc=lambda: calls.append("cleanup_models_gc"),
        soft_empty_cache=lambda force=False: calls.append(("soft_empty_cache", force)),
    )
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = fake_mm
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)
    # A stand-in torch without a GPU: the check machines on GitHub have no torch.
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    rep = vram_levers.flush_comfy_models(reason="unit test")
    assert rep["reason"] == "unit test"
    assert calls[:6] == [
        "reset_cast_buffers",
        "unload_all_models",
        "cleanup_ephemeral_models",
        "cleanup_models",
        "cleanup_models_gc",
        ("soft_empty_cache", True),
    ]
    assert "reset_cast_buffers" in rep["steps_run"]
    assert "unload_all_models" in rep["steps_run"]
    assert rep["steps_failed"] == []


def test_flush_comfy_models_is_safe_without_comfy(monkeypatch):
    monkeypatch.setitem(sys.modules, "comfy", None)
    monkeypatch.setitem(sys.modules, "comfy.model_management", None)
    rep = vram_levers.flush_comfy_models(reason="absent")
    assert "gc.collect" in rep["steps_run"]


class _OrderLane:
    render_canvas = (832, 480)
    target_fps = 25

    def __init__(self, contract, tmp, events, *, boom=False, raw_peak_mb=None):
        self.frame_contract = contract
        self.tmp = tmp
        self.events = events
        self.boom = boom
        self.raw_peak_mb = raw_peak_mb

    def assert_usable(self, host_caps, profile, request_template=None):
        return "order"

    def prepare(self, host_caps, profile, session_ctx):
        return {"patchers": []}

    def begin_encoder_scope(self):
        return 1

    def end_encoder_scope(self, token):
        self.events.append(("end_scope", token))

    def render_clip(self, request, prepared):
        if self.boom:
            raise RuntimeError("boom")
        out = self.tmp / "clip.mp4"
        out.write_bytes(b"mp4")
        raw = {"out_path": str(out), "frame_count": 97}
        if self.raw_peak_mb is not None:
            raw["vram_peak_mb"] = self.raw_peak_mb
        return raw

    def teardown(self, prepared):
        self.events.append(("teardown",))


@pytest.mark.parametrize("boom", [False, True])
def test_render_shots_flushes_after_scope_and_teardown(tmp_path, monkeypatch, boom):
    paths.set_state_dir_for_tests(tmp_path / "state")
    weights.set_models_root_for_tests(tmp_path / "models")
    try:
        still = paths.sub_dir("stills") / "s01.png"
        still.write_bytes(b"png")
        events = []
        lane = _OrderLane(render.lane_class(contracts.TIER_16GB).frame_contract, tmp_path, events,
                          boom=boom, raw_peak_mb=15872.0)
        monkeypatch.setattr(render, "_require_weights", lambda t: {})
        monkeypatch.setattr(render, "_make_lane", lambda t: lane)
        monkeypatch.setattr(render, "evict_other_heavy_models", lambda reason="": {})
        monkeypatch.setattr(vram_levers, "flush_comfy_models",
                            lambda reason="": events.append(("flush", reason)) or {})
        shot = {"shot_id": "s01", "role": "wide", "source_kind": "synthetic",
                "still_path": paths.to_rel(still), "label": "Drawn", "camera": {},
                "prompt": "motion", "frames": 97}
        if boom:
            with pytest.raises(RuntimeError, match="boom"):
                render.render_shots([shot], contracts.TIER_16GB, seed=0)
        else:
            clips = render.render_shots([shot], contracts.TIER_16GB, seed=0)
            assert clips[0]["peak_vram_gib"] == 15.5
        assert [e[0] for e in events] == ["end_scope", "teardown", "flush"]
    finally:
        paths.set_state_dir_for_tests(None)
        weights.set_models_root_for_tests(None)


def test_soak_run_one_retries_transient_timeout(monkeypatch):
    soak = _load_soak()
    calls = {"hist": 0}

    def fake_call(port, path, body=None, timeout=60):
        if path == "/prompt":
            return {"prompt_id": "abc12345"}
        calls["hist"] += 1
        if calls["hist"] == 1:
            raise TimeoutError("timed out")
        return {"abc12345": {"status": {"status_str": "success", "completed": True},
                             "outputs": {"7": {"text": ["dmm_report_16gb.mp4"]}}}}

    monkeypatch.setattr(soak, "_call", fake_call)
    monkeypatch.setattr(soak.time, "sleep", lambda _s: None)
    res = soak.run_one(8188, {"7": {}}, timeout_s=30)
    assert res == {"ok": True, "report": "dmm_report_16gb.mp4"}
    assert calls["hist"] == 2


def test_soak_run_one_interrupts_on_deadline(monkeypatch):
    soak = _load_soak()
    posted = []

    def fake_call(port, path, body=None, timeout=60):
        if path == "/prompt":
            return {"prompt_id": "deadbeef"}
        if path == "/interrupt":
            posted.append(body)
            return {}
        if path == "/queue":
            return {"queue_running": [] if posted else [[0, "deadbeef"]]}
        return {}

    clock = iter([0.0, 1.0, 99.0])
    monkeypatch.setattr(soak, "_call", fake_call)
    monkeypatch.setattr(soak.time, "time", lambda: next(clock, 100.0))
    monkeypatch.setattr(soak.time, "sleep", lambda _s: None)
    res = soak.run_one(8188, {"7": {}}, timeout_s=5)
    assert res == {"ok": False, "error": "timed out after 5 s"}
    assert posted == [{"prompt_id": "deadbeef"}]


def _soak_with(monkeypatch, fake_call):
    """The soak module on a clock that only its own sleeps move."""
    soak = _load_soak()
    clock = {"t": 1000.0}
    monkeypatch.setattr(soak, "_call", fake_call)
    monkeypatch.setattr(soak.time, "time", lambda: clock["t"])
    monkeypatch.setattr(soak.time, "sleep", lambda s: clock.update(t=clock["t"] + s))
    return soak, clock


def test_soak_gives_up_soon_after_comfyui_is_gone(monkeypatch):
    def fake_call(port, path, body=None, timeout=60):
        if path == "/prompt":
            return {"prompt_id": "abc12345"}
        raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))

    soak, clock = _soak_with(monkeypatch, fake_call)
    with pytest.raises(OSError):
        soak.run_one(8188, {"7": {}}, timeout_s=1800)
    assert clock["t"] - 1000.0 <= soak.DOWN_LIMIT_S + 2


def test_soak_keeps_waiting_while_comfyui_is_only_slow(monkeypatch):
    calls = {"hist": 0}

    def fake_call(port, path, body=None, timeout=60):
        if path == "/prompt":
            return {"prompt_id": "abc12345"}
        calls["hist"] += 1
        if calls["hist"] <= 100:
            raise TimeoutError("timed out")
        return {"abc12345": {"status": {"completed": True}, "outputs": {"7": {"text": ["r.mp4"]}}}}

    soak, clock = _soak_with(monkeypatch, fake_call)
    assert soak.run_one(8188, {"7": {}}, timeout_s=1800) == {"ok": True, "report": "r.mp4"}
    assert clock["t"] - 1000.0 > soak.DOWN_LIMIT_S


@pytest.mark.parametrize("still_queued", [True, False])
def test_soak_after_a_dropped_connection(monkeypatch, still_queued):
    calls = {"hist": 0}

    def fake_call(port, path, body=None, timeout=60):
        if path == "/prompt":
            return {"prompt_id": "abc12345"}
        if path == "/queue":
            return {"queue_running": [[1, "abc12345", {}, {}, []]] if still_queued else [], "queue_pending": []}
        calls["hist"] += 1
        if calls["hist"] == 1:
            raise ConnectionResetError("reset")
        if still_queued and calls["hist"] > 3:
            return {"abc12345": {"status": {"completed": True}, "outputs": {"7": {"text": ["r.mp4"]}}}}
        return {}

    soak, _clock = _soak_with(monkeypatch, fake_call)
    res = soak.run_one(8188, {"7": {}}, timeout_s=1800)
    if still_queued:
        assert res == {"ok": True, "report": "r.mp4"}
    else:
        assert res == {"ok": False, "error": "ComfyUI restarted and lost this run"}


def test_stagelog_records_card_peak_key_without_cuda(state_dir, monkeypatch):
    monkeypatch.setattr(stagelog, "_cuda", lambda: None)
    run = new_run_id("Stage Telemetry")
    with stagelog.stage("voice", run):
        pass
    entry = stagelog.read(run)[0]
    assert entry["stage"] == "voice"
    assert "card_peak_vram_gib" in entry
    assert entry["card_peak_vram_gib"] is None
