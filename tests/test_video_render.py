"""render_shots: the provision-named error, and Clip records from a fake lane.

Offline, no GPU, no torch: the real lanes are never constructed here.
"""
from __future__ import annotations

import os

import pytest

from dmm import contracts, paths
from dmm._video import render, weights
from dmm._video.errors import ModelFilesMissing


@pytest.fixture()
def state(tmp_path):
    paths.set_state_dir_for_tests(tmp_path / "state")
    weights.set_models_root_for_tests(tmp_path / "models")
    yield tmp_path
    paths.set_state_dir_for_tests(None)
    weights.set_models_root_for_tests(None)


def _still(name="s01.png"):
    p = paths.sub_dir("stills") / name
    p.write_bytes(b"\x89PNG placeholder")
    return paths.to_rel(p)


def _shot(shot_id, source_kind, label, frames=97):
    return {
        "shot_id": shot_id, "role": "wide", "source_kind": source_kind,
        "still_path": _still(shot_id + ".png"), "label": label, "camera": {},
        "prompt": "traffic moving through the junction", "frames": frames,
    }


@pytest.mark.parametrize("tier", contracts.TIERS)
def test_missing_weights_raise_an_error_that_names_the_file_and_the_script(state, tier, monkeypatch):
    def _no_lane(_tier):
        raise AssertionError("the lane must not be built when weights are missing")

    monkeypatch.setattr(render, "_make_lane", _no_lane)
    with pytest.raises(ModelFilesMissing) as info:
        render.render_shots([_shot("s01", "camera", "")], tier, seed=7)
    msg = str(info.value)
    assert "python scripts/dmm_provision.py" in msg
    for entry in weights.files_for(tier):
        assert entry.name in msg
    assert "never download" in msg


def test_a_truncated_file_is_reported_as_incomplete(state):
    tier = contracts.TIER_8GB_LITE
    for entry in weights.files_for(tier):
        d = state / "models" / entry.subfolder
        d.mkdir(parents=True, exist_ok=True)
        (d / entry.name).write_bytes(b"x" * 16)
    problems = weights.check_files(tier)
    assert {p[0] for p in problems} == {e.name for e in weights.files_for(tier)}
    assert all("truncated" in p[2] for p in problems)


def test_weights_table_is_complete():
    for tier in contracts.TIERS:
        files = weights.files_for(tier)
        assert files
        for e in files:
            assert e.size > 0 and e.repo and e.subfolder
            assert e.sha256 == weights.TO_PIN or (
                len(e.sha256) == 64 and all(c in "0123456789abcdef" for c in e.sha256))


class _FakeLane:
    render_canvas = (832, 480)
    target_fps = 25

    def __init__(self, contract, tmp):
        self.frame_contract = contract
        self.tmp = tmp
        self.requests = []
        self.prepared = self.torn_down = False

    def assert_usable(self, host_caps, profile, request_template=None):
        return "fake"

    def prepare(self, host_caps, profile, session_ctx):
        self.prepared = True
        return {"patchers": []}

    def render_clip(self, request, prepared):
        assert os.path.isfile(request["asset_refs"]["init_image"])
        self.requests.append(request)
        out = self.tmp / ("raw_%d.mp4" % len(self.requests))
        out.write_bytes(b"fake mp4")
        return {"out_path": str(out),
                "frame_count": request["timing"]["target_frame_count"]}

    def teardown(self, prepared):
        self.torn_down = True


def test_every_clip_carries_source_kind_and_label_from_its_shot(state, monkeypatch):
    tier = contracts.TIER_16GB
    lane = _FakeLane(render.lane_class(tier).frame_contract, state)
    evicted = []
    monkeypatch.setattr(render, "_require_weights", lambda t: {})
    monkeypatch.setattr(render, "_make_lane", lambda t: lane)
    monkeypatch.setattr(render, "evict_other_heavy_models",
                        lambda reason="": evicted.append(lane.prepared) or {})
    shots = [
        _shot("s01", "camera", ""),
        _shot("s02", "satellite", "Satellite view, 14:00 UTC"),
        _shot("s03", "synthetic", "Illustration", frames=0),
    ]
    seen = []
    clips = render.render_shots(shots, tier, seed=100,
                                progress=lambda done, total: seen.append((done, total)))
    assert evicted == [False], "eviction must run before the lane loads"
    assert lane.torn_down
    assert len(clips) == 3
    for shot, clip in zip(shots, clips):
        assert clip["shot_id"] == shot["shot_id"]
        assert clip["source_kind"] == shot["source_kind"]
        assert clip["label"] == shot["label"]
        assert clip["frames"] == 97 and clip["fps"] == 25.0
        assert not os.path.isabs(clip["mp4_path"])
        assert clip["mp4_path"].startswith("clips/")
        assert paths.from_rel(clip["mp4_path"]).is_file()
        assert clip["peak_vram_gib"] == 0.0
        assert clip["seconds_to_render"] >= 0.0
    assert [r["seed_bundle"]["request_seed"] for r in lane.requests] == [100, 101, 102]
    assert seen[-1] == (3, 3)


def test_an_illegal_frame_count_is_refused_before_anything_loads(state, monkeypatch):
    monkeypatch.setattr(render, "_require_weights",
                        lambda t: pytest.fail("weights checked before validation"))
    with pytest.raises(ValueError, match="96 frames"):
        render.render_shots([_shot("s01", "camera", "", frames=96)],
                            contracts.TIER_16GB, seed=1)


def test_the_lane_is_torn_down_when_a_shot_fails(state, monkeypatch):
    tier = contracts.TIER_8GB_LITE
    lane = _FakeLane(render.lane_class(tier).frame_contract, state)

    def _boom(request, prepared):
        raise RuntimeError("render failed")

    lane.render_clip = _boom
    monkeypatch.setattr(render, "_require_weights", lambda t: {})
    monkeypatch.setattr(render, "_make_lane", lambda t: lane)
    monkeypatch.setattr(render, "evict_other_heavy_models", lambda reason="": {})
    with pytest.raises(RuntimeError, match="render failed"):
        render.render_shots([_shot("s01", "camera", "", frames=33)], tier, seed=1)
    assert lane.torn_down
