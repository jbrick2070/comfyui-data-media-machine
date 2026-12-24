"""The video model picker on DMM Render: what each choice runs, and what the shot then says."""
from __future__ import annotations

import shutil

import pytest
from PIL import Image

from dmm import acceptance, contracts, paths
from dmm._video import render
from dmm.nodes.render import DMMRender

FAST, AUTO, LTX25, SMALL = contracts.VIDEO_MODELS


@pytest.fixture()
def camera_shot(tmp_path):
    paths.set_state_dir_for_tests(tmp_path / "state")
    still = paths.sub_dir("stills") / "s01.jpg"
    Image.new("RGB", (832, 480), (90, 90, 90)).save(still)
    yield {"shot_id": "s01", "source_kind": contracts.SRC_CAMERA, "still_path": paths.to_rel(still), "prompt": "x",
           "label": contracts.CAMERA_LABEL + " Main St, City, 09:00", "motion": contracts.MOVE_MODEL, "frames": 97}
    paths.set_state_dir_for_tests(None)


@pytest.mark.parametrize("tier,model,lane", [
    ("16gb", FAST, "16gb"), ("8gb_lite", FAST, "8gb_lite"),
    ("16gb", AUTO, "16gb"), ("24gb", AUTO, "24gb"), ("8gb_lite", AUTO, "8gb_lite"),
    ("16gb", LTX25, "16gb"), ("24gb", LTX25, "24gb"),
    ("16gb", SMALL, "8gb_lite"), ("24gb", SMALL, "8gb_lite"), ("8gb_lite", SMALL, "8gb_lite"),
])
def test_each_choice_runs_its_own_lane(tier, model, lane):
    assert render.lane_tier(tier, model) == lane


def test_choices_that_cannot_run_say_what_to_pick():
    with pytest.raises(ValueError, match="needs the 16gb or 24gb tier.*LTX-Video 2B"):
        render.lane_tier("8gb_lite", LTX25)
    with pytest.raises(ValueError, match="unknown video model"):
        render.lane_tier("16gb", "LTX-9")
    with pytest.raises(ValueError, match="unknown tier"):
        render.lane_tier("12gb", SMALL)


def test_the_small_model_is_asked_for_by_name_on_a_bigger_card(camera_shot, monkeypatch):
    asked = []
    monkeypatch.setattr(render, "_require_weights", asked.append)
    monkeypatch.setattr(render, "_render_with_model", lambda plan, tier, *_a: asked.append(tier) or {0: {"shot_id": "s01"}})
    DMMRender().execute([camera_shot], "16gb", 1, SMALL)
    assert asked == ["8gb_lite", "8gb_lite"]


def test_missing_files_name_the_tier_to_fetch(camera_shot, monkeypatch):
    from dmm._video import weights
    monkeypatch.setattr(weights, "check_files", lambda _t: [("a.safetensors", "vae", "missing")])
    with pytest.raises(weights.ModelFilesMissing, match=r"dmm_provision.py --comfy-root C:\\ComfyUI --tier 8gb_lite`"):
        render.render_shots([camera_shot], "16gb", 1, video_model=SMALL)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not found")
def test_a_zoomed_camera_shot_does_not_claim_generated_motion(camera_shot):
    [clip] = render.render_shots([dict(camera_shot, motion=contracts.MOVE_ZOOM)], "8gb_lite", 1)
    assert clip["label"] == "Live camera still, slow zoom: Main St, City, 09:00" and clip["frames"] == 97
    assert acceptance.clip_problems([dict(clip, label_burned=True)]) == []
