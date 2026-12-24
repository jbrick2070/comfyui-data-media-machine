"""The 8 GB camera lane: solid cars, and a background that stays the camera's own."""
from __future__ import annotations

import shutil

import pytest
from PIL import Image, ImageDraw

from dmm import contracts, paths
from dmm._video import eng_ltx_8gb as lane
from dmm._video import faithful, render


@pytest.fixture()
def graph():
    return lane.Ltx8gbEngine()._build_graph({"text_prompt": "A fixed camera."}, "still.png", {"seed": 7}, 97, 768, 448)


def test_the_still_guides_both_ends_and_the_last_one_only_lightly(graph):
    first, last = graph["img2vid"]["inputs"], graph["endguide"]["inputs"]
    assert first["image"] == last["image"] == ("loadimage", 0)
    assert (first["strength"], last["strength"], last["frame_idx"]) == (1.0, 0.3, -1)


def test_the_guide_is_sampled_with_and_cropped_before_the_decode(graph):
    assert graph["cond"]["inputs"]["positive"] == ("endguide", 0)
    assert graph["cond"]["inputs"]["negative"] == ("endguide", 1)
    assert graph["sample"]["inputs"]["latent_image"] == ("endguide", 2)
    assert graph["cropguide"]["inputs"]["latent"] == ("sample", 0)
    assert graph["decode"]["inputs"]["samples"] == ("cropguide", 2)


def test_every_node_in_the_graph_can_be_resolved(graph):
    assert {node["class"] for node in graph.values()} <= set(lane.Ltx8gbEngine()._node_candidates())


def test_the_prompt_keeps_the_scene_and_asks_for_solid_cars(graph):
    text = graph["pos"]["inputs"]["text"]
    assert text.startswith("A fixed camera. ") and lane.CAMERA_MOTION in text


def test_a_painting_gets_no_cars_and_no_realistic_footage():
    assert lane.Ltx8gbEngine()._compose_positive({"text_prompt": "The bell swings.", "camera": False}) == "The bell swings."


def test_zoomed_stills_are_the_size_of_the_camera_clips():
    assert render.CLIP_SIZE[contracts.TIER_8GB_LITE] == lane.Ltx8gbEngine.render_canvas == (768, 448)
    assert all(side % 32 == 0 for side in lane.Ltx8gbEngine.render_canvas)


# ---------------- a clip that leaves the camera's scene is not shown ----------------
class _Lane:
    render_canvas, target_fps, check_scene = (768, 448), 25, True
    frame_contract = lane.Ltx8gbEngine.frame_contract

    def __init__(self, folder):
        self.folder = folder

    def prepare(self, *_a):
        return {}

    def teardown(self, _prepared):
        pass

    def render_clip(self, request, _prepared):
        out = self.folder / "clip.mp4"
        out.write_bytes(b"model clip")
        return {"out_path": str(out), "frame_count": 97}


@pytest.fixture()
def camera_shot(tmp_path, monkeypatch):
    """Render one camera shot whose clip measures as given."""
    paths.set_state_dir_for_tests(tmp_path / "state")
    still = paths.sub_dir("stills") / "s01.jpg"
    Image.new("RGB", (832, 480), (90, 90, 90)).save(still)
    shot = {"shot_id": "s01", "source_kind": contracts.SRC_CAMERA, "still_path": paths.to_rel(still), "prompt": "",
            "label": contracts.CAMERA_LABEL, "motion": contracts.MOVE_MODEL, "frames": 97}

    def run(changed, moving):
        monkeypatch.setattr(render, "_require_weights", lambda _t: {})
        monkeypatch.setattr(render, "evict_other_heavy_models", lambda reason="": {})
        monkeypatch.setattr(render, "_make_lane", lambda _t: _Lane(tmp_path))
        monkeypatch.setattr(render, "_zoom_clip", lambda *a: {"shot_id": "s01", "mp4_path": "zoom", "label": a[1]["label"]})
        monkeypatch.setattr(faithful, "measure", lambda *_a: (changed, moving))
        return render.render_shots([shot], contracts.TIER_8GB_LITE, seed=1)[0]

    yield run
    paths.set_state_dir_for_tests(None)


def test_a_faithful_clip_is_used(camera_shot):
    assert paths.from_rel(camera_shot(0.05, 0.3)["mp4_path"]).read_bytes() == b"model clip"


@pytest.mark.parametrize("changed,moving", [(0.59, 0.84), (0.0, 0.003)])
def test_a_changed_scene_or_a_frozen_clip_becomes_a_zoom_of_the_real_picture(camera_shot, tmp_path, changed, moving):
    clip = camera_shot(changed, moving)
    assert clip["mp4_path"] == "zoom"
    assert not (tmp_path / "clip.mp4").exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not found")
def test_the_check_sees_a_new_skyline_and_a_frozen_clip(tmp_path):
    from dmm.globe import _write_clip

    street = Image.new("RGB", (768, 448), (20, 24, 40))
    ImageDraw.Draw(street).rectangle((0, 200, 768, 448), fill=(80, 80, 80))
    still = tmp_path / "still.png"
    street.save(still)

    def clip(car=True, towers=False):
        def frames():
            for i in range(60):
                img = street.copy()
                draw = ImageDraw.Draw(img)
                if car:
                    draw.rectangle((i * 12, 300, i * 12 + 90, 350), fill=(230, 230, 230))
                if towers and i > 20:
                    draw.rectangle((100, 10, 500, 190), fill=(150, 140, 90))
                yield img
        out = tmp_path / "clip.mp4"
        _write_clip(frames(), (768, 448), 25, 1, out)
        return faithful.verdict(*faithful.measure(out, still, (768, 448)))

    assert clip() == ""
    assert "changed" in clip(towers=True)
    assert clip(car=False) == "nothing moves"
