"""Pictures that move by a plain zoom: nothing invented, no model, no frozen ending."""
from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from dmm import contracts, globe, paths, record
from dmm._video import render
from dmm.still_zoom import write_zoom

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not found")
SATELLITE = contracts.SATELLITE_LABEL + ", 2026-12-21"


@pytest.fixture()
def state(tmp_path):
    paths.set_state_dir_for_tests(tmp_path / "state")
    yield tmp_path
    paths.set_state_dir_for_tests(None)


def _picture(path):
    """A dark picture with one bright square in the middle."""
    img = Image.new("RGB", (832, 480), (20, 30, 60))
    img.paste((240, 200, 90), (366, 190, 466, 290))
    img.save(path)
    return path


def _shot(shot_id, kind, label, motion):
    still = _picture(paths.sub_dir("stills") / (shot_id + ".jpg"))
    return {"shot_id": shot_id, "role": "wide", "source_kind": kind, "still_path": paths.to_rel(still),
            "label": label, "camera": {}, "prompt": "", "frames": 97, "motion": motion}


def test_zoom_moves_every_frame_and_keeps_the_picture(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(globe, "_write_clip", lambda frames, *a: seen.extend(np.asarray(f, int) for f in frames) or len(seen))
    still = _picture(tmp_path / "s.png")
    assert write_zoom(still, tmp_path / "o.mp4", (416, 240), 50, 25.0) == 50
    bright = [int((f[..., 0] > 130).sum()) for f in seen]
    assert bright == sorted(bright) and bright[-1] > bright[0] * 1.08
    assert all(np.abs(a - b).max() > 0 for a, b in zip(seen, seen[1:]))
    assert {f.shape for f in seen} == {(240, 416, 3)}
    assert max(f.max() for f in seen) <= 255 and all(tuple(f[2, 2]) == tuple(seen[0][2, 2]) for f in seen)


@needs_ffmpeg
def test_zoom_shots_need_no_model_and_keep_their_place(state, monkeypatch):
    tier = contracts.TIER_8GB_LITE
    zoomed = _shot("s02", contracts.SRC_SATELLITE, SATELLITE, contracts.MOVE_ZOOM)

    def refuse(*_a, **_k):
        raise AssertionError("a zoomed still must not touch the video model")

    for name in ("_require_weights", "_make_lane", "evict_other_heavy_models"):
        monkeypatch.setattr(render, name, refuse)
    [clip] = render.render_shots([zoomed], tier, seed=1)
    assert (clip["frames"], clip["source_kind"], clip["label"]) == (97, contracts.SRC_SATELLITE, SATELLITE)

    asked = []

    def model(plan, _tier, _seed, _tick, _size):
        asked.extend(p[0] for p in plan)
        return {p[0]: {"shot_id": p[1]["shot_id"]} for p in plan}

    monkeypatch.setattr(render, "_require_weights", lambda _tier: {})
    monkeypatch.setattr(render, "_render_with_model", model)
    camera = [_shot(s, contracts.SRC_CAMERA, contracts.CAMERA_LABEL, contracts.MOVE_MODEL) for s in ("s01", "s03")]
    clips = render.render_shots([camera[0], zoomed, camera[1]], tier, seed=1)
    assert [c["shot_id"] for c in clips] == ["s01", "s02", "s03"] and asked == [0, 2]


def test_one_clock_from_the_opener_to_the_last_shot(state, monkeypatch):
    from dmm import hud
    from dmm.nodes import assemble

    seen, bundle = [], {"run_id": "", "location": {}, "lanes": {}, "credits": [], "created_at": 1797979273.0}
    monkeypatch.setattr("dmm.assemble.mux._video_size", lambda _p: (416, 240))
    monkeypatch.setattr(globe, "render_opener", lambda _loc, now, *_a: (seen.append(now), ({"shot_id": "opener"}, []))[1])
    monkeypatch.setattr(hud, "data_lines", lambda _b, now: (seen.append(now), ("", ""))[1])
    assemble._with_map_clips([{"mp4_path": "x.mp4"}], {}, bundle, True, False)
    hud.burn_overlays([], bundle=bundle)
    assert seen == [1797979273.0] * 2


@needs_ffmpeg
def test_a_place_without_a_map_never_ends_on_a_frozen_picture(state, monkeypatch):
    from dmm.assemble.mux import plan_timeline, probe_duration
    from dmm.nodes.assemble import _with_map_clips

    monkeypatch.setattr(globe, "render_flyover", lambda *a, **k: None)
    run_id = "20261222-120000-at-sea"
    shots = [_shot("s01", contracts.SRC_SYNTHETIC, contracts.SYNTHETIC_LABEL, contracts.MOVE_ZOOM),
             _shot("s02", contracts.SRC_SATELLITE, SATELLITE, contracts.MOVE_ZOOM)]
    record.write_stage(run_id, "scenes", {"shots": shots})
    src = paths.sub_dir("clips") / "s01.mp4"
    subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=gray:s=416x240:r=25:d=2", "-pix_fmt", "yuv420p", str(src)], check=True)
    clip = {"shot_id": "s01", "mp4_path": paths.to_rel(src), "frames": 50, "fps": 25.0,
            "source_kind": contracts.SRC_SYNTHETIC, "label": contracts.SYNTHETIC_LABEL}
    bundle = {"run_id": run_id, "location": {}, "lanes": {}, "credits": []}
    clips, _bundle = _with_map_clips([clip], {"seconds": 27.0}, bundle, False, True)
    assert [c["shot_id"] for c in clips] == ["s01", "closing1", "closing2", "closing3"]
    assert [c["label"] for c in clips[1:]] == [SATELLITE, contracts.SYNTHETIC_LABEL, SATELLITE]
    lengths = [probe_duration(paths.from_rel(c["mp4_path"]), "v:0") for c in clips]
    assert plan_timeline(lengths, 27.0, 25.0)["hold_s"] < 1 / 25.0  # only frame rounding


def test_soak_fails_a_report_that_ends_frozen(tmp_path, monkeypatch):
    from scripts import dmm_soak

    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "r.mp4").write_bytes(b"x")
    monkeypatch.setattr(dmm_soak, "_probe", lambda path, stream: 40.0)
    manifest = tmp_path / "output" / "r.json"
    manifest.write_text(json.dumps({"clips": [], "held_last_frame_s": 30.99}), encoding="utf-8")
    assert dmm_soak.check_report(tmp_path, "r.mp4") == ["the picture is frozen for the last 31.0 s"]
    manifest.write_text(json.dumps({"clips": [], "held_last_frame_s": 0.02}), encoding="utf-8")
    assert dmm_soak.check_report(tmp_path, "r.mp4") == []
