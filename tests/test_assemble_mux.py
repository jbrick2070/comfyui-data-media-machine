"""The terminal mux with real (tiny) clips made by ffmpeg. Skipped without ffmpeg."""
from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest

from dmm import paths
from dmm.assemble import mux as mx

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe not installed")

FPS = 25


def _ff(*args):
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", *args], check=True)


def _dur(path, stream):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", stream, "-show_entries",
                          "stream=duration", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return float(json.loads(out)["streams"][0]["duration"])


@pytest.fixture
def state(tmp_path):
    paths.set_state_dir_for_tests(tmp_path / "state")
    yield tmp_path / "state"
    paths.set_state_dir_for_tests(None)


def _clip(state, name, seconds, size="160x120"):
    out = paths.sub_dir("clips") / (name + ".mp4")
    _ff("-f", "lavfi", "-i", "testsrc=size=%s:rate=%d:duration=%s" % (size, FPS, seconds),
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out))
    frames = int(round(seconds * FPS))
    return {"shot_id": name, "mp4_path": paths.to_rel(out), "frames": frames, "fps": float(FPS),
            "source_kind": "synthetic", "label": "No live view nearby, scene drawn from data",
            "seconds_to_render": 0.0, "peak_vram_gib": 0.0}


def _voice(state, seconds):
    out = paths.sub_dir("voice") / ("v_%s.wav" % seconds)
    _ff("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=24000:duration=%s" % seconds,
        "-ac", "1", "-c:a", "pcm_f32le", str(out))
    return {"wav_path": paths.to_rel(out), "seconds": float(seconds), "sample_rate": 24000}


@pytest.fixture
def recorded(monkeypatch):
    from dmm._shared import proc

    seen = []
    real = proc.run

    def spy(argv, **kw):
        seen.append(list(argv))
        return real(argv, **kw)

    monkeypatch.setattr(proc, "run", spy)
    return seen


def _assert_published(state, rel, recorded):
    final = paths.output_dir() / rel
    assert final.is_file() and not os.path.isabs(rel)
    v, a = _dur(final, "v:0"), _dur(final, "a:0")
    assert abs(v - a) <= 1.0 / FPS + 1e-6, (v, a)
    ffmpeg_calls = [c for c in recorded if "ffmpeg" in os.path.basename(c[0])]
    assert len(ffmpeg_calls) == 3  # concat, mix, mux: one terminal call each
    assert all("-shortest" not in c for c in ffmpeg_calls)
    manifest_path = final.with_suffix(".json")
    text = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(text)
    assert manifest["report"] == rel
    assert str(state) not in text and str(state.parent) not in text
    home = os.path.expanduser("~")
    assert home not in text
    for value in _strings(manifest):
        assert not os.path.isabs(value) and ":\\" not in value, value
    # nothing but the report and its manifest in output/
    assert sorted(p.name for p in paths.output_dir().iterdir()) == sorted([final.name, manifest_path.name])
    return v, a, manifest


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def test_voice_longer_than_clips_holds_last_frame(state, recorded):
    clips = [_clip(state, "s01", 1.0), _clip(state, "s02", 1.0, size="320x240")]
    rel = mx.mux_report(clips, _voice(state, 2.6), None, "report one")
    assert rel == "report_one.mp4"
    v, a, manifest = _assert_published(state, rel, recorded)
    assert abs(v - 2.6) <= 1.0 / FPS + 1e-6
    assert manifest["held_last_frame_s"] > 0.8
    assert manifest["frames"] == 65


def test_clips_longer_than_voice_pads_audio(state, recorded):
    clips = [_clip(state, "s01", 1.0), _clip(state, "s02", 1.0), _clip(state, "s03", 1.0)]
    music = _voice(state, 0.7)["wav_path"]  # any wav will do as a music bed
    rel = mx.mux_report(clips, _voice(state, 0.8), music, "report_two")
    v, a, manifest = _assert_published(state, rel, recorded)
    assert abs(v - (3.0 - 2 * mx.CROSSFADE_S)) <= 1.0 / FPS + 1e-6
    assert manifest["music"] is True and manifest["held_last_frame_s"] < 1.0 / FPS


def test_second_report_does_not_overwrite(state):
    clips = [_clip(state, "s01", 0.6)]
    voice = _voice(state, 0.5)
    assert mx.mux_report(clips, voice, None, "same") == "same.mp4"
    assert mx.mux_report(clips, voice, None, "same") == "same_0001.mp4"


def test_gate_refuses_more_than_one_frame():
    mx.check_av_match(2.00, 2.039, FPS)
    with pytest.raises(mx.AssembleError):
        mx.check_av_match(2.00, 2.05, FPS)
    with pytest.raises(mx.AssembleError):
        mx.check_av_match(-1.0, 2.0, FPS)


def test_plan_timeline():
    plan = mx.plan_timeline([1.0, 1.0], 3.01, 25.0)
    assert plan["frames"] == 76 and abs(plan["hold_s"] - (76 / 25 - 1.75)) < 1e-9
    plan = mx.plan_timeline([2.0], 1.0, 25.0)
    assert plan["frames"] == 50 and plan["hold_s"] == 0.0 and plan["crossfade_s"] == 0.0


def test_commands_never_use_shortest(tmp_path):
    from pathlib import Path

    plan = mx.plan_timeline([1.0, 1.0], 2.0, 25.0)
    from fractions import Fraction

    cmds = [
        mx.video_command("ffmpeg", [Path("a.mp4"), Path("b.mp4")], [1.0, 1.0], plan, Fraction(25), (160, 120),
                         tmp_path / "v.mp4"),
        mx.audio_command("ffmpeg", Path("v.wav"), Path("m.wav"), plan["target_s"], tmp_path / "a.wav"),
        mx.mux_command("ffmpeg", Path("v.mp4"), Path("a.wav"), tmp_path / "o.mp4"),
    ]
    assert all("-shortest" not in c for c in cmds)
    assert "tpad=stop_mode=clone" in cmds[0][cmds[0].index("-filter_complex") + 1]


def test_missing_inputs_refused(state):
    with pytest.raises(mx.AssembleError):
        mx.mux_report([], {"wav_path": "x.wav", "seconds": 1.0, "sample_rate": 24000}, None, "x")
