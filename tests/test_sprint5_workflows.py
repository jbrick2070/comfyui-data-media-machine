"""Sprint 5 acceptance: shipped workflows match the nodes, the whole graph runs
end to end (GPU stages faked), and every heavy stage logs time and VRAM."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from dmm import paths
from dmm.contracts import SRC_MAP, SRC_SYNTHETIC

REPO = Path(__file__).resolve().parent.parent
FFMPEG = shutil.which("ffmpeg")


def _builder():
    spec = importlib.util.spec_from_file_location("dmm_workflows", REPO / "scripts" / "dmm_workflows.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dmm_workflows"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_shipped_workflows_are_current():
    assert _builder().main(["--check"]) == 0


@pytest.mark.parametrize("kind", ["16gb", "24gb", "8gb_lite", "santa"])
def test_workflow_links_and_widgets_match_the_nodes(kind):
    b = _builder()
    pack = b.load_pack()
    wf = json.loads(b.target(kind).read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in wf["nodes"]}
    assert wf["extra"]["dmm_tier"] == ("16gb" if kind == "santa" else kind)
    for link_id, src, src_slot, dst, dst_slot, ltype in wf["links"]:
        src_cls = pack.NODE_CLASS_MAPPINGS[nodes[src]["type"]]
        assert src_cls.RETURN_TYPES[src_slot] == ltype
        dst_input = nodes[dst]["inputs"][dst_slot]
        assert dst_input["type"] == ltype and dst_input["link"] == link_id
    for node in wf["nodes"]:
        cls = pack.NODE_CLASS_MAPPINGS[node["type"]]
        values = list(node["widgets_values"])
        for name, spec, required in b._input_specs(cls):
            if b._is_widget(spec):
                value = values.pop(0)
                if isinstance(spec[0], list):
                    assert value in spec[0], (node["type"], name, value)
                if name in b.SEED_NAMES:
                    assert values.pop(0) in ("fixed", "randomize", "increment", "decrement")
            elif required:
                linked = [i for i in node["inputs"] if i["name"] == name]
                assert linked and linked[0]["link"] is not None, (node["type"], name)
        assert values == [], node["type"]
    text = json.dumps(wf)
    assert ":\\\\" not in text and "/home/" not in text and "/Users/" not in text


def test_the_santa_workflow_needs_nothing_but_the_voice():
    b = _builder()
    prompt = b.api_prompt(b.SANTA)
    scene, script, render = (prompt[n]["inputs"] for n in ("3", "4", "5"))
    assert prompt["1"]["inputs"]["place"] == "Helsinki, FI" and prompt["7"]["inputs"]["filename"] == "dmm_santa_report"
    assert scene["santa_mode"] == "today" and scene["ai_pictures"] is False
    assert script["llm_rewrite"] is False and render["video_model"] == b.FAST
    assert all(b.api_prompt(tier)["3"]["inputs"]["santa_mode"] == "off" for tier in b.TIERS)


def test_every_tier_renders_on_its_own_lane():
    b = _builder()
    for tier in b.TIERS:
        prompt = b.api_prompt(tier)
        assert prompt["5"]["inputs"]["tier"] == tier and prompt["5"]["inputs"]["video_model"] == "fast (no AI)"
    assert b.api_prompt("16gb", video_model="LTX-2.5")["5"]["inputs"]["video_model"] == "LTX-2.5"
    assert b.api_prompt("8gb_lite")["4"]["inputs"]["llm_rewrite"] is False


def test_stage_log_records_each_stage(state_dir):
    from dmm import stagelog
    from dmm.record import new_run_id

    run = new_run_id("Test Place")
    with stagelog.stage("voice", run):
        pass
    with pytest.raises(RuntimeError), stagelog.stage("render_16gb", run):
        raise RuntimeError("out of memory")
    log = stagelog.read(run)
    assert [s["stage"] for s in log] == ["voice", "render_16gb"]
    assert [s["ok"] for s in log] == [True, False]
    assert all("peak_vram_gib" in s and s["seconds"] >= 0 for s in log)


# ---------------- whole graph, GPU stages faked ----------------
def _node_classes() -> dict:
    import importlib

    table = {}
    src = (REPO / "__init__.py").read_text(encoding="utf-8")
    ns: dict = {}
    start = src.index("_NODE_MODULES")
    end = src.index("}\n", start) + 2
    exec(compile("from __future__ import annotations\n" + src[start:end], "nodes", "exec"), ns)  # noqa: S102 - our own table
    for node_id, (module_path, class_name, _display) in ns["_NODE_MODULES"].items():
        table[node_id] = getattr(importlib.import_module(module_path.lstrip(".")), class_name)
    return table


def _execute(prompt: dict) -> dict:
    classes = _node_classes()
    done: dict = {}

    def run(node_id):
        if node_id in done:
            return done[node_id]
        spec = prompt[node_id]
        kwargs = {}
        for name, value in spec["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                kwargs[name] = run(value[0])[value[1]]
            else:
                kwargs[name] = value
        cls = classes[spec["class_type"]]
        out = getattr(cls(), cls.FUNCTION)(**kwargs)
        done[node_id] = out["result"] if isinstance(out, dict) else out
        return done[node_id]

    for node_id in prompt:
        run(node_id)
    return done


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("place", ["London, GB", "0, -160"])
def test_whole_graph(place, replay, state_dir, monkeypatch):
    import subprocess

    from dmm import stagelog
    from dmm._video import render as render_mod
    from dmm.acceptance import manifest_problems
    from dmm.assemble.mux import probe_duration

    def fake_render(shots, tier, seed, progress=None, video_model="auto"):
        clips = []
        for i, shot in enumerate(shots):
            out = paths.sub_dir("clips") / f"{i:02d}.mp4"
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-loop", "1", "-i",
                            str(paths.from_rel(shot["still_path"])), "-t", "2", "-r", "24",
                            "-vf", "scale=832:480", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
                           check=True)
            clips.append({"shot_id": shot["shot_id"], "mp4_path": paths.to_rel(out), "frames": 48,
                          "fps": 24.0, "source_kind": shot["source_kind"], "label": shot.get("label", ""),
                          "seconds_to_render": 0.0, "peak_vram_gib": 0.0})
        return clips

    def fake_speak(text, voice, speed):
        import numpy as np

        from dmm.voice.wav import write_float_wav

        assert text.strip()
        seconds = 3.0
        out = paths.sub_dir("voice") / "narration.wav"
        t = np.linspace(0, seconds, int(24000 * seconds), endpoint=False)
        write_float_wav(out, (0.1 * np.sin(2 * np.pi * 200 * t)).astype("float32"), 24000)
        return {"wav_path": paths.to_rel(out), "seconds": seconds, "sample_rate": 24000}

    monkeypatch.setattr(render_mod, "render_shots", fake_render)
    import dmm.voice as voice_pkg

    monkeypatch.setattr(voice_pkg, "speak", fake_speak)

    from dmm import globe

    monkeypatch.setattr(globe, "OPENER_S", 3.6)     # the same path, fewer pictures to draw

    prompt = _builder().api_prompt("16gb", place)
    prompt["3"]["inputs"].update(use_cameras=False, use_satellite=False)  # no camera fixtures here
    prompt["4"]["inputs"]["llm_rewrite"] = False                          # no Qwen in CI
    done = _execute(prompt)

    rel = done["7"][0]
    final = paths.output_dir() / rel
    assert final.is_file()
    v, a = probe_duration(final, "v:0"), probe_duration(final, "a:0")
    assert abs(v - a) <= 1 / 24 + 1e-3
    manifest = json.loads(final.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest_problems(manifest) == []
    kinds = [c["source_kind"] for c in manifest["clips"]]
    assert kinds[0] == SRC_MAP and manifest["clips"][0]["shot_id"] == "opener"
    assert kinds[1:] == [SRC_SYNTHETIC] * 3

    run_id = done["3"][1]["run_id"]
    stages = [s["stage"] for s in stagelog.read(run_id)]
    assert stages == ["script", "render_16gb", "voice", "assemble"]


def _soak():
    path = Path(__file__).resolve().parents[1] / "scripts" / "dmm_soak.py"
    spec = importlib.util.spec_from_file_location("dmm_soak_for_test", path)
    soak = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(soak)
    return soak


def test_soak_vram_sampler_can_be_stopped_and_joined():
    """Its stop flag was once named _stop, which hides a method join() calls before Python 3.13."""
    sampler = _soak().VramSampler()
    assert "_stop" not in vars(sampler)
    sampler.exe = None
    sampler.start()
    sampler.stop()
    sampler.join(timeout=5)
    assert not sampler.is_alive()


def test_soak_keeps_its_results_when_comfyui_goes_away(tmp_path, capsys):
    import socket

    with socket.socket() as s:            # a port nobody listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = tmp_path / "r.json"
    assert _soak().main(["--comfy-root", str(tmp_path), "--port", str(port), "--out", str(out)]) == 1
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [r["kind"] for r in rows] == ["camera", "no_camera", "at_sea"]
    assert all("no answer from ComfyUI" in r["error"] for r in rows)
