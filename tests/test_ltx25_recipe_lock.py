"""The LTX 2.5 recipe is locked. These tests catch drift.

Ported from ComfyUI-OldTimeRadio tests/test_ltx25_recipe_matches_lab_golden.py
and tests/test_ltx25_video_lane.py (OTR commit b6d2726). The lab's executable
recipe files live outside this repo, so the tests that read them skip cleanly
when the files are absent. Everything else checks our constants against a
frozen snapshot and checks that the graph the lane really builds carries them.

Offline, no GPU, no torch: building the graph is pure Python.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from dmm._video import eng_ltx25
from dmm._video import ltx25_recipe as R
from dmm._video import wrapper_bridge as wb
from dmm._video.wrapper_bridge import Wire

#: The lab's executable recipes (OTR's lab checkout). Skipped when absent.
LAB = Path("C:/Users/jeffr/Documents/ComfyUI/vram-recipe-lab/recipes")
GOLDEN = LAB / "ltx_2_5_golden_i2v_foley.json"
TWO_STAGE = LAB / "ltx_2_5_two_stage.json"

#: THE LOCK. A change here is a recipe change, which the recipe module says is
#: a finding to report, not a knob to turn.
LOCKED = {
    "LTX25_VIDEO_VAE": "ltx-2.5-video-vae-bf16.safetensors",
    "LTX25_AUDIO_VAE": "ltx-2.5-audio-vae-bf16.safetensors",
    "LTX25_UPSCALER_MODEL": "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
    "LTX25_CANVAS_W": 832,
    "LTX25_CANVAS_H": 480,
    "LTX25_RENDER_CANVAS_W": 1664,
    "LTX25_RENDER_CANVAS_H": 960,
    "LTX25_FRAMES": 97,
    "LTX25_FPS": 25,
    "LTX25_SAMPLER": "euler_ancestral_cfg_pp",
    "LTX25_STEPS": 8,
    "LTX25_CFG_VIDEO": 1.0,
    "LTX25_CFG_AUDIO": 1.0,
    "LTX25_CFG_MODALITY": 1.0,
    "LTX25_NEGATIVE_PROMPT": "",
    "LTX25_STAGE2_DECODE_TILE_SIZE": 512,
    "LTX25_STAGE2_DECODE_OVERLAP": 64,
    "LTX25_STAGE2_DECODE_TEMPORAL_SIZE": 64,
    "LTX25_STAGE2_DECODE_TEMPORAL_OVERLAP": 16,
    "LTX25_STAGE2_DECODE_NEEDS_MB": 8300,
    "LTX25_REFINE_SIGMAS": "0.85, 0.7250, 0.4219, 0.0",
    "LTX25_TWO_STAGE_RECIPE_ID": "ltx_2_5_two_stage",
    "LTX25_SINGLE_STAGE_RECIPE_ID": "ltx_2_5_single_stage",
    "LTX25_I2V_ANCHOR_STRENGTH": 1.0,
}


@pytest.fixture()
def eng():
    return eng_ltx25.Ltx25VideoEngine()


@pytest.fixture()
def graph(eng):
    """The real graph, built the way ``render_clip`` builds it."""
    return eng._build_graph(
        {"text_prompt": "a harbour crane swinging over the docks", "seed": 42},
        image_name="scene_still.png",
        length=R.LTX25_FRAMES,
        width=R.LTX25_CANVAS_W,
        height=R.LTX25_CANVAS_H)


def _load(path):
    if not path.is_file():
        pytest.skip("lab recipe not present at %s" % path)
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return doc, doc.get("prompt") or {}


def _node(graph, class_type):
    hits = [(k, v) for k, v in graph.items() if v.get("class_type") == class_type]
    assert len(hits) == 1, "%s appears %d times, expected exactly 1" % (class_type, len(hits))
    return hits[0]


# ---- the snapshot -------------------------------------------------------

@pytest.mark.parametrize("name,value", sorted(LOCKED.items()))
def test_locked_recipe_value_has_not_drifted(name, value):
    assert getattr(R, name) == value, "%s drifted: %r" % (name, getattr(R, name))


def test_the_recipe_module_still_states_the_lock():
    src = inspect.getsource(R)
    assert "Copied from ComfyUI-OldTimeRadio" in src.splitlines()[0]
    assert "locked" in src.lower()


def test_the_canvas_is_modulo_32_legal_on_both_axes():
    assert R.LTX25_CANVAS_W % 32 == 0
    assert R.LTX25_CANVAS_H % 32 == 0


def test_the_frame_count_satisfies_the_temporal_contract():
    assert (R.LTX25_FRAMES - 1) % 8 == 0


def test_frames_and_fps_give_a_388_second_shot():
    assert abs(R.LTX25_FRAMES / R.LTX25_FPS - 3.88) < 0.01


# ---- the locked values reach the graph ----------------------------------

def test_the_locked_sampling_values_reach_the_graph(graph):
    assert graph["guider"]["inputs"]["video_cfg"] == 1.0
    assert graph["guider"]["inputs"]["audio_cfg"] == 1.0
    assert graph["modality"]["inputs"]["modality_scale"] == 1.0
    assert graph["sched"]["inputs"]["steps"] == 8
    assert graph["ksel"]["inputs"]["sampler_name"] == "euler_ancestral_cfg_pp"
    assert graph["neg"]["inputs"]["text"] == ""
    assert graph["emptylatent"]["inputs"]["length"] == 97


def test_the_resize_node_gets_a_nested_dict_never_dotted_api_keys(graph):
    inputs = graph["resize"]["inputs"]
    assert inputs["resize_type"] == {"resize_type": "scale dimensions", "width": 832,
                                     "height": 480, "crop": "center"}
    assert not [k for k in inputs if "." in k]
    assert inputs["scale_method"] == "lanczos"


def test_the_anchor_is_img_to_video_inplace_at_full_strength(graph):
    assert graph["i2v"]["inputs"]["strength"] == R.LTX25_I2V_ANCHOR_STRENGTH == 1.0
    assert graph["i2v"]["inputs"]["bypass"] is False


def test_the_scheduler_latent_comes_from_the_anchor(graph):
    assert graph["sched"]["inputs"]["latent"].src == "i2v"


def test_the_audio_latent_is_computed_then_dropped(graph, eng):
    assert graph["emptyaudio"]["inputs"]["audio_vae"].src == "audiovae"
    assert graph["concat"]["inputs"]["audio_latent"].src == "emptyaudio"
    flat = {c for cands in eng._node_candidates().values() for c in cands}
    assert "LTXVAudioVAEDecode" not in flat
    assert graph["decode"]["inputs"]["samples"].src == "refine_separate"
    assert graph["decode"]["inputs"]["samples"].slot == 0
    consumers = [nid for nid, spec in graph.items()
                 for v in spec["inputs"].values()
                 if getattr(v, "src", None) == "refine_separate"
                 and getattr(v, "slot", None) == 1]
    assert not consumers


def test_the_decode_knobs_come_from_the_recipe(graph):
    dec = graph["decode"]["inputs"]
    assert (dec["tile_size"], dec["overlap"], dec["temporal_size"],
            dec["temporal_overlap"]) == (512, 64, 64, 16)


def test_the_hq_second_stage_is_wired_exactly(graph):
    assert graph["upscale_loader"]["inputs"]["model_name"] == R.LTX25_UPSCALER_MODEL
    assert graph["latent_upscale"]["inputs"]["samples"].src == "separate"
    assert graph["refine_i2v"]["inputs"]["latent"].src == "latent_upscale"
    assert graph["refine_i2v"]["inputs"]["strength"] == 1.0
    assert graph["refine_sigmas"]["inputs"] == {"sigmas": "0.85, 0.7250, 0.4219, 0.0"}
    rs = graph["refine_sampler"]["inputs"]
    assert (rs["noise"].src, rs["guider"].src, rs["sampler"].src,
            rs["sigmas"].src, rs["latent_image"].src) == (
        "noise", "guider", "ksel", "refine_sigmas", "refine_concat")


def test_the_video_vae_is_one_loader(graph):
    loaders = [nid for nid, spec in graph.items()
               if spec["inputs"].get("vae_name") == R.LTX25_VIDEO_VAE]
    assert loaders == ["videovae"]


def test_the_graph_is_acyclic_and_every_wire_resolves(graph):
    order = wb._topo_order(graph)
    assert len(order) == len(graph)
    assert (order.index("sampler") < order.index("separate")
            < order.index("latent_upscale") < order.index("refine_sampler")
            < order.index("decode"))


def test_every_logical_node_has_a_class_candidate(graph, eng):
    cands = eng._node_candidates()
    assert not sorted(s["class"] for s in graph.values() if s["class"] not in cands)


def test_the_two_tiers_differ_only_in_the_dit(eng):
    wide = eng_ltx25.Ltx25Video24gbEngine()
    assert eng._dit_name() == eng_ltx25.LTX25_NATIVE_DIT_16GB
    assert wide._dit_name() == eng_ltx25.LTX25_NATIVE_DIT_WIDE
    assert eng._dit_name() != wide._dit_name()
    g16 = eng._build_graph({"text_prompt": "p", "seed": 1}, "s.png", 97, 832, 480)
    g24 = wide._build_graph({"text_prompt": "p", "seed": 1}, "s.png", 97, 832, 480)
    assert g16.keys() == g24.keys()
    diff = [k for k in g16 if repr(g16[k]) != repr(g24[k])]
    assert diff == ["unet"]


def test_render_path_stamps_native_equal_to_delivered():
    src = inspect.getsource(eng_ltx25.Ltx25VideoEngine.render_clip)
    assert '"native_frame_count": n,' in src


# ---- against the lab's own files (skip when absent) ----------------------

def test_canvas_and_length_match_the_lab_contract():
    doc, _ = _load(GOLDEN)
    c = doc["contract"]
    assert (c["width"], c["height"]) == (R.LTX25_CANVAS_W, R.LTX25_CANVAS_H)
    assert c["frames"] == R.LTX25_FRAMES
    assert int(c["fps"]) == R.LTX25_FPS


def test_sampling_matches_the_lab_golden():
    _doc, g = _load(GOLDEN)
    assert _node(g, "KSamplerSelect")[1]["inputs"]["sampler_name"] == R.LTX25_SAMPLER
    assert _node(g, "LTXVScheduler")[1]["inputs"]["steps"] == R.LTX25_STEPS
    guider = _node(g, "LTXVDualCFGGuider")[1]["inputs"]
    assert guider["video_cfg"] == R.LTX25_CFG_VIDEO
    assert guider["audio_cfg"] == R.LTX25_CFG_AUDIO


def test_stage_two_matches_the_lab_two_stage_recipe(eng):
    _doc, lab = _load(TWO_STAGE)
    prod = eng._build_graph({"text_prompt": "probe", "seed": 42}, "still.png", 97, 832, 480)
    ids = {"2": "videovae", "8": "ksel", "9": "noise", "10": "guider",
           "15": "preprocess", "32": "separate", "33": "decode",
           "100": "upscale_loader", "101": "latent_upscale", "102": "refine_i2v",
           "103": "refine_sigmas", "104": "refine_sampler", "105": "refine_concat",
           "106": "refine_separate"}
    stage = ("upscale_loader", "latent_upscale", "refine_i2v", "refine_sigmas",
             "refine_concat", "refine_sampler", "refine_separate", "decode")
    cands = eng._node_candidates()

    def norm(value, production):
        if production and isinstance(value, Wire):
            return [value.src, value.slot]
        if (not production and isinstance(value, list) and len(value) == 2
                and str(value[0]) in ids and isinstance(value[1], int)):
            return [ids[str(value[0])], value[1]]
        if isinstance(value, dict):
            return {k: norm(v, production) for k, v in sorted(value.items())}
        return value

    lab_by_name = {ids[k]: v for k, v in lab.items() if k in ids and ids[k] in stage}
    for name in stage:
        assert cands[prod[name]["class"]][0] == lab_by_name[name]["class_type"], name
        assert norm(dict(prod[name]["inputs"]), True) == norm(
            dict(lab_by_name[name]["inputs"]), False), name
