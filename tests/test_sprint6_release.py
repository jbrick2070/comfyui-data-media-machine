"""Sprint 6: the registry-safety checklist as tests, plus release hygiene."""
from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
#: Ungated sources the provision script may fetch from (plan, Sprint 6).
ALLOWED_REPOS = {
    "joeygambino/LTX-2.5-Quantized", "yuvraj108c/LTX-2.5", "Lightricks/LTX-Video",
    "comfyanonymous/flux_text_encoders", "onnx-community/Kokoro-82M-v1.0-ONNX", "Qwen/Qwen3.5-4B",
}


def _pack():
    spec = importlib.util.spec_from_file_location("dmm_workflows", REPO / "scripts" / "dmm_workflows.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dmm_workflows"] = mod
    spec.loader.exec_module(mod)
    return mod, mod.load_pack()


def _shipped_py():
    spec = importlib.util.spec_from_file_location("oracle", REPO / "scripts" / "dmm_registry_scan_oracle.py")
    pathspec = pytest.importorskip("pathspec")
    ignore = pathspec.PathSpec.from_lines("gitwildmatch", (REPO / ".comfyignore").read_text().splitlines())
    del spec
    for p in REPO.rglob("*.py"):
        rel = p.relative_to(REPO).as_posix()
        if "__pycache__" in rel or rel.startswith(".claude/") or ignore.match_file(rel):
            continue
        yield rel, p


def test_no_node_input_takes_a_url_or_folder():
    b, pack = _pack()
    for node_id, cls in pack.NODE_CLASS_MAPPINGS.items():
        for name, spec, _req in b._input_specs(cls):
            if name == "filename":   # a bare stem; see test_report_filename_cannot_leave_output
                continue
            assert not re.search(r"url|path|folder|dir|file", name, re.I), (node_id, name)
            default = (spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}).get("default")
            if isinstance(default, str):
                assert "://" not in default and not re.match(r"^([A-Za-z]:|/|\\\\)", default), (node_id, name)


def test_no_node_input_can_turn_off_labels_or_credits():
    b, pack = _pack()
    for node_id, cls in pack.NODE_CLASS_MAPPINGS.items():
        for name, _spec, _req in b._input_specs(cls):
            assert not re.search(r"label|credit|honest|watermark", name, re.I), (node_id, name)


def test_one_module_spawns_processes():
    spawners = []
    for rel, p in _shipped_py():
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(n.split(".")[0] in ("subprocess", "pty") for n in names) or any(
                    n == "os" and False for n in names):
                spawners.append(rel)
            if isinstance(node, ast.Attribute) and node.attr in ("system", "popen", "spawnv", "execv") \
                    and isinstance(node.value, ast.Name) and node.value.id == "os":
                spawners.append(rel)
    assert sorted(set(spawners)) == ["dmm/_shared/proc.py"]


def test_no_node_downloads_models():
    """Only get_models.py may, which a person runs by hand; nothing in the pack loads it."""
    for rel, p in _shipped_py():
        text = p.read_text(encoding="utf-8")
        assert not re.search(r"(import|from)\s+\.*get_models|import_module\(.*get_models", text), rel
        if rel == "get_models.py":
            continue
        for bad in ("snapshot_download", "hf_hub_download", "pip.main", "ensurepip", "urlretrieve"):
            assert bad not in text, (rel, bad)


def test_report_filename_cannot_leave_output():
    from dmm.assemble.mux import safe_stem

    for evil in ("../../etc/passwd", "C:\\Windows\\x", "/abs/name", "a/b\\c", ".."):
        stem = safe_stem(evil)
        assert stem and "/" not in stem and "\\" not in stem and ":" not in stem and stem not in (".", "..")


def test_every_model_file_is_pinned_to_an_ungated_source():
    from dmm._video import weights
    from dmm.model_pins import HF_PINS

    for tier in weights.WEIGHTS:
        for e in weights.files_for(tier):
            assert HEX64.match(e.sha256), e.name
            assert HEX40.match(e.revision), e.name
            assert e.repo in ALLOWED_REPOS and e.size > 0
    for repo, (rev, files) in HF_PINS.items():
        assert repo in ALLOWED_REPOS and HEX40.match(rev)
        for path, size, sha in files:
            assert HEX64.match(sha) and size > 0, path
    blob = (REPO / "dmm" / "_video" / "weights.py").read_text() + (REPO / "dmm" / "model_pins.py").read_text()
    assert not re.search(r"minimax|musicgen", blob, re.I)


def test_every_english_voice_is_pinned():
    from dmm.model_pins import HF_PINS
    from dmm.voice.kokoro import ENGLISH_VOICES, KOKORO_ONNX_REPO_ID, KOKORO_ONNX_REVISION

    rev, files = HF_PINS[KOKORO_ONNX_REPO_ID]
    assert rev == KOKORO_ONNX_REVISION
    have = {p for p, _s, _h in files}
    assert "onnx/model.onnx" in have
    assert {"voices/%s.bin" % v for v in ENGLISH_VOICES} <= have


def test_qwen_pins_cover_what_the_loader_needs():
    from dmm.llm.loader import QWEN_REPO_ID, REQUIRED_FILES
    from dmm.model_pins import HF_PINS

    have = {p for p, _s, _h in HF_PINS[QWEN_REPO_ID][1]}
    assert set(REQUIRED_FILES) <= have
    assert any(p.endswith(".safetensors") for p in have)


def test_provision_plan_matches_the_pins(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("dmm_provision", REPO / "scripts" / "dmm_provision.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    jobs = mod.plan(tmp_path, ["16gb", "24gb"], True, True)
    urls = [j[1] for j in jobs]
    assert all(u.startswith("https://huggingface.co/") and "/resolve/" in u for u in urls)
    assert all("/resolve/main/" not in u for u in urls)        # every file at a fixed revision
    assert len({j[2] for j in jobs}) == len(jobs)              # shared files fetched once
    assert any("LTX25-distilled-DiT-comfy-int8" in u for u in urls)


def test_readme_names_credits_label_and_provisioning():
    from dmm.contracts import SYNTHETIC_LABEL

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for needed in ("adsb.fi", "GeoNames", "NASA GIBS", SYNTHETIC_LABEL, "dmm_provision.py",
                   "non-commercial", "example_workflows"):
        assert needed in readme, needed


def test_release_notes_match_the_version():
    from dmm.version import DMM_VERSION

    notes = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    assert notes.splitlines()[0].startswith("# Changelog")
    assert "## %s" % DMM_VERSION in notes


def test_flights_can_be_turned_off_for_commercial_use(replay, state_dir):
    from dmm import geo
    from dmm.contracts import UNAVAILABLE
    from dmm.nodes.locate_gather import DMMGather

    bundle, _summary = DMMGather().run(geo.locate("London, GB", allow_online=False), 30, include_flights=False)
    assert bundle["lanes"]["flights"]["status"] == UNAVAILABLE
    assert not any("Flight data" in c for c in bundle["credits"])


def test_every_workflow_has_its_picture_in_the_template_browser():
    """ComfyUI shows example_workflows/<name>.jpg on a square card, and an empty one without it."""
    from PIL import Image

    graphs = sorted((REPO / "example_workflows").glob("*.json"))
    assert len(graphs) == 4
    for graph in graphs:
        picture = graph.with_suffix(".jpg")
        with Image.open(picture) as img:
            assert img.format == "JPEG" and img.size == (640, 640) and not img.getexif(), picture.name
        assert picture.stat().st_size < 150_000, picture.name
