"""The provision script finds models in every folder ComfyUI is set up to use."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

from dmm._video import weights

REPO = Path(__file__).resolve().parent.parent
BLOB = b"model bytes"

#: The parts of ComfyUI's folder_paths and utils.extra_config the script uses.
FOLDER_PATHS = """
import os
base = os.path.dirname(os.path.abspath(__file__))
folders = {"vae": [os.path.join(base, "models", "vae")]}

def add_model_folder_path(key, path, is_default=False):
    folders.setdefault(key, []).insert(0 if is_default else len(folders.get(key, [])), path)

def get_full_path(key, name):
    for folder in folders.get(key, []):
        if os.path.isfile(os.path.join(folder, name)):
            return os.path.join(folder, name)
"""
EXTRA_CONFIG = """
import folder_paths

def load_extra_path_config(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            key, folder = line.strip().split(": ", 1)
            folder_paths.add_model_folder_path(key, folder)
"""


@pytest.fixture
def provision(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("dmm_provision", REPO / "scripts" / "dmm_provision.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("folder_paths", "utils", "utils.extra_config"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    entry = weights.ModelFile(name="m.safetensors", subfolder="vae", size=len(BLOB),
                              sha256=hashlib.sha256(BLOB).hexdigest(), repo="a/b", revision="0" * 40, repo_path="m")
    real = mod._mod
    fake = type("W", (), {"files_for": staticmethod(lambda tier: (entry,)), "TO_PIN": weights.TO_PIN})
    monkeypatch.setattr(mod, "_mod", lambda name: fake if name == "dmm._video.weights" else real(name))
    monkeypatch.setattr(mod, "download", lambda *a, **k: pytest.fail("must not download"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    yield mod
    for name in ("folder_paths", "utils", "utils.extra_config"):
        sys.modules.pop(name, None)


def _comfy(tmp_path) -> Path:
    root = tmp_path / "ComfyUI"
    (root / "models" / "vae").mkdir(parents=True)
    (root / "utils").mkdir()
    (root / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (root / "folder_paths.py").write_text(textwrap.dedent(FOLDER_PATHS), encoding="utf-8")
    (root / "utils" / "extra_config.py").write_text(textwrap.dedent(EXTRA_CONFIG), encoding="utf-8")
    return root


def _put(folder: Path, data: bytes = BLOB) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "m.safetensors").write_bytes(data)
    return folder


def _run(mod, root, *extra) -> int:
    return mod.main(["--comfy-root", str(root), "--no-voice", "--no-llm", *extra])


def test_standard_models_folder_needs_no_config(provision, tmp_path):
    root = _comfy(tmp_path)
    _put(root / "models" / "vae")
    assert _run(provision, root, "--verify-only") == 0


def test_models_folder_alone_still_works(provision, tmp_path):
    _put(tmp_path / "plain" / "models" / "vae")
    assert _run(provision, tmp_path / "plain", "--verify-only") == 0


def test_extra_model_paths_yaml_is_read(provision, tmp_path):
    root, store = _comfy(tmp_path), _put(tmp_path / "store")
    (root / "extra_model_paths.yaml").write_text("vae: %s\n" % store, encoding="utf-8")
    assert _run(provision, root, "--verify-only") == 0
    assert _run(provision, root) == 0                  # and a normal run does not fetch it again


def test_config_given_on_the_command_line_is_read(provision, tmp_path):
    root, store = _comfy(tmp_path), _put(tmp_path / "store")
    config = tmp_path / "desktop.yaml"
    config.write_text("vae: %s\n" % store, encoding="utf-8")
    assert _run(provision, root, "--verify-only", "--extra-model-paths-config", str(config)) == 0


def test_missing_model_is_reported_and_goes_to_the_standard_folder(provision, tmp_path, capsys):
    root = _comfy(tmp_path)
    assert _run(provision, root, "--verify-only") == 1
    assert "missing  m.safetensors" in capsys.readouterr().out
    entry = provision._mod("dmm._video.weights").files_for("16gb")[0]
    assert provision.locate(entry, root) == root / "models" / "vae" / "m.safetensors"


def test_a_damaged_copy_is_reported_with_its_path(provision, tmp_path, capsys):
    root, store = _comfy(tmp_path), _put(tmp_path / "store", b"short")
    (root / "extra_model_paths.yaml").write_text("vae: %s\n" % store, encoding="utf-8")
    assert _run(provision, root, "--verify-only") == 1
    assert str(store) in capsys.readouterr().out


def test_config_without_comfyui_code_is_refused(provision, tmp_path):
    _put(tmp_path / "plain" / "models" / "vae")
    with pytest.raises(SystemExit, match="main.py"):
        _run(provision, tmp_path / "plain", "--extra-model-paths-config", "x.yaml")


def test_verify_only_writes_nothing_to_the_model_cache(provision, tmp_path, monkeypatch):
    sha = hashlib.sha256(BLOB).hexdigest()
    pins = type("P", (), {"HF_PINS": {provision.KOKORO_REPO: ("1" * 40, (("onnx/model.onnx", len(BLOB), sha),))}})
    real = provision._mod
    monkeypatch.setattr(provision, "_mod", lambda name: pins if name == "dmm.model_pins" else real(name))
    repo = tmp_path / "hub" / ("models--" + provision.KOKORO_REPO.replace("/", "--"))
    model = repo / "snapshots" / ("1" * 40) / "onnx" / "model.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(BLOB)
    root = _comfy(tmp_path)
    args = ["--comfy-root", str(root), "--no-video", "--no-llm"]
    assert provision.main(args + ["--verify-only"]) == 0
    assert not (repo / "refs").exists()
    assert provision.main(args) == 0
    assert (repo / "refs" / "main").read_text(encoding="utf-8") == "1" * 40


def test_kokoro_in_comfyui_models_folder_counts(provision, tmp_path, monkeypatch):
    sha = hashlib.sha256(BLOB).hexdigest()
    pins = type("P", (), {"HF_PINS": {provision.KOKORO_REPO: ("1" * 40, (("onnx/model.onnx", len(BLOB), sha),))}})
    real = provision._mod
    monkeypatch.setattr(provision, "_mod", lambda name: pins if name == "dmm.model_pins" else real(name))
    root = _comfy(tmp_path)
    own = root / "models" / "TTS" / "KokoroTTS" / "onnx" / "model.onnx"
    own.parent.mkdir(parents=True)
    own.write_bytes(BLOB)
    assert provision.main(["--comfy-root", str(root), "--no-video", "--no-llm", "--verify-only"]) == 0


def test_the_cache_folder_that_already_has_the_model_is_used(provision, tmp_path):
    files = (("big", 5, "x"), ("small", 1, "x"))
    first, second = tmp_path / "first", tmp_path / "second"
    empty = provision.best_cache([first, second], "a/b", "r", files)
    assert empty == first / "models--a--b"                    # nothing anywhere: the usual folder
    snap = second / "models--a--b" / "snapshots" / "r"
    snap.mkdir(parents=True)
    (snap / "big").write_bytes(b"12345")
    assert provision.best_cache([first, second], "a/b", "r", files) == second / "models--a--b"
