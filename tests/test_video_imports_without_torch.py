"""The video lane and the DMMRender node import with no torch and no ComfyUI.

Each import runs in a fresh interpreter in which ``torch``, ``comfy``,
``nodes`` and ``folder_paths`` are blocked, so a module-scope heavy import
fails loudly here instead of at ComfyUI start-up.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

MODULES = [
    "dmm.nodes.render",
    "dmm._video",
    "dmm._video.errors",
    "dmm._video._tmp",
    "dmm._video.frame_contract",
    "dmm._video.ltx25_recipe",
    "dmm._video.motion_common",
    "dmm._video.wan_shared",
    "dmm._video.wrapper_bridge",
    "dmm._video.vram_levers",
    "dmm._video.ai_still",
    "dmm._video.eng_ltx25",
    "dmm._video.eng_ltx_8gb",
    "dmm._video.weights",
    "dmm._video.render",
]

_BLOCKER = r"""
import importlib, importlib.abc, sys
BLOCKED = {"torch", "comfy", "nodes", "folder_paths", "comfy_execution"}
class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError("blocked heavy import: " + name)
        return None
sys.meta_path.insert(0, _Block())
sys.path.insert(0, sys.argv[1])
mod = importlib.import_module(sys.argv[2])
if sys.argv[2] == "dmm.nodes.render":
    from dmm import contracts
    cls = mod.DMMRender
    assert cls.CATEGORY == "DataMediaMachine"
    assert cls.RETURN_TYPES == (contracts.T_CLIPS,)
    req = cls.INPUT_TYPES()["required"]
    assert req["shots"] == (contracts.T_SHOTS,)
    assert req["tier"][0] == list(contracts.TIERS)
    assert req["tier"][1]["default"] == "16gb"
    assert req["seed"][0] == "INT"
    assert list(req) == ["shots", "tier", "seed"]      # a saved graph's widgets keep their places
    options, extra = cls.INPUT_TYPES()["optional"]["video_model"]
    assert options == list(contracts.VIDEO_MODELS) and extra["default"] == contracts.MODEL_FAST
if sys.argv[2] == "dmm._video.render":
    mod.lane_class("16gb"); mod.lane_class("24gb"); mod.lane_class("8gb_lite")
leaked = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
assert not leaked, leaked
print("OK")
"""


@pytest.mark.parametrize("module", MODULES)
def test_module_imports_without_heavy_deps(module):
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _BLOCKER, str(REPO), module],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0 and proc.stdout.strip() == "OK", proc.stderr[-2000:]
