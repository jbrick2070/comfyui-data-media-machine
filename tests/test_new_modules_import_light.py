"""Every module added for voice, LLM and assembly imports with torch,
transformers, kokoro_onnx, onnxruntime, numpy and ComfyUI all absent."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MODULES = [
    "dmm.hf_cache", "dmm.imagine",
    "dmm.voice", "dmm.voice.kokoro", "dmm.voice.backend", "dmm.voice.wav", "dmm.voice.names", "dmm.captions",
    "dmm.llm", "dmm.llm.number_check", "dmm.llm.structured", "dmm.llm.loader", "dmm.llm.rewrite",
    "dmm.assemble", "dmm.assemble.mux",
    "dmm.nodes.voice", "dmm.nodes.assemble",
]
BLOCKED = ["torch", "transformers", "kokoro_onnx", "onnxruntime", "numpy", "soundfile",
           "huggingface_hub", "folder_paths", "comfy", "pydantic"]

SCRIPT = r'''
import importlib, sys
BLOCKED = set(%(blocked)r)

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError("blocked for this test: " + name)
        return None

sys.meta_path.insert(0, Block())
for name in %(modules)r:
    importlib.import_module(name)
loaded = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
assert not loaded, loaded
from dmm.nodes.voice import DMMVoice
from dmm.nodes.assemble import DMMAssemble
assert DMMVoice.CATEGORY == DMMAssemble.CATEGORY == "DataMediaMachine"
assert DMMAssemble.OUTPUT_NODE is True
DMMVoice.INPUT_TYPES(); DMMAssemble.INPUT_TYPES()
from dmm.llm import numbers_preserved
assert numbers_preserved("58%%", ["58%%"])
print("ok")
'''


def test_new_modules_import_without_heavy_libraries():
    code = SCRIPT % {"blocked": BLOCKED, "modules": MODULES}
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
