"""Qwen on a card too small to hold it, offline: fake torch, transformers and ComfyUI."""
from __future__ import annotations

import sys
import types

import pytest

from dmm.llm import loader

GIB = 1024 ** 3


class FakeTokenizer:
    @classmethod
    def from_pretrained(cls, path, local_files_only):
        assert local_files_only is True
        return cls()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert (tokenize, add_generation_prompt, enable_thinking) == (False, True, False)
        return "<|im_start|>user\n%s<|im_end|>\n" % messages[-1]["content"]


class FakeClip:
    def __init__(self):
        self.calls = []

    def tokenize(self, text):
        return {"text": text}

    def generate(self, tokens, **kwargs):
        self.calls.append((tokens, kwargs))
        return [1, 2]

    def decode(self, ids):
        return "reply %s" % ids


@pytest.fixture
def small_card(tmp_path, monkeypatch):
    """An 8 GB card, a two-file snapshot reported as 9.3 GB, and a ComfyUI that can run it."""
    for n in (1, 2):
        (tmp_path / ("model-%d.safetensors" % n)).write_bytes(b"x")
    clip, loaded = FakeClip(), []
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda i: types.SimpleNamespace(total_memory=8 * GIB),
        synchronize=lambda: None, empty_cache=lambda: None, ipc_collect=lambda: None)
    whole = types.SimpleNamespace(from_pretrained=lambda *a, **k: pytest.fail("loaded whole on a small card"))
    sd = types.ModuleType("comfy.sd")
    sd.TEModel = types.SimpleNamespace(QWEN35_4B=25)
    sd.load_text_encoder_state_dicts = lambda dicts: loaded.append(dicts) or clip
    utils = types.ModuleType("comfy.utils")
    utils.load_torch_file = lambda path, safe_load: {path[-13:]: "weights"}
    comfy = types.ModuleType("comfy")
    comfy.sd, comfy.utils = sd, utils
    for name, mod in {"torch": types.SimpleNamespace(cuda=cuda),
                      "transformers": types.SimpleNamespace(AutoModelForCausalLM=whole, AutoTokenizer=FakeTokenizer),
                      "comfy": comfy, "comfy.sd": sd, "comfy.utils": utils}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(loader, "find_model", lambda repo_id=loader.QWEN_REPO_ID: tmp_path)
    monkeypatch.setattr(loader, "CARD_HEADROOM_BYTES", 9 * GIB)
    return types.SimpleNamespace(clip=clip, loaded=loaded, sd=sd)


def test_without_a_card_the_model_needs_twice_its_size_in_free_memory(tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")
    (tmp_path / "model.safetensors").write_bytes(b"0" * 1000)
    need = 2000 + loader.CARD_HEADROOM_BYTES
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("M", (), {"available": need})())
    monkeypatch.setattr(loader, "CONTAINER_LIMITS", (str(tmp_path / "limit"),))
    loader._require_memory(tmp_path)
    (tmp_path / "limit").write_text("max\n", encoding="ascii")
    loader._require_memory(tmp_path)
    (tmp_path / "limit").write_text("%d\n" % (need - 1), encoding="ascii")
    with pytest.raises(loader.ModelMissing):       # the computer has enough, the container may not use it
        loader._require_memory(tmp_path)
    (tmp_path / "limit").unlink()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("M", (), {"available": need - 1})())
    with pytest.raises(loader.ModelMissing, match="free memory"):
        loader._require_memory(tmp_path)


def test_only_a_card_too_small_for_the_weights_needs_offload(tmp_path):
    with open(tmp_path / "model.safetensors", "wb") as f:
        f.truncate(5 * 1024 ** 2)
    weights = 5 * 1024 ** 2
    assert loader.needs_offload(tmp_path, weights + loader.CARD_HEADROOM_BYTES) is False
    assert loader.needs_offload(tmp_path, weights + loader.CARD_HEADROOM_BYTES - 1) is True


def test_small_card_runs_every_weight_file_through_comfyui(small_card):
    entry = loader.load_llm()
    assert entry["clip"] is small_card.clip and "model" not in entry
    assert small_card.loaded == [[{"1.safetensors": "weights", "2.safetensors": "weights"}]]


def test_small_card_generates_from_the_chat_prompt(small_card):
    generate = loader.make_generate(loader.load_llm())
    assert generate([{"role": "user", "content": "hi"}], temperature=0.6, max_new_tokens=600) == "reply [1, 2]"
    tokens, kwargs = small_card.clip.calls[0]
    assert tokens == {"text": "<|im_start|>user\nhi<|im_end|>\n"}
    assert kwargs.pop("seed") >= 0
    assert kwargs == {"do_sample": True, "max_length": 600, "temperature": 0.6, "top_k": 50, "top_p": 0.9}
    generate([{"role": "user", "content": "hi"}], temperature=0, max_new_tokens=5)
    assert small_card.clip.calls[1][1]["do_sample"] is False


def test_unload_hands_the_card_back_through_comfyui(small_card, monkeypatch):
    from dmm._video import vram_levers

    flushed = []
    monkeypatch.setattr(vram_levers, "flush_comfy_models", lambda *, reason="": flushed.append(reason))
    entry = loader.load_llm()
    loader.unload_llm(entry)
    assert len(flushed) == 1 and "clip" not in entry
    loader.unload_llm({"model": object(), "tokenizer": None})  # the whole-model path is unchanged
    assert len(flushed) == 1


def test_an_older_comfyui_is_refused_by_name(small_card):
    del small_card.sd.TEModel.QWEN35_4B
    with pytest.raises(loader.ModelMissing, match="newer ComfyUI"):
        loader.load_llm()


def test_the_same_seed_gives_the_same_narration_draws():
    class Clip:
        def __init__(self):
            self.seeds = []

        tokenize = staticmethod(lambda text: text)
        decode = staticmethod(lambda ids: ids)

        def generate(self, tokens, *, seed, **_kwargs):
            self.seeds.append(seed)
            return tokens

    class Tokenizer:
        apply_chat_template = staticmethod(lambda *_a, **_k: "prompt")

    def draws(seed):
        clip = Clip()
        generate = loader.make_generate({"tokenizer": Tokenizer(), "clip": clip}, seed)
        for _ in range(3):
            generate([], temperature=0.6, max_new_tokens=8)
        return clip.seeds

    assert draws(7) == draws(7) != draws(8)
    assert len(set(draws(7))) == 3, "a retry must not repeat the reply it replaces"
