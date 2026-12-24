# Copied from ComfyUI-OldTimeRadio nodes/_otr_model_loader.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for DMM: one model (Qwen3.5-4B) loaded from the local HF cache only, used once under the GPU lease, then torn down.
"""Load Qwen3.5-4B for one job, use it, and give the GPU back.

LOCAL ONLY. The model is read from a snapshot folder already in the Hugging
Face cache (:func:`dmm.hf_cache.local_snapshot`); ``from_pretrained`` gets that
folder's path with ``local_files_only=True`` inside :func:`dmm.hf_cache.offline`,
so there is no code path here that can reach the network. A missing snapshot
raises :class:`ModelMissing` BEFORE torch or transformers is imported.

ONE HEAVY ENGINE AT A TIME. :func:`loaded_llm` takes the cross-process GPU
residency lease (``dmm._shared.gpu_residency``, the same lease OTR uses) before
loading, and on the way out runs OTR's teardown sequence -- weights to CPU,
drop references, ``gc.collect``, ``empty_cache``, ``ipc_collect`` -- then
releases the lease. Nothing stays resident between calls.

SMALL CARDS. When the card cannot hold the whole model (an 8 GB card and
Qwen3.5-4B), ComfyUI's own text model loader runs the SAME files and keeps part
of them in system RAM. Larger cards use transformers, as before.

Qwen3.5-4B is Apache-2.0. Its checkpoint is multimodal
(``Qwen3_5ForConditionalGeneration``); transformers maps both ``qwen3_5`` and
``qwen3_5_text`` to ``Qwen3_5ForCausalLM`` and loads only the text decoder
(OTR verified this mapping; ``_require_causal_lm_support`` refuses by name
when an older transformers lacks it).

torch and transformers are imported inside functions only.
"""
from __future__ import annotations

import contextlib
import logging
import random
from pathlib import Path
from typing import Iterator, Optional

from .. import hf_cache

log = logging.getLogger("data_media_machine.llm")

QWEN_REPO_ID = "Qwen/Qwen3.5-4B"
REQUIRED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json",
                  "model.safetensors.index.json")
PROVISION_COMMAND = hf_cache.GET_MODELS_COMMAND + " --qwen"
LEASE_TIMEOUT_S = 120.0
#: Room for the attention cache and the CUDA context on top of the weights.
CARD_HEADROOM_BYTES = 1024 ** 3
TOP_P, TOP_K = 0.9, 50  # 50 is transformers' default, so both paths sample alike


class ModelMissing(RuntimeError):
    """The model is not in the local Hugging Face cache (or cannot be loaded)."""


def find_model(repo_id: str = QWEN_REPO_ID) -> Optional[Path]:
    """The local snapshot folder for ``repo_id``, or None. Disk only."""
    return hf_cache.local_snapshot(repo_id, REQUIRED_FILES)


def _require_causal_lm_support() -> None:
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    if any(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(kind) != "Qwen3_5ForCausalLM"
           for kind in ("qwen3_5", "qwen3_5_text")):
        raise ModelMissing(
            "Qwen3.5-4B needs transformers 5.10.4 or newer (native Qwen3_5ForCausalLM); update it "
            "with ComfyUI's Python: -m pip install \"transformers>=5.10.4,<6.0\"")


def needs_offload(snapshot: Path, card_bytes: int) -> bool:
    """True when a card of ``card_bytes`` cannot hold the snapshot's weights."""
    weights = sum(f.stat().st_size for f in Path(snapshot).glob("*.safetensors"))
    return weights + CARD_HEADROOM_BYTES > card_bytes


#: What a container may use, which psutil does not know: it reports the whole computer.
CONTAINER_LIMITS = ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")


def _require_memory(snapshot: Path) -> None:
    """Without a card the numbers take twice their size on disk, in system RAM."""
    try:
        import psutil

        free = psutil.virtual_memory().available
    except Exception:  # noqa: BLE001 -- cannot ask, so do not refuse
        return
    for limit in CONTAINER_LIMITS:
        with contextlib.suppress(OSError, ValueError), open(limit, encoding="ascii") as told:      # no such file, or "max"
            free = min(free, int(told.read()))
    need = 2 * sum(f.stat().st_size for f in Path(snapshot).glob("*.safetensors")) + CARD_HEADROOM_BYTES
    if free < need:
        raise ModelMissing("without an NVIDIA card it needs %.0f GB of free memory, and %.0f GB are free" % (need / 1e9, free / 1e9))


def _load_through_comfyui(snapshot: Path):
    """The snapshot as a ComfyUI text model, which ComfyUI pages between the
    card and system RAM."""
    try:
        import comfy.sd
        import comfy.utils
    except ImportError as exc:
        raise ModelMissing("this card is too small to hold the model without ComfyUI: %s" % exc) from exc
    if not hasattr(getattr(comfy.sd, "TEModel", None), "QWEN35_4B"):
        raise ModelMissing("this card needs a newer ComfyUI, one that can run Qwen3.5 itself")
    weights: dict = {}
    for shard in sorted(Path(snapshot).glob("*.safetensors")):
        weights.update(comfy.utils.load_torch_file(str(shard), safe_load=True))
    return comfy.sd.load_text_encoder_state_dicts([weights])


def load_llm(repo_id: str = QWEN_REPO_ID) -> dict:
    """Load tokenizer and model from the local snapshot. Returns a cache entry
    ``{model, tokenizer, device, model_id}``, with ``clip`` in place of
    ``model`` on a small card. Raises :class:`ModelMissing`."""
    snapshot = find_model(repo_id)
    if snapshot is None:
        raise ModelMissing("%s is not in the local Hugging Face cache; fetch it once with: %s"
                           % (repo_id, PROVISION_COMMAND))
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ModelMissing("the LLM rewrite needs torch and transformers: %s" % exc) from exc
    on_cuda = bool(torch.cuda.is_available())
    if on_cuda and needs_offload(snapshot, torch.cuda.get_device_properties(0).total_memory):
        with hf_cache.offline():
            tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        clip = _load_through_comfyui(snapshot)
        log.info("[DMM.llm] %s loaded through ComfyUI, shared between the card and system RAM", repo_id)
        return {"clip": clip, "tokenizer": tokenizer, "device": "cuda", "model_id": repo_id}
    _require_causal_lm_support()
    if not on_cuda:
        _require_memory(snapshot)
    device = "cuda" if on_cuda else "cpu"
    dtype = torch.bfloat16 if on_cuda else torch.float32
    with hf_cache.offline():
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    str(snapshot), local_files_only=True, dtype=dtype, low_cpu_mem_usage=True)
            except TypeError:  # transformers before the dtype= spelling
                model = AutoModelForCausalLM.from_pretrained(
                    str(snapshot), local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True)
        except OSError as exc:
            raise ModelMissing("%s could not be read from the local cache: %s" % (repo_id, exc)) from exc
    model.to(device)
    model.eval()
    log.info("[DMM.llm] %s loaded on %s", repo_id, device)
    return {"model": model, "tokenizer": tokenizer, "device": device, "model_id": repo_id}


def make_generate(entry: dict, seed: int = 0):
    """``generate(messages, *, temperature, max_new_tokens) -> str`` over a
    loaded entry. Thinking is switched off in the chat template; temperature 0
    means greedy decoding. The same ``seed`` gives the same replies in the same
    order, and each retry still draws a fresh one."""
    draws = random.Random(int(seed))  # noqa: S311 - sampling, not security

    def generate(messages, *, temperature: float, max_new_tokens: int) -> str:
        tokenizer = entry["tokenizer"]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:  # a template without the thinking switch
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        sampling = bool(temperature and temperature > 0)
        if entry.get("clip") is not None:
            clip = entry["clip"]
            ids = clip.generate(clip.tokenize(prompt), do_sample=sampling, max_length=int(max_new_tokens),
                                temperature=float(temperature or 1.0), top_k=TOP_K, top_p=TOP_P,
                                seed=draws.getrandbits(63))
            return clip.decode(ids)
        import torch

        model = entry["model"]
        inputs = tokenizer(prompt, return_tensors="pt").to(entry["device"])
        kwargs = {"max_new_tokens": int(max_new_tokens), "pad_token_id": tokenizer.eos_token_id}
        if sampling:
            kwargs.update(do_sample=True, temperature=float(temperature), top_p=TOP_P)
        else:
            kwargs.update(do_sample=False)
        with torch.inference_mode(), torch.random.fork_rng():
            torch.manual_seed(draws.getrandbits(63))
            out = model.generate(**inputs, **kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    return generate


def unload_llm(entry: Optional[dict]) -> None:
    """Drop model references, collect, and flush the CUDA allocator without
    copying an 8 GB GPU model into host RAM right before deleting it.
    Never raises."""
    import gc

    if entry is not None:
        model, clip = entry.pop("model", None), entry.pop("clip", None)
        entry.pop("tokenizer", None)
        through_comfyui = clip is not None
        del model, clip
        if through_comfyui:
            from .._video.vram_levers import flush_comfy_models

            flush_comfy_models(reason="DMM narration model")
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            for step in (torch.cuda.synchronize, torch.cuda.empty_cache, torch.cuda.ipc_collect):
                try:
                    step()
                except Exception as exc:  # noqa: BLE001
                    log.debug("[DMM.llm] %s skipped: %s", getattr(step, "__name__", step), exc)
    except Exception as exc:  # noqa: BLE001 -- no torch, nothing to flush
        log.debug("[DMM.llm] allocator flush skipped: %s", exc)


@contextlib.contextmanager
def loaded_llm(repo_id: str = QWEN_REPO_ID, seed: int = 0) -> Iterator:
    """Hold the GPU lease, load the model, yield a generate callable, and
    always unload and release on the way out."""
    if find_model(repo_id) is None:  # fail before taking the lease
        raise ModelMissing("%s is not in the local Hugging Face cache; fetch it once with: %s"
                           % (repo_id, PROVISION_COMMAND))
    from .._shared import gpu_residency

    lease = gpu_residency.acquire(timeout_s=LEASE_TIMEOUT_S)
    entry = None
    try:
        entry = load_llm(repo_id)
        yield make_generate(entry, seed)
    finally:
        unload_llm(entry)
        entry = None
        gpu_residency.release(lease)
