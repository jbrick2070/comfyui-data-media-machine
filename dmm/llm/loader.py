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
from pathlib import Path
from typing import Iterator, Optional

from dmm import hf_cache

log = logging.getLogger("data_media_machine.llm")

QWEN_REPO_ID = "Qwen/Qwen3.5-4B"
REQUIRED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json",
                  "model.safetensors.index.json")
PROVISION_COMMAND = "python scripts/dmm_provision.py"
LEASE_TIMEOUT_S = 120.0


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
            "Qwen3.5-4B needs a transformers build with native Qwen3_5ForCausalLM "
            "support for qwen3_5 and qwen3_5_text; this one has none")


def load_llm(repo_id: str = QWEN_REPO_ID) -> dict:
    """Load tokenizer and model from the local snapshot. Returns a cache entry
    ``{model, tokenizer, device, model_id}``. Raises :class:`ModelMissing`."""
    snapshot = find_model(repo_id)
    if snapshot is None:
        raise ModelMissing("%s is not in the local Hugging Face cache; fetch it once with: %s"
                           % (repo_id, PROVISION_COMMAND))
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ModelMissing("the LLM rewrite needs torch and transformers: %s" % exc) from exc
    _require_causal_lm_support()
    on_cuda = bool(torch.cuda.is_available())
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


def make_generate(entry: dict):
    """``generate(messages, *, temperature, max_new_tokens) -> str`` over a
    loaded entry. Thinking is switched off in the chat template; temperature 0
    means greedy decoding."""
    def generate(messages, *, temperature: float, max_new_tokens: int) -> str:
        import torch

        tokenizer, model = entry["tokenizer"], entry["model"]
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:  # a template without the thinking switch
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(entry["device"])
        kwargs = {"max_new_tokens": int(max_new_tokens), "pad_token_id": tokenizer.eos_token_id}
        if temperature and temperature > 0:
            kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.9)
        else:
            kwargs.update(do_sample=False)
        with torch.inference_mode():
            out = model.generate(**inputs, **kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    return generate


def unload_llm(entry: Optional[dict]) -> None:
    """OTR's teardown: weights to CPU, drop references, collect, flush the
    allocator. Never raises."""
    import gc

    if entry is not None:
        model = entry.pop("model", None)
        entry.pop("tokenizer", None)
        if model is not None and hasattr(model, "to"):
            try:
                model.to("cpu")
            except Exception as exc:  # noqa: BLE001 -- teardown never raises
                log.debug("[DMM.llm] model.to(cpu) failed: %s", exc)
        del model
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            for step in (torch.cuda.ipc_collect, torch.cuda.synchronize):
                try:
                    step()
                except Exception as exc:  # noqa: BLE001
                    log.debug("[DMM.llm] %s skipped: %s", getattr(step, "__name__", step), exc)
    except Exception as exc:  # noqa: BLE001 -- no torch, nothing to flush
        log.debug("[DMM.llm] allocator flush skipped: %s", exc)


@contextlib.contextmanager
def loaded_llm(repo_id: str = QWEN_REPO_ID) -> Iterator:
    """Hold the GPU lease, load the model, yield a generate callable, and
    always unload and release on the way out."""
    if find_model(repo_id) is None:  # fail before taking the lease
        raise ModelMissing("%s is not in the local Hugging Face cache; fetch it once with: %s"
                           % (repo_id, PROVISION_COMMAND))
    from dmm._shared import gpu_residency

    lease = gpu_residency.acquire(timeout_s=LEASE_TIMEOUT_S)
    entry = None
    try:
        entry = load_llm(repo_id)
        yield make_generate(entry)
    finally:
        unload_llm(entry)
        entry = None
        gpu_residency.release(lease)
