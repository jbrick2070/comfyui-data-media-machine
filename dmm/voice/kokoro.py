# Copied from ComfyUI-OldTimeRadio nodes/_otr_audio_engines/eng_kokoro.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for DMM: one speak() function over the ONNX backend; no engine registry, voice bank, prefetch or torch output.
"""Kokoro narration for DMM: text -> 24 kHz mono float WAV.

LOCAL FILES ONLY. Nothing here downloads. The model and voices are looked for,
in order, in

1. ComfyUI's ``models/TTS/KokoroTTS`` (the folder OTR uses, so a machine with
   both packs keeps one copy),
2. the DMM state folder, ``models/kokoro``,
3. the Hugging Face cache snapshot of ``onnx-community/Kokoro-82M-v1.0-ONNX``
   (see :mod:`dmm.hf_cache`).

Each root must hold ``onnx/model.onnx`` and ``voices/<voice>.bin``. A file
missing from all of them raises :class:`KokoroFilesMissing`, which names the
file and the command that fetches it, ``get_models.py``.

Library imports are lazy: importing this module costs the standard library.
"""
from __future__ import annotations

import hashlib
import logging
import re
import threading
from pathlib import Path
from typing import Optional

from .. import hf_cache, paths
from ..contracts import Voice

from . import backend as _kb

log = logging.getLogger("data_media_machine.voice")

KOKORO_SAMPLE_RATE = _kb.SAMPLE_RATE
KOKORO_ONNX_REPO_ID = "onnx-community/Kokoro-82M-v1.0-ONNX"
#: The pinned OTR revision of the ONNX repo (nodes/_otr_model_pins.py).
KOKORO_ONNX_REVISION = "1939ad2a8e416c0acfeecc08a694d14ef25f2231"
ONNX_MODEL_REL = "onnx/model.onnx"
_COMFY_MODEL_SUBDIR = ("TTS", "KokoroTTS")

#: The 28 English Kokoro voices (American and British), as pinned by OTR.
ENGLISH_VOICES = (
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole",
    "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
    "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
)
DEFAULT_VOICE = "af_heart"
SPEED_MIN, SPEED_MAX = 0.5, 2.0

#: A voice id becomes a file name; anything but a bare name is refused.
_VOICE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class KokoroFilesMissing(FileNotFoundError):
    """A Kokoro model or voice file is not on local disk."""

    def __init__(self, rel_file: str, searched: list):
        self.rel_file = rel_file
        where = ", ".join(paths.redact(str(p)) for p in searched) or "no model folder"
        super().__init__(
            "The voice is not on this computer yet (%s was not found in: %s). Fetch it once, "
            "about 340 MB, with ComfyUI's Python: %s  The exact command for this computer is in "
            "ComfyUI's log. Then press Run again." % (rel_file, where, hf_cache.GET_MODELS_COMMAND))
        log.error("[DMM.voice] The voice is missing. To fetch it, run: %s", hf_cache.exact_get_models_command())


def model_roots() -> list:
    """Every folder that may hold the Kokoro files, in search order."""
    roots: list = []
    try:
        import folder_paths  # type: ignore  # provided by ComfyUI

        roots.append(Path(folder_paths.models_dir).joinpath(*_COMFY_MODEL_SUBDIR))
    except Exception as exc:  # noqa: BLE001 -- outside ComfyUI
        log.debug("[DMM.voice] no ComfyUI models folder: %s", exc)
    roots.append(paths.state_dir() / "models" / "kokoro")
    try:
        from ..hf_cache import local_snapshot

        snap = local_snapshot(KOKORO_ONNX_REPO_ID, (ONNX_MODEL_REL,))
        if snap is not None:
            roots.append(snap)
    except Exception as exc:  # noqa: BLE001 -- a broken cache is "not there"
        log.debug("[DMM.voice] HF cache not readable: %s", exc)
    return roots


def _find(rel: str, roots: list) -> Optional[Path]:
    for root in roots:
        candidate = Path(root) / rel
        if candidate.is_file():
            return candidate
    return None


def _model_in(roots: list) -> Path:
    model = _find(ONNX_MODEL_REL, roots)
    if model is None:
        raise KokoroFilesMissing(ONNX_MODEL_REL, roots)
    return model


def resolve_files(voice: str) -> tuple:
    """``(model_path, voices_dir)`` for ``voice``, or :class:`KokoroFilesMissing`.

    The voices folder is the one beside the model when it holds the voice;
    otherwise the first root that does.
    """
    if not _VOICE_ID.fullmatch(str(voice or "")):
        raise ValueError("Kokoro voice id must be a bare name like 'af_heart', got %r" % (voice,))
    roots = model_roots()
    model = _model_in(roots)
    # A cache that cannot be written may hold the model, and another one the voices fetched later.
    elsewhere = hf_cache.local_snapshot(KOKORO_ONNX_REPO_ID, ("voices/%s.bin" % voice,))
    if elsewhere is not None:
        roots.append(elsewhere)
    ordered = [model.parent.parent] + [r for r in roots if Path(r) != model.parent.parent]
    for root in ordered:
        vdir = Path(root) / "voices"
        if (vdir / (voice + ".bin")).is_file() or (vdir / (voice + ".pt")).is_file():
            return model, vdir
    raise KokoroFilesMissing("voices/%s.bin" % voice, roots)


def why_silent(voice: Optional[str]) -> str:
    """What keeps this computer from speaking with ``voice`` (None: with any), else "". Quick: loads nothing."""
    from importlib import util

    if util.find_spec("kokoro_onnx") is None:
        return "The voice needs kokoro-onnx: %s" % _kb.INSTALL_HINT
    try:
        if voice is None:
            _model_in(model_roots())
        else:
            resolve_files(voice)
    except KokoroFilesMissing as exc:
        return str(exc)
    return ""


_LOCK = threading.Lock()
_CACHE: dict = {}


def _backend_for(model: Path, voices_dir: Path) -> _kb.OnnxKokoroBackend:
    table = _kb.ensure_voices_npz(voices_dir, paths.sub_dir("voice", "kokoro_table"))
    key = (str(model), str(table))
    with _LOCK:
        cached = _CACHE.get("backend")
        if cached is not None and _CACHE.get("key") == key:
            return cached
        if cached is not None:
            cached.close()
            _CACHE.clear()
        backend = _kb.OnnxKokoroBackend(model, table)
        backend.load()
        _CACHE.update(backend=backend, key=key)
        log.info("[DMM.voice] Kokoro ONNX loaded, provider=%s threads=%d",
                 ",".join(backend.providers_active), backend.threads)
        return backend


def unload() -> None:
    """Drop the cached ONNX session. Never raises."""
    with _LOCK:
        backend = _CACHE.pop("backend", None)
        _CACHE.clear()
    if backend is not None:
        backend.close()


def speak(text: str, voice: str = DEFAULT_VOICE, speed: float = 1.0) -> Voice:
    """Voice ``text`` with Kokoro and write a 24 kHz mono float WAV under the
    state folder's ``voice/``. Returns a :class:`dmm.contracts.Voice` whose
    ``wav_path`` is relative to the state folder. The same text, voice and
    speed reuse the file already written."""
    import numpy as np

    from .level import even
    from .wav import wav_seconds, write_float_wav

    text = str(text or "").strip()
    if not text:
        raise ValueError("speak() was given no text")
    speed = float(speed)
    if not (SPEED_MIN <= speed <= SPEED_MAX):
        raise ValueError("speed must be between %.1f and %.1f, got %r" % (SPEED_MIN, SPEED_MAX, speed))
    model, voices_dir = resolve_files(voice)

    digest = hashlib.sha256(("%s\n%s\n%s\n%.3f" % (_kb.READING, voice, text, speed)).encode("utf-8")).hexdigest()[:16]
    out = paths.sub_dir("voice") / ("narration_%s_%s.wav" % (voice, digest))
    seconds = wav_seconds(out) if out.is_file() else None
    if seconds:
        return Voice(wav_path=paths.to_rel(out), seconds=round(seconds, 6),
                     sample_rate=KOKORO_SAMPLE_RATE, text=text)

    backend = _backend_for(model, voices_dir)
    try:
        clip = even(np.asarray(backend.synthesize(text, voice, speed), dtype=np.float32), KOKORO_SAMPLE_RATE)
    except _kb.BackendUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 -- phonemizer / espeak / onnxruntime
        raise RuntimeError("Kokoro synthesis failed for voice %r (%s: %s)"
                           % (voice, type(exc).__name__, paths.redact(str(exc)))) from exc
    seconds = write_float_wav(out, clip, KOKORO_SAMPLE_RATE)
    return Voice(wav_path=paths.to_rel(out), seconds=round(seconds, 6), sample_rate=KOKORO_SAMPLE_RATE, text=text)


__all__ = [
    "speak", "unload", "why_silent", "resolve_files", "model_roots", "KokoroFilesMissing",
    "ENGLISH_VOICES", "DEFAULT_VOICE", "KOKORO_SAMPLE_RATE",
    "KOKORO_ONNX_REPO_ID", "KOKORO_ONNX_REVISION",
]
