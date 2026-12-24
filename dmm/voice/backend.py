# Copied from ComfyUI-OldTimeRadio nodes/_otr_audio_engines/_kokoro_backends.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for DMM: ONNX backend only (no torch kokoro, no espeak/misaki G2P rows), English only, numpy-built voice table.
"""Kokoro synthesis over ``kokoro-onnx`` (onnxruntime). English only.

WHAT WAS KEPT FROM OTR. The ONNX backend: an onnxruntime session the pack
builds itself with an explicit provider list (CPU by default; CUDA when the
installed onnxruntime offers it and the caller asks, falling back to CPU with
one warning), pinned ``create()`` keyword arguments so a library default
change cannot move the cadence, the thread cap, the voice table derived once
into a digest-named npz, and kokoro 0.9.4's sentence chunking.

WHAT WAS DROPPED, AND WHY. The torch ``kokoro`` package path (it does not
install on Python 3.13, and DMM wants one backend everywhere), the espeak,
Mandarin and Japanese phonemizers (DMM narrates in English), and the shipped
spaCy model (only the torch/misaki path needed it; kokoro-onnx phonemizes
English with its bundled espeak-ng). Nothing here runs pip, a downloader or
``spacy download`` -- the OTR spaCy trap cannot come back.

VOICE FILES. ``voices/<id>.bin`` from onnx-community/Kokoro-82M-v1.0-ONNX are
raw little-endian float32 arrays of 510 x 256 values, read with numpy alone.
An OTR install's ``voices/<id>.pt`` files are accepted too, but only when torch
is already importable (inside ComfyUI it always is); DMM never needs torch to
speak. The table is derived state and lives in the DMM state folder, never
beside the model files.

Nothing heavy (numpy, onnxruntime, kokoro_onnx, torch) is imported at module
top. Nothing here networks.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
import unicodedata
from pathlib import Path

from .names import phonemes

log = logging.getLogger("data_media_machine.voice")

#: Part of the name of a stored narration; raise it when names are read differently or
#: the voice gets another loudness, so that an older reading is not used again.
READING = 3

SAMPLE_RATE = 24000

#: kokoro-onnx ``create()`` keyword arguments, pinned. ``lang`` is chosen per
#: voice (American voices ``en-us``, British ``en-gb``) by :func:`lang_for_voice`.
ONNX_CREATE_KWARGS = {
    "trim": False,
    "sentence_pause": 0.25,
    "clause_pause": 0.1,
}

DEFAULT_ONNX_PROVIDERS = ("CPUExecutionProvider",)
GPU_ONNX_PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")

#: Intra-op thread cap so a voice render does not fight a video encode.
ONNX_THREAD_CAP = 4

#: Silence placed between synthesized chunks, seconds (the sentence pause).
CHUNK_GAP_S = ONNX_CREATE_KWARGS["sentence_pause"]

#: kokoro 0.9.4 ``KPipeline``: text is cut into chunks of about this many
#: characters at sentence ends.
KPIPELINE_CHUNK_CHARS = 400
_SENTENCE_SPLIT = re.compile(r"([.!?]+)")

VOICE_ELEMENTS = 510 * 256
_NPZ_PREFIX = "voices."
_NPZ_SUFFIX = ".npz"

INSTALL_HINT = ("install the kokoro-onnx package (it brings onnxruntime and espeak-ng)" if sys.version_info < (3, 14) else
                "it has no version for Python 3.14 yet, so run ComfyUI with Python 3.10 to 3.13")


class BackendUnavailable(RuntimeError):
    """The backend cannot be loaded or cannot voice a request; the message says why."""


def lang_for_voice(voice_id: str) -> str:
    """``en-gb`` for British voices (``bf_``/``bm_``), ``en-us`` otherwise."""
    return "en-gb" if str(voice_id).startswith("b") else "en-us"


def kpipeline_chunks(graphemes: str) -> list:
    """kokoro 0.9.4 ``KPipeline.__call__``'s chunking, repeated: sentences joined
    up to ``KPIPELINE_CHUNK_CHARS``, and plain slices when no chunk came out."""
    sentences = _SENTENCE_SPLIT.split(graphemes)
    chunks, current = [], ""
    for i in range(0, len(sentences), 2):
        sentence = sentences[i]
        if i + 1 < len(sentences):
            sentence += sentences[i + 1]
        if len(current) + len(sentence) <= KPIPELINE_CHUNK_CHARS:
            current += sentence
        else:
            if current.strip():
                chunks.append(current.strip())
            current = sentence
    if current.strip():
        chunks.append(current.strip())
    if not chunks and graphemes.strip():
        chunks = [graphemes[i:i + KPIPELINE_CHUNK_CHARS]
                  for i in range(0, len(graphemes), KPIPELINE_CHUNK_CHARS)]
    return chunks


def speakable(text: str) -> str:
    """The text as the voice should get it. Letters such as the last one of "Hu\u1ebf" are
    spelled out by espeak ("letter one E B F"), so they lose their marks; \u00e9, \u00f1, \u0142
    and the like are read as they are."""
    return "".join("".join(p for p in unicodedata.normalize("NFD", c) if not unicodedata.combining(p))
                   if "\u1e00" <= c <= "\u1eff" else c for c in unicodedata.normalize("NFC", text))


def text_chunks(text: str) -> list:
    """Paragraphs (blank-line or newline separated), each cut into sentence
    chunks. Empty pieces are dropped."""
    out = []
    for para in re.split(r"\n+", text or ""):
        para = " ".join(para.split())
        if para:
            out.extend(kpipeline_chunks(para))
    return out


# --------------------------------------------------------------------------- #
# Voices: one npz derived from the voice files, named by the digest of the set
# --------------------------------------------------------------------------- #
def _voice_files(voices_dir: Path) -> list:
    try:
        names = sorted(n for n in os.listdir(voices_dir) if n.endswith((".bin", ".pt")))
    except OSError:
        return []
    return [Path(voices_dir) / n for n in names]


def voices_digest(voices_dir: Path) -> str:
    """Short digest of the voice set (names, sizes, mtimes). A changed set gives
    a new npz file name, never a replace-in-place (Windows refuses
    ``os.replace`` onto a file a live session holds open)."""
    h = hashlib.sha256()
    for path in _voice_files(voices_dir):
        st = path.stat()
        h.update(("%s:%d:%d\n" % (path.name, st.st_size, st.st_mtime_ns)).encode("utf-8"))
    return h.hexdigest()[:16]


def _read_voice(path: Path):
    import numpy as np

    if path.suffix == ".bin":
        arr = np.fromfile(str(path), dtype="<f4")
        if arr.size != VOICE_ELEMENTS:
            raise ValueError("expected %d float32 values, found %d" % (VOICE_ELEMENTS, arr.size))
        return arr.reshape(510, 1, 256).astype(np.float32)
    try:
        import torch  # only for an OTR install's .pt voices; never required
    except ImportError as exc:
        raise ValueError("a .pt voice needs torch; use the .bin voice files instead") from exc
    tensor = torch.load(str(path), map_location="cpu", weights_only=True)
    arr = np.asarray(tensor.numpy() if hasattr(tensor, "numpy") else tensor, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (1, 256):
        raise ValueError("unexpected voice shape %r (want (N, 1, 256))" % (arr.shape,))
    return arr


def ensure_voices_npz(voices_dir: Path, table_dir: Path) -> Path:
    """The npz holding every readable voice under ``voices_dir``, built into
    ``table_dir`` when the digest-named file does not exist yet. Disk only.
    One unreadable voice is skipped and logged; it then fails by name if asked
    for. A ``.bin`` wins over a ``.pt`` of the same id."""
    import numpy as np

    files = _voice_files(voices_dir)
    if not files:
        raise BackendUnavailable("no Kokoro voice files (voices/*.bin) were found")
    target = Path(table_dir) / (_NPZ_PREFIX + voices_digest(voices_dir) + _NPZ_SUFFIX)
    if target.is_file():
        return target
    arrays: dict = {}
    for path in sorted(files, key=lambda p: p.suffix != ".bin"):
        voice_id = path.stem
        if voice_id in arrays:
            continue
        try:
            arrays[voice_id] = _read_voice(path)
        except Exception as exc:  # noqa: BLE001 -- one bad voice is not fatal
            log.warning("[DMM.voice] voice %s skipped for the ONNX table: %s", voice_id, exc)
    if not arrays:
        raise BackendUnavailable("no readable Kokoro voice files were found")
    Path(table_dir).mkdir(parents=True, exist_ok=True)
    tmp = Path("%s.%d.tmp" % (target, os.getpid()))
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, target)
    for old in Path(table_dir).glob(_NPZ_PREFIX + "*" + _NPZ_SUFFIX):
        if old != target:
            try:
                old.unlink()
            except OSError:
                pass  # a live session may still hold it
    log.info("[DMM.voice] ONNX voice table built: %d voices", len(arrays))
    return target


# --------------------------------------------------------------------------- #
# The backend
# --------------------------------------------------------------------------- #
class OnnxKokoroBackend:
    """kokoro-onnx over an onnxruntime session the pack builds itself.

    The session is built HERE with an explicit provider list, never through
    kokoro-onnx's own "every available provider" resolution, so a box that
    happens to carry onnxruntime-gpu from another pack does not try unqualified
    CUDA libraries for a voice.
    """

    def __init__(self, model_path, voices_npz, prefer_gpu: bool = False, threads=None):
        self.model_path = str(model_path)
        self.voices_npz = str(voices_npz)
        self.prefer_gpu = bool(prefer_gpu)
        self.providers = list(DEFAULT_ONNX_PROVIDERS)
        self.threads = int(threads or min(ONNX_THREAD_CAP, os.cpu_count() or 1))
        self.providers_active: list = []
        self._session = None
        self._kokoro = None

    def load(self) -> None:
        if self._kokoro is not None:
            return
        try:
            import onnxruntime as ort
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise BackendUnavailable("Kokoro voice needs kokoro-onnx: %s" % INSTALL_HINT) from exc
        available = list(ort.get_available_providers())
        gpu = self.prefer_gpu and GPU_ONNX_PROVIDERS[0] in available
        self.providers = list(GPU_ONNX_PROVIDERS if gpu else DEFAULT_ONNX_PROVIDERS)
        # phonemizer warns "words count mismatch" for every line kokoro-onnx
        # hands it, by design of its punctuation handling; it is not a defect.
        logging.getLogger("phonemizer").setLevel(logging.ERROR)
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        session = self._open_session(ort, options)
        self._kokoro = Kokoro.from_session(session, self.voices_npz)
        self._session = session
        self.providers_active = list(session.get_providers())

    def _open_session(self, ort, options):
        """A GPU pick that cannot open falls back to CPU and says so once."""
        if GPU_ONNX_PROVIDERS[0] not in self.providers:
            return ort.InferenceSession(self.model_path, sess_options=options, providers=self.providers)
        try:
            session = ort.InferenceSession(self.model_path, sess_options=options, providers=self.providers)
        except Exception as exc:  # noqa: BLE001 -- any GPU failure degrades to CPU
            reason = "%s: %s" % (type(exc).__name__, exc)
        else:
            if GPU_ONNX_PROVIDERS[0] in session.get_providers():
                return session
            reason = "onnxruntime opened the session without CUDA"
        log.warning("[DMM.voice] ONNX on CUDA did not start (%s); voicing on CPU", reason[:300])
        self.providers = list(DEFAULT_ONNX_PROVIDERS)
        return ort.InferenceSession(self.model_path, sess_options=options, providers=self.providers)

    def voice_ids(self) -> list:
        return list(self._kokoro.get_voices()) if self._kokoro is not None else []

    def synthesize(self, text: str, voice_id: str, speed: float):
        """Text -> mono float32 samples at 24 kHz. Sentence-chunked; chunks are
        joined with a sentence pause of silence."""
        import numpy as np

        if self._kokoro is None:
            raise RuntimeError("ONNX backend not loaded")
        if voice_id not in self.voice_ids():
            raise BackendUnavailable(
                "voice %r is not in the Kokoro voice table (its file was missing or "
                "unreadable when the table was built)" % voice_id)
        gap = np.zeros(int(SAMPLE_RATE * CHUNK_GAP_S), dtype=np.float32)
        segments = []
        lang = lang_for_voice(voice_id)

        def sounds(words: str) -> str:
            return self._kokoro.tokenizer.phonemize(speakable(words), lang)

        for chunk in text_chunks(text):
            said = phonemes(chunk, sounds)
            samples, rate = self._kokoro.create(
                said or speakable(chunk), voice=voice_id, speed=float(speed), lang=lang,
                is_phonemes=bool(said), **ONNX_CREATE_KWARGS)
            if int(rate) != SAMPLE_RATE:
                raise RuntimeError("kokoro-onnx returned %r Hz, expected %d" % (rate, SAMPLE_RATE))
            if segments:
                segments.append(gap)
            segments.append(np.asarray(samples, dtype=np.float32).reshape(-1))
        if not segments:
            raise ValueError("there is no text to voice")
        return np.concatenate(segments) if len(segments) > 1 else segments[0]

    def close(self) -> None:
        # InferenceSession has no close(); dropping the references is the unload.
        self._kokoro = None
        self._session = None
        try:
            import gc

            gc.collect()
        except Exception as exc:  # noqa: BLE001 -- teardown must never raise
            log.debug("[DMM.voice] gc after unload failed: %s", exc)
