"""Kokoro voice: missing files fail by name, offline helpers behave."""
from __future__ import annotations

import pytest

from dmm import paths
from dmm.voice import kokoro
from dmm.voice.backend import kpipeline_chunks, lang_for_voice, text_chunks


@pytest.fixture
def state(tmp_path, monkeypatch):
    paths.set_state_dir_for_tests(tmp_path / "state")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    yield tmp_path / "state"
    paths.set_state_dir_for_tests(None)


def test_speak_names_missing_model_and_provision_command(state):
    with pytest.raises(kokoro.KokoroFilesMissing) as info:
        kokoro.speak("Hello there.", "af_heart", 1.0)
    message = str(info.value)
    assert "onnx/model.onnx" in message
    assert "python scripts/dmm_provision.py" in message
    assert str(state) not in message  # folders are redacted


def test_speak_names_missing_voice(state):
    model = state / "models" / "kokoro" / "onnx" / "model.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"stub")
    with pytest.raises(kokoro.KokoroFilesMissing) as info:
        kokoro.speak("Hello there.", "bm_george", 1.0)
    assert "voices/bm_george.bin" in str(info.value)
    assert "python scripts/dmm_provision.py" in str(info.value)


def test_voice_id_must_be_a_bare_name(state):
    with pytest.raises(ValueError):
        kokoro.speak("Hello.", "../../etc/x", 1.0)


def test_speed_range(state):
    with pytest.raises(ValueError):
        kokoro.speak("Hello.", "af_heart", 3.0)


def test_node_dropdown_matches_engine_list():
    from dmm.nodes.voice import VOICE_CHOICES

    assert tuple(VOICE_CHOICES) == kokoro.ENGLISH_VOICES
    assert len(VOICE_CHOICES) == 28


def test_chunking_keeps_sentences_together():
    text = " ".join(["This is sentence number %d." % i for i in range(60)])
    chunks = kpipeline_chunks(text)
    assert all(len(c) <= 400 for c in chunks)
    assert " ".join(chunks).replace("  ", " ") == text
    assert text_chunks("One.\n\nTwo.") == ["One.", "Two."]


def test_lang_follows_voice():
    assert lang_for_voice("bf_emma") == "en-gb"
    assert lang_for_voice("af_heart") == "en-us"


def test_float_wav_roundtrip(tmp_path):
    np = pytest.importorskip("numpy")
    from dmm.voice.wav import wav_seconds, write_float_wav

    out = tmp_path / "x.wav"
    seconds = write_float_wav(out, np.zeros(24000 * 2, dtype=np.float32), 24000)
    assert seconds == 2.0
    assert abs(wav_seconds(out) - 2.0) < 1e-9


def test_voice_table_from_bin_files(tmp_path):
    np = pytest.importorskip("numpy")
    from dmm.voice.backend import ensure_voices_npz

    voices = tmp_path / "voices"
    voices.mkdir()
    np.arange(510 * 256, dtype="<f4").tofile(voices / "af_heart.bin")
    (voices / "af_broken.bin").write_bytes(b"\0" * 12)
    table = ensure_voices_npz(voices, tmp_path / "table")
    with np.load(table) as npz:
        assert list(npz.keys()) == ["af_heart"]
        assert npz["af_heart"].shape == (510, 1, 256)
    assert ensure_voices_npz(voices, tmp_path / "table") == table
