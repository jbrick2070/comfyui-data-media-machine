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
    assert "get_models.py" in message and "340 MB" in message
    assert str(state) not in message  # folders are redacted


def test_speak_names_missing_voice(state):
    model = state / "models" / "kokoro" / "onnx" / "model.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"stub")
    with pytest.raises(kokoro.KokoroFilesMissing) as info:
        kokoro.speak("Hello there.", "bm_george", 1.0)
    assert "voices/bm_george.bin" in str(info.value)
    assert "get_models.py" in str(info.value)


def test_a_missing_voice_is_said_when_run_is_pressed(state, monkeypatch):
    """ComfyUI asks VALIDATE_INPUTS first; the pictures would take a minute or two."""
    from importlib import util

    from dmm.nodes.voice import VOICE_CHOICES, DMMVoice

    here = {"kokoro_onnx"}
    find = util.find_spec
    monkeypatch.setattr(util, "find_spec", lambda name, *a: (name in here or None) if name == "kokoro_onnx" else find(name, *a))
    assert "340 MB" in DMMVoice.VALIDATE_INPUTS("af_heart")
    for rel in ("onnx/model.onnx", "voices/af_heart.bin", "voices/am_santa.bin"):
        (state / "models" / "kokoro" / rel).parent.mkdir(parents=True, exist_ok=True)
        (state / "models" / "kokoro" / rel).write_bytes(b"stub")
    assert DMMVoice.VALIDATE_INPUTS("am_santa") is True and DMMVoice.VALIDATE_INPUTS(None) is True
    assert "bm_lewis.bin" in DMMVoice.VALIDATE_INPUTS("bm_lewis") and "not in the list" in DMMVoice.VALIDATE_INPUTS("nobody")
    assert set(kokoro.ENGLISH_VOICES) == set(VOICE_CHOICES)
    (state / "models" / "kokoro" / "voices" / "af_heart.bin").unlink()
    assert DMMVoice.VALIDATE_INPUTS(None) is True, "another node chooses the voice: only the model has to be there"
    here.clear()
    assert "kokoro-onnx" in DMMVoice.VALIDATE_INPUTS("af_heart")


def test_the_voices_may_lie_in_another_cache_than_the_model(state, tmp_path, monkeypatch):
    """A shared cache that cannot be written holds the model; get_models.py put the voices in one that can."""
    from dmm import hf_cache

    hubs = [tmp_path / "mine", tmp_path / "shared"]
    monkeypatch.setattr(hf_cache, "hub_cache_dirs", lambda: hubs)
    snaps = [hub / ("models--" + kokoro.KOKORO_ONNX_REPO_ID.replace("/", "--")) / "snapshots" / "abc" for hub in hubs]
    for file in (snaps[0] / "voices" / "af_heart.bin", snaps[1] / "onnx" / "model.onnx"):
        file.parent.mkdir(parents=True)
        file.write_bytes(b"stub")
    assert kokoro.resolve_files("af_heart") == (snaps[1] / "onnx" / "model.onnx", snaps[0] / "voices")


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


def test_letters_the_voice_would_spell_out_lose_their_marks():
    """espeak reads the last letter of "Huế" as "letter one E B F"."""
    from dmm.voice.backend import speakable

    assert speakable("Sleep well, Hu\u1ebf. H\u1ed3 Ch\u00ed Minh, \u1e28ims.") == "Sleep well, Hue. Ho Ch\u00ed Minh, Hims."
    for name in ("Krak\u00f3w", "S\u00e3o Paulo", "Reykjav\u00edk", "Troms\u00f8", "Nuku\u02bbalofa", "\u041c\u043e\u0441\u043a\u0432\u0430"):
        assert speakable(name) == name


def _spell(text):
    """A stand-in for espeak: small letters, and the stand-in word in a fixed way."""
    return text.lower().replace("zebzob", "Z")


def test_known_names_are_said_right_and_the_rest_stays():
    from dmm.voice.names import SOUNDS, phonemes

    assert phonemes("Joulupukki lands in Krak\u00f3w. Sleep well, Hu\u1ebf.", _spell) == \
        "%s lands in %s. sleep well, %s." % (SOUNDS["Joulupukki"], SOUNDS["Krakow"], SOUNDS["Hu\u1ebf"])
    assert phonemes("La Befana's broom, \u0141\u00f3d\u017a and Xi\u2019an", _spell) == \
        "%s's broom, %s and %s" % (SOUNDS["La Befana"], SOUNDS["Lodz"], SOUNDS["Xi'an"])


def test_words_that_only_look_like_names_are_left_alone():
    from dmm.voice.names import phonemes

    for text in ("The Hue of a Male bird.", "Santa Feast, Pune-like Punes, Kyotos", "", "Lyons"):
        assert phonemes(text, _spell) is None or "Pune" in text
    assert phonemes("Lyons and Puneville", _spell) is None
    # When the stand-in cannot be found again, the sentence is read as before.
    assert phonemes("This is Kyoto.", lambda text: text.lower() if "." in text else "?") is None


def test_the_sounds_are_ones_the_voice_knows():
    vocab = pytest.importorskip("kokoro_onnx.config").DEFAULT_VOCAB
    from dmm.voice.names import SOUNDS

    for name, sounds in SOUNDS.items():
        assert all(c in vocab for c in sounds), name
        assert "\u02c8" in sounds, name + " has no stress"
