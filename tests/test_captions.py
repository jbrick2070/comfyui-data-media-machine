"""Captions: the narration as a .srt file, timed from the pauses in the voice."""
from __future__ import annotations

import re

import numpy as np
import pytest

from dmm import captions
from dmm.voice.wav import read_float_wav, write_float_wav

RATE = 24000


def _spoken(parts):
    """A voice made of (seconds of sound, seconds of pause after it)."""
    rng = np.random.default_rng(3)
    out = [np.zeros(int(0.3 * RATE))]
    for sound, pause in parts:
        out += [rng.normal(0, 0.2, int(sound * RATE)), rng.normal(0, 0.0004, int(pause * RATE))]
    return np.concatenate(out).astype(np.float32)


def test_sentences_end_where_a_reader_would_stop():
    assert captions.sentences("This is Sault Ste. Marie, Canada. It is noon.") == ["This is Sault Ste. Marie, Canada.", "It is noon."]
    assert len(captions.sentences("Come along, past Muzeum im. Emeryka Hutten-Czapskiego. Sleep well.")) == 2
    text = ('This is St. Moritz, Switzerland. It is Thursday, December 24, 2:01 PM local time.  The wind is 3.5 metres a '
            'second. "Sleep well!" Oslo waits. \u00d6rebro, too.')
    assert captions.sentences(text) == [
        "This is St. Moritz, Switzerland.", "It is Thursday, December 24, 2:01 PM local time.",
        "The wind is 3.5 metres a second.", '"Sleep well!"', "Oslo waits.", "\u00d6rebro, too."]
    assert captions.sentences("  ") == []


def test_every_sentence_gets_its_own_time():
    # The second sentence holds a breath at its comma, which must not end it.
    said = ["This is Oslo, Norway.", "It is cold, and there is snow on the ground tonight.", "Sleep well."]
    lines = captions.timed(" ".join(said), _spoken([(1.4, 0.5), (0.7, 0.2), (2.3, 0.5), (0.8, 0.2)]), RATE)
    assert [s for _a, _b, s in lines] == said
    starts, ends = [a for a, _b, _s in lines], [b for _a, b, _s in lines]
    assert starts == pytest.approx([0.3, 2.2, 5.9], abs=0.03) and ends == pytest.approx([1.7, 5.4, 6.7], abs=0.03)


def test_a_voice_without_pauses_is_shared_out_by_length():
    lines = captions.timed("One two three four. Five six seven eight.", _spoken([(4.0, 0.0)]), RATE)
    assert len(lines) == 2 and lines[0][1] == lines[1][0] == pytest.approx(2.3, abs=0.3) and lines[1][1] == pytest.approx(4.3, abs=0.03)
    assert captions.timed("", _spoken([(1.0, 0.0)]), RATE) == []


def test_captions_are_two_short_lines_at_a_time():
    long = ("Santa Claus is here on a visit, with nine reindeer, and if Nepal has a gift-bringer of its own we have not met yet, "
            "a scarf and one parcel that nobody has written a name on.")
    cards = captions.cards([(1.0, 9.0, long), (9.5, 10.5, "Sleep well.")])
    assert " ".join(" ".join(text.split("\n")) for _a, _b, text in cards) == long + " Sleep well."
    assert all(len(row) <= captions.LINE for _a, _b, text in cards for row in text.split("\n"))
    assert all(text.count("\n") <= 1 for _a, _b, text in cards)
    assert cards[0][0] == 1.0 and cards[-2][1] == pytest.approx(9.0) and all(a[1] <= b[0] + 1e-9 for a, b in zip(cards, cards[1:]))


def test_the_file_is_a_proper_srt(tmp_path):
    wav = tmp_path / "voice.wav"
    write_float_wav(wav, _spoken([(1.4, 0.5), (0.8, 0.3)]), RATE)
    assert read_float_wav(wav)[1] == RATE and len(read_float_wav(wav)[0]) == int(0.3 * RATE) + int(1.4 * RATE) + int(0.5 * RATE) + int(0.8 * RATE) + int(0.3 * RATE)
    assert captions.write_for(tmp_path / "report.mp4", "This is H\u00fa\u1ebf. Sleep well.", wav)
    text = (tmp_path / "report.srt").read_text(encoding="utf-8")
    assert text.startswith("1\n00:00:00,300 --> 00:00:0") and "\n\n2\n" in text and "H\u00fa\u1ebf" in text
    assert len(re.findall(r"\d\d:\d\d:\d\d,\d{3} --> \d\d:\d\d:\d\d,\d{3}", text)) == 2 and sorted(p.name for p in tmp_path.iterdir()) == ["report.srt", "voice.wav"]
    assert captions._clock(3661.0499) == "01:01:01,050"


def test_other_sound_files_are_refused(tmp_path):
    (tmp_path / "x.wav").write_bytes(b"RIFF" + b"\0" * 60)
    with pytest.raises(ValueError):
        read_float_wav(tmp_path / "x.wav")
    write_float_wav(tmp_path / "y.wav", _spoken([(1.0, 0.1)]), RATE)
    (tmp_path / "y.wav").write_bytes((tmp_path / "y.wav").read_bytes()[:20000])
    with pytest.raises(ValueError, match="cut off"):
        read_float_wav(tmp_path / "y.wav")


def test_other_sample_rates_keep_time():
    rng = np.random.default_rng(3)
    voice = np.concatenate([rng.normal(0, 0.2, 22050 * 30), np.zeros(11025), rng.normal(0, 0.2, 22050 * 30)]).astype(np.float32)
    (gap,), _first, last = captions.pauses(voice, 22050)
    assert gap == pytest.approx((30.0, 30.5), abs=0.02) and last == pytest.approx(60.5, abs=0.02)


def test_a_long_sentence_is_cut_where_a_reader_would_pause():
    def shown(text):
        return [" ".join(card[2].split("\n")) for card in captions.cards([(0.0, 5.0, text)])]

    assert shown("In French-speaking Switzerland, the presents come with P\u00e8re No\u00ebl, on Christmas Eve.") == [
        "In French-speaking Switzerland,", "the presents come with P\u00e8re No\u00ebl, on Christmas Eve."]
    assert captions.cards([(0.0, 5.0, "From sunset at 4:53 PM to sunrise at 8:16 AM there are about 15 hours to work in.")])[0][2].split("\n")[1].startswith("8:16 AM")
    for card in shown("Now we fly along the real streets of the old town and past the Statue of Nelson Mandela and the big College of Cape Town")[:-1]:
        assert card.split()[-1] not in ("the", "of", "and", "Nelson", "Cape")
