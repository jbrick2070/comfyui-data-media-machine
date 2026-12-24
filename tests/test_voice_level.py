"""Every report is equally loud, at the level of YouTube, whatever the voice says."""
from __future__ import annotations

import subprocess

import numpy as np
import pytest

from dmm._shared.ffmpeg import resolve_ffmpeg
from dmm.assemble import mux
from dmm.voice import level
from dmm.voice.wav import write_float_wav

RATE = 24000


def _voice(seconds: float = 8.0, loud: float = 0.1, spike: float = 0.0, seed: int = 0):
    """Syllables with pauses, and one sharp consonant when asked."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    x = loud * sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) / n for n, f in enumerate((140, 420, 1300, 3100), 1))
    x *= np.clip(np.sin(2 * np.pi * 2.5 * t), 0, 1) * (np.sin(2 * np.pi * 0.2 * t) > -0.5)
    if spike:
        x[RATE: RATE + 40] += spike * np.hanning(40)
    return x.astype(np.float32)


def _ffmpeg_lufs(path) -> tuple[float, float]:
    text = subprocess.run([resolve_ffmpeg(), "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a", "-af", "ebur128=peak=true", "-f", "null", "-"],
                          capture_output=True, text=True, check=True).stderr
    end = text[text.rindex("Summary:"):]
    return float(end.split("I:")[1].split()[0]), float(end.split("Peak:")[1].split()[0])


@pytest.mark.parametrize("spike", [0.0, 0.8])
def test_one_sharp_consonant_does_not_make_a_report_quiet(tmp_path, spike):
    out = level.even(_voice(spike=spike), RATE)
    write_float_wav(tmp_path / "v.wav", out, RATE)
    subprocess.run(mux.audio_command(resolve_ffmpeg(), tmp_path / "v.wav", None, 8.5, tmp_path / "a.wav"), check=True)
    lufs, peak = _ffmpeg_lufs(tmp_path / "a.wav")
    assert abs(lufs + 14) < 0.3 and peak < -0.9, (lufs, peak)


@pytest.mark.parametrize("loud", [0.01, 0.3])
def test_the_measure_agrees_with_ffmpeg(tmp_path, loud):
    write_float_wav(tmp_path / "v.wav", _voice(loud=loud, seed=3), RATE)
    assert abs(level.loudness(_voice(loud=loud, seed=3), RATE) - _ffmpeg_lufs(tmp_path / "v.wav")[0]) < 0.15


def test_a_loud_music_bed_does_not_overload_the_report(tmp_path):
    write_float_wav(tmp_path / "v.wav", level.even(_voice(), RATE), RATE)
    t = np.arange(3 * RATE) / RATE
    write_float_wav(tmp_path / "m.wav", 0.98 * np.sign(np.sin(2 * np.pi * 220 * t)), RATE)
    subprocess.run(mux.audio_command(resolve_ffmpeg(), tmp_path / "v.wav", tmp_path / "m.wav", 8.5, tmp_path / "a.wav"), check=True)
    raw = subprocess.run([resolve_ffmpeg(), "-v", "error", "-i", str(tmp_path / "a.wav"), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    assert np.abs(np.frombuffer(raw, "<f4")).max() <= mux.LOUDEST + 0.01


def _mixed(tmp_path, voice, music=None, seconds=1.0, music_rate=RATE):
    """The finished sound as [samples, 2] at 48 kHz."""
    write_float_wav(tmp_path / "v.wav", voice, RATE)
    if music is not None:
        write_float_wav(tmp_path / "m.wav", music, music_rate)
    subprocess.run(mux.audio_command(resolve_ffmpeg(), tmp_path / "v.wav", tmp_path / "m.wav" if music is not None else None, seconds,
                                     tmp_path / "a.wav"), check=True)
    raw = subprocess.run([resolve_ffmpeg(), "-v", "error", "-i", str(tmp_path / "a.wav"), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2)


@pytest.mark.parametrize("music", [None, np.zeros(RATE // 2, np.float32)])
def test_the_limiter_moves_no_word_and_cuts_none_off(tmp_path, music):
    clicks = np.zeros(RATE, np.float32)
    clicks[[1200, 23976]] = 0.5
    out = np.abs(_mixed(tmp_path, clicks, music)[:, 0])
    assert len(out) == 48000
    assert abs(int(out[:24000].argmax()) - 2400) <= 2 and abs(int(out[24000:].argmax()) + 24000 - 47952) <= 2
    assert out[24000:].max() > 0.3


def test_a_peak_that_comes_up_at_another_sample_rate_is_not_cut(tmp_path):
    x = _voice(2.0, loud=0.03)
    x[RATE: RATE + 2] = 0.8
    assert np.abs(_mixed(tmp_path, level.even(x, RATE), seconds=2.0)).max() <= mux.LOUDEST + 0.01


def test_the_music_plays_to_the_end(tmp_path):
    for _ in range(8):                                             # the last third was missing in most runs, not in all
        out = _mixed(tmp_path, np.zeros(RATE, np.float32), np.full(4000, 0.5, np.float32), music_rate=8000)
        assert np.abs(out[-4800:-2400]).min() > 0.001


def test_peaks_are_held_back_smoothly_and_nothing_else_is_touched():
    x = _voice(spike=1.5)
    y = level.hold_back(x, RATE)
    assert len(y) == len(x) and np.abs(y).max() <= level.CEILING + 1e-6
    far = np.abs(np.arange(len(x)) - RATE) > RATE // 8
    assert np.array_equal(x[far], y[far])                          # an eighth of a second away it is the same sound
    gain = (y / np.where(np.abs(x) < 1e-3, np.nan, x))[RATE - 1500: RATE + 1500]
    gain = gain[~np.isnan(gain)]
    assert np.nanmax(np.abs(np.diff(gain))) < 0.06                 # no click
    quiet = _voice(loud=0.02)
    assert np.array_equal(level.hold_back(quiet, RATE), quiet)


@pytest.mark.parametrize("x", [np.zeros(0), np.zeros(RATE), np.full(100, 0.2), np.full(RATE, 1e-6), _voice(0.3)])
def test_silence_and_a_single_word_do_not_stop_it(x):
    y = level.even(x, RATE)
    if len(x) and np.abs(x).max() < 0.001:
        assert np.array_equal(y, np.asarray(x, np.float32))        # silence is not turned up to a hiss
    assert len(y) == len(x) and np.isfinite(y).all() and (not len(y) or np.abs(y).max() <= level.CEILING + 1e-6)


def test_broken_sound_is_refused_and_not_kept():
    x = _voice(1.0)
    x[500] = np.inf
    with pytest.raises(ValueError, match="broken samples"):
        level.even(x, RATE)


def test_a_long_narration_is_measured_like_a_short_one():
    x = _voice(8.0, seed=5)
    assert level.loudness(np.tile(x, 20), RATE) == pytest.approx(level.loudness(x, RATE), abs=0.1)
