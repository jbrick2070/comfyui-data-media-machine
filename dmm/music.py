"""A quiet ambient bed scored from the data (numpy only, no model, no MIDI).

Replaces v3.7's MIDI synth (which needed pretty_midi, mido and torch at
import). Mood follows the weather: a minor key for rain, night or storms, a
major key otherwise; warmer temperatures sit in a higher key; wind sets the
pace of a soft arpeggio. Deterministic for a given bundle and seed.
"""
from __future__ import annotations

import numpy as np

SR = 48000
_A4 = 440.0


def _hz(semitones_from_a4: float) -> float:
    return _A4 * 2 ** (semitones_from_a4 / 12)


def plan(weather: dict) -> dict:
    cond = (weather.get("condition") or "").lower()
    minor = weather.get("is_day") is False or any(w in cond for w in ("rain", "drizzle", "thunder", "fog", "snow"))
    temp = weather.get("temp_c")
    root = -21 + int(np.clip(((temp if temp is not None else 15) + 10) / 45 * 7, 0, 7))  # around C3..G3
    wind = weather.get("wind_kmh") or 10
    bpm = float(np.clip(56 + wind * 0.8, 56, 92))
    return {"minor": minor, "root": root, "bpm": bpm}


def _bells(out: np.ndarray, seconds: float, p: dict, progression: list, bar: float) -> None:
    """Santa mode: a celesta tune over the chords and sleigh bells on the beat, both quiet."""
    rng = np.random.default_rng(12)
    n, beat = len(out), bar / 4
    shake = np.arange(int(0.16 * SR)) / SR
    jingles = [sum(np.sin(2 * np.pi * f * (1 + rng.uniform(-0.01, 0.01)) * shake + rng.uniform(0, 6)) for f in (5230, 6170, 7440, 8620))
               * np.exp(-shake * 34) * np.minimum(1, shake * 900) for _ in range(5)]
    note = np.arange(int(1.5 * SR)) / SR
    for i, start in enumerate(np.arange(0, seconds, beat / 2)):
        a = int(start * SR)
        if i % 2 == 0 or i % 8 == 7:
            ring = jingles[i % 5][:n - a] * (0.011 if i % 4 == 0 else 0.007)
            out[a:a + len(ring), 0] += ring * 0.55
            out[a:a + len(ring), 1] += ring * 0.75
        step = (0, None, 1, 2, None, 1, 3, None)[i % 8]
        if step is None:
            continue
        chord = progression[int(start // bar) % 4]
        f = _hz(p["root"] + 24 + (chord[step % 3] + (12 if step == 3 else 0)))
        tone = (np.sin(2 * np.pi * f * note) + 0.35 * np.sin(2 * np.pi * 4 * f * note) * np.exp(-note * 9)) * np.exp(-note * 3.4)
        tone = tone[:n - a] * 0.030
        out[a:a + len(tone), 0] += tone * 0.6
        out[a:a + len(tone), 1] += tone * 0.4


def render(seconds: float, weather: dict, seed: int = 0, bells: bool = False) -> np.ndarray:
    """Stereo float32 [samples, 2] at 48 kHz, peak about -12 dBFS."""
    p = plan(weather)
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    third = 3 if p["minor"] else 4
    progression = [(0, third, 7), (5, 5 + third, 12), (-3 if p["minor"] else -5, 0, 4 if not p["minor"] else 3),
                   (7, 7 + (4 if not p["minor"] else 3), 14)]
    bar = 4 * 60 / p["bpm"]
    out = np.zeros((n, 2), dtype=np.float64)
    # pads: one chord per bar, slow attack and release, slightly detuned pair
    for i, start in enumerate(np.arange(0, seconds, bar)):
        a, b = int(start * SR), min(n, int((start + bar * 1.25) * SR))
        if a >= n:
            break
        seg = t[a:b] - start
        env = np.minimum(1, seg / (bar * 0.35)) * np.clip((bar * 1.25 - seg) / (bar * 0.4), 0, 1)
        for k, interval in enumerate(progression[i % 4]):
            f = _hz(p["root"] + interval)
            for side, det in ((0, -0.6), (1, 0.6)):
                out[a:b, side] += 0.05 * env * np.sin(2 * np.pi * (f + det) * seg + k)
    # arpeggio: soft plucks on the chord tones, sixteenth notes
    step = 60 / p["bpm"] / 2
    for j, start in enumerate(np.arange(0, seconds, step)):
        chord = progression[int(start // bar) % 4]
        f = _hz(p["root"] + 12 + chord[j % 3])
        a, b = int(start * SR), min(n, int((start + 0.9) * SR))
        if a >= n:
            break
        seg = t[a:b] - start
        tone = 0.03 * np.exp(-seg * 5) * np.sin(2 * np.pi * f * seg)
        pan = rng.uniform(0.3, 0.7)
        out[a:b, 0] += tone * (1 - pan)
        out[a:b, 1] += tone * pan
    if bells:
        _bells(out, seconds, p, progression, bar)
    fade = int(min(2.0, seconds / 4) * SR)
    if fade:
        ramp = np.linspace(0, 1, fade)
        out[:fade] *= ramp[:, None]
        out[-fade:] *= ramp[::-1, None]
    peak = np.abs(out).max() or 1.0
    return (out / peak * 0.25).astype(np.float32)


def write_bed(seconds: float, weather: dict, seed: int = 0, bells: bool = False) -> str:
    """Render and save under the state dir; returns the relative path."""
    import hashlib
    import json

    from . import paths
    from .voice.wav import write_float_wav

    digest = hashlib.sha256(json.dumps([seconds, seed, plan(weather), *([True] if bells else [])], sort_keys=True).encode("utf-8")).hexdigest()[:12]
    out = paths.sub_dir("assemble", "music") / f"bed_{digest}.wav"
    write_float_wav(out, render(seconds, weather, seed, bells), SR)
    return paths.to_rel(out)
