"""How loud a voice sounds, and the same loudness for every report.

A clip set by its highest peak is as loud as one sharp "p" lets it be: 52 reports made on
December 24, 2026 were up to 5.6 dB apart. This measures loudness the way broadcasters and
video sites do (ITU-R BS.1770, in LUFS) and holds back the few peaks that stand out.
"""
from __future__ import annotations

import math

#: One channel of a narration. Played on the two channels of a report that makes -14, the
#: level at which YouTube and others play everything.
VOICE_LUFS = -17.0
#: No sample is larger; AAC adds up to half a decibel to that.
CEILING = 0.87
_SILENT = 0.003                    # a peak below -50 dB is no voice
_HOLD_MS = 20                      # longer than a pitch period, so that the gain does not follow the voice


def _k_weighting(freqs, rate: int):
    """What the ear hears of each frequency: a shelf that lifts the treble, then a low cut."""
    import numpy as np

    z = np.exp(-2j * np.pi * freqs / rate)
    k, q, gain = math.tan(math.pi * 1681.974450955533 / rate), 0.7071752369554196, 10 ** (3.999843853973347 / 20)
    half = gain ** 0.4996667741545416
    shelf = ((gain + half * k / q + k * k) + 2 * (k * k - gain) * z + (gain - half * k / q + k * k) * z * z) / (
        (1 + k / q + k * k) + 2 * (k * k - 1) * z + (1 - k / q + k * k) * z * z)
    k, q = math.tan(math.pi * 38.13547087602444 / rate), 0.5003270373238773
    a0 = 1 + k / q + k * k
    low_cut = (1 - 2 * z + z * z) / (1 + 2 * (k * k - 1) / a0 * z + (1 - k / q + k * k) / a0 * z * z)
    return shelf * low_cut


def loudness(samples, rate: int) -> float | None:
    """The loudness of one channel in LUFS, None when there is nothing to hear."""
    import numpy as np

    x = np.asarray(samples).reshape(-1)
    step = rate // 10
    if x.size < 4 * step:
        return None
    lead, part = 10 * step, 600 * step                        # a minute at a time, after the second before it
    size = 2 * lead + part                                    # and a second of silence, so that the end does not wrap round
    ear = _k_weighting(np.fft.rfftfreq(size, 1 / rate), rate)
    tenths = []
    for at in range(0, x.size // step * step, part):
        before = min(at, lead)
        piece = x[at - before: at + part].astype(np.float64)
        heard = np.fft.irfft(np.fft.rfft(piece, size) * ear, size)[before: piece.size]
        tenths.append(np.square(heard[: heard.size // step * step]).reshape(-1, step).mean(axis=1))
    tenths = np.concatenate(tenths)
    blocks = np.convolve(tenths, np.full(4, 0.25), "valid")   # 400 ms, a new one every 100 ms

    def lufs(power) -> float:
        return -0.691 + 10 * math.log10(power)
    loud = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]        # pauses do not count
    if not loud.size:
        return None
    loud = loud[loud > loud.mean() / 10]
    return lufs(float(loud.mean()))


def hold_back(samples, rate: int, ceiling: float = CEILING):
    """The same sound with no peak above the ceiling: the gain dips smoothly around each one."""
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not x.size or float(np.abs(x).max()) <= ceiling:
        return x
    step = max(1, rate // 1000)
    count = -(-x.size // step)
    peaks = np.abs(np.pad(x, (0, count * step - x.size))).reshape(count, step).max(axis=1)
    need = np.minimum(1.0, ceiling / np.maximum(peaks, 1e-9))
    wide = np.pad(need, 2 * _HOLD_MS + 1, constant_values=1.0)
    least = np.lib.stride_tricks.sliding_window_view(wide, 2 * _HOLD_MS + 3).min(axis=1)
    gain = np.convolve(least, np.full(2 * _HOLD_MS + 1, 1 / (2 * _HOLD_MS + 1)), "valid")
    at = (np.arange(gain.size) - (gain.size - count) / 2 + 0.5) * step
    return np.clip(x * np.interp(np.arange(x.size) + 0.5, at, gain).astype(np.float32), -ceiling, ceiling)


def even(samples, rate: int, target: float = VOICE_LUFS, ceiling: float = CEILING):
    """The voice at the target loudness. A sound too short to measure is set by its peak,
    and silence stays silence."""
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError("the voice has broken samples in it (not a number)")
    peak = float(np.abs(x).max()) if x.size else 0.0
    now = loudness(x, rate) if peak > _SILENT else None
    if now is None:
        return x / peak * ceiling if peak > _SILENT else x
    gain, out = 0.0, x
    for _ in range(4):                                        # holding back peaks takes a little loudness away
        gain += target - now
        out = hold_back(x * np.float32(10 ** (gain / 20)), rate, ceiling)
        now = loudness(out, rate)
        if now is None or abs(now - target) < 0.05:
            break
    return out


__all__ = ["loudness", "hold_back", "even", "VOICE_LUFS", "CEILING"]
