"""Float32 WAV files with the standard library and numpy only.

``wave`` in the standard library writes integer PCM only; DMM keeps narration
as 32-bit float (WAVE_FORMAT_IEEE_FLOAT) so nothing is clipped or dithered
before the final AAC encode. ffmpeg reads these files natively.
"""
from __future__ import annotations

import os
import struct

WAVE_FORMAT_IEEE_FLOAT = 3


def write_float_wav(path, samples, sample_rate: int) -> float:
    """Write ``samples`` (shape ``[T]`` or ``[T, C]``) as float32 WAV.

    Written to a temporary name and renamed into place, so a reader never sees
    half a file. Returns the duration in seconds.
    """
    import numpy as np

    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2:
        raise ValueError("samples must be [T] or [T, C], got shape %r" % (data.shape,))
    frames, channels = data.shape
    payload = np.ascontiguousarray(data).astype("<f4").tobytes()
    block_align = channels * 4
    header = b"".join([
        b"RIFF", struct.pack("<I", 4 + (8 + 18) + (8 + 4) + (8 + len(payload))), b"WAVE",
        b"fmt ", struct.pack("<IHHIIHHH", 18, WAVE_FORMAT_IEEE_FLOAT, channels, int(sample_rate),
                             int(sample_rate) * block_align, block_align, 32, 0),
        b"fact", struct.pack("<II", 4, frames),
        b"data", struct.pack("<I", len(payload)),
    ])
    path = str(path)
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "wb") as fh:
        fh.write(header)
        fh.write(payload)
    os.replace(tmp, path)
    return frames / float(sample_rate)


def read_float_wav(path):
    """(samples, rate) of a file written by :func:`write_float_wav`, the first channel only."""
    import numpy as np

    with open(str(path), "rb") as fh:
        raw = fh.read()
    if raw[:4] != b"RIFF" or raw[8:16] != b"WAVEfmt " or struct.unpack("<H", raw[20:22])[0] != WAVE_FORMAT_IEEE_FLOAT:
        raise ValueError("not a float WAV file")
    channels, rate = struct.unpack("<HI", raw[22:28])
    at = 12
    while raw[at:at + 4] != b"data":
        at += 8 + struct.unpack("<I", raw[at + 4:at + 8])[0]
        if at + 8 > len(raw):
            raise ValueError("no sound in the WAV file")
    size = struct.unpack("<I", raw[at + 4:at + 8])[0]
    if at + 8 + size > len(raw):
        raise ValueError("the WAV file is cut off")
    return np.frombuffer(raw[at + 8:at + 8 + size], dtype="<f4")[::channels], rate


def wav_seconds(path):
    """Duration of a WAV file from its header, or None when it cannot be read.
    Walks the RIFF chunks, so any PCM or float WAV is read, not only ours."""
    try:
        with open(str(path), "rb") as fh:
            head = fh.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            byte_rate = None
            while True:
                chunk = fh.read(8)
                if len(chunk) < 8:
                    return None
                cid, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
                if cid == b"fmt ":
                    fmt = fh.read(size)
                    byte_rate = struct.unpack("<I", fmt[8:12])[0]
                    if size % 2:
                        fh.read(1)
                elif cid == b"data":
                    if not byte_rate:
                        return None
                    return size / float(byte_rate)
                else:
                    fh.seek(size + (size % 2), 1)
    except (OSError, struct.error):
        return None
