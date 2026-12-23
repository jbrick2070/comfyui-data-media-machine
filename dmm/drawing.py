"""Draw the pictures of a clip with several helper processes.

Drawing is plain CPU work, and Python runs one thread of it at a time, so a
clip is shared between copies of ``draw_worker.py``. Each one draws every n-th
picture and writes the raw pixels to its pipe; this side reads them in order.
If a helper cannot start or stops early, the rest is drawn here instead.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

from . import paths

log = logging.getLogger("DMM.drawing")

MAX_HELPERS = 8
#: Under this many pictures, starting helpers takes longer than drawing.
FEW = 12
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


class HelperStopped(RuntimeError):
    pass


def helper_count(count: int) -> int:
    return 0 if count < FEW else min(MAX_HELPERS, max(1, (os.cpu_count() or 2) // 2), count)


def _read(pipe, size: int) -> bytes:
    parts, left = [], size
    while left:
        part = pipe.read(left)
        if not part:
            raise HelperStopped("a drawing helper stopped early")
        parts.append(part)
        left -= len(part)
    return b"".join(parts)


def _from_helpers(job: dict, helpers: int):
    import tempfile

    from ._shared import proc

    order = json.dumps({"job": job, "state": str(paths.state_dir())}).encode("utf-8")
    # Started as a module of this folder's own "dmm", whatever name ComfyUI gave the pack.
    root = str(Path(__file__).resolve().parents[1])
    size = job["size"][0] * job["size"][1] * 3
    children = []
    with tempfile.TemporaryFile() as errors:
        try:
            for k in range(helpers):
                child = proc.popen([sys.executable, "-m", "dmm.draw_worker", str(k), str(helpers)], cwd=root,
                                   stdin=proc.PIPE, stdout=proc.PIPE, stderr=errors, creationflags=NO_WINDOW)
                children.append(child)
                child.stdin.write(order)
                child.stdin.close()
            for i in range(job["count"]):
                yield _read(children[i % helpers].stdout, size)
        except (HelperStopped, OSError) as exc:
            errors.seek(0)
            raise HelperStopped("%s: %s" % (exc, errors.read()[-400:].decode("utf-8", "replace"))) from exc
        finally:
            for child in children:
                child.stdout.close()
                child.kill()
                child.wait()


def pictures(job: dict, progress=None):
    """The raw RGB bytes of pictures 0 to ``job["count"] - 1``, in order."""
    from .day import painter

    done, helpers = 0, helper_count(job["count"])
    if helpers:
        try:
            for data in _from_helpers(job, helpers):
                yield data
                done += 1
                if progress:
                    progress(done)
        except HelperStopped as exc:
            log.warning("[DMM.drawing] drawing the rest in one process: %s", paths.redact(str(exc)))
    if done < job["count"]:
        draw = painter(job)
        for i in range(done, job["count"]):
            yield draw(i).convert("RGB").tobytes()
            if progress:
                progress(i + 1)
