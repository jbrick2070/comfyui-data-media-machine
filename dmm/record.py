"""Run records: each stage writes a small JSON file, so a report can be
replayed or inspected without refetching. Records live in the DMM state dir
(never output/), hold no absolute paths, and are named by stage.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import paths


def new_run_id(place_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", place_name.lower()).strip("-")[:32] or "place"
    return time.strftime("%Y%m%d-%H%M%S") + "-" + slug


def run_dir(run_id: str) -> Path:
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-z0-9-]{1,32}", run_id or ""):
        raise ValueError("invalid run id")
    return paths.sub_dir("runs", run_id)


def write_stage(run_id: str, stage: str, payload: dict) -> str:
    """Write ``<run>/<stage>.json``; returns the path relative to the state dir."""
    if not re.fullmatch(r"[a-z0-9_]{1,32}", stage):
        raise ValueError("invalid stage name")
    target = run_dir(run_id) / f"{stage}.json"
    tmp = target.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False, sort_keys=True, default=str)
    tmp.replace(target)
    return paths.to_rel(target)


def read_stage(run_id: str, stage: str) -> dict:
    with open(run_dir(run_id) / f"{stage}.json", encoding="utf-8") as fh:
        return json.load(fh)
