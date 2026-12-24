"""Acceptance checks a report must pass before it is published.

Modelled on Old-Time Radio's acceptance grading: compare what was promised
(the shot list) with what was produced (the clips and the final file) and
refuse on any mismatch that would mislead a viewer.
"""
from __future__ import annotations

from .contracts import (CAMERA_LABELS, GENERATED_LABELS, MAP_LABELS, SATELLITE_LABEL, SRC_CAMERA, SRC_GENERATED, SRC_MAP,
                        SRC_SATELLITE, SRC_SYNTHETIC, SYNTHETIC_LABELS)


class AcceptanceError(ValueError):
    pass


def clip_problems(clips: list[dict]) -> list[str]:
    """Problems with clips that are about to be muxed (after the overlay)."""
    out = []
    if not clips:
        return ["there are no clips"]
    for c in clips:
        sid = c.get("shot_id", "?")
        kind = c.get("source_kind")
        label = c.get("label") or ""
        if kind not in (SRC_CAMERA, SRC_SATELLITE, SRC_SYNTHETIC, SRC_MAP, SRC_GENERATED):
            out.append(f"{sid}: unknown source kind {kind!r}")
        if kind == SRC_SYNTHETIC and label not in SYNTHETIC_LABELS:
            out.append(f"{sid}: synthetic shot without the synthetic label")
        if kind == SRC_SATELLITE and not label.startswith(SATELLITE_LABEL):
            out.append(f"{sid}: satellite shot without the satellite label")
        if kind == SRC_MAP and label not in MAP_LABELS:
            out.append(f"{sid}: map animation without the map label")
        if kind == SRC_GENERATED and label not in GENERATED_LABELS:
            out.append(f"{sid}: generated picture without the AI label")
        if kind == SRC_CAMERA and not label.startswith(CAMERA_LABELS):
            out.append(f"{sid}: camera shot without its camera label")
        if not c.get("label_burned"):
            out.append(f"{sid}: label was not burned into the picture")
    return out


def check_clips(clips: list[dict]) -> None:
    problems = clip_problems(clips)
    if problems:
        raise AcceptanceError("report refused: " + "; ".join(problems))


def manifest_problems(manifest: dict) -> list[str]:
    """Problems with a finished report's manifest (no absolute paths, every
    non-camera clip declared as such)."""
    import json
    import re

    out = []
    text = json.dumps(manifest)
    if re.search(r"(?:[A-Za-z]:\\\\|/home/|/Users/|\\\\Users\\\\)", text):
        out.append("manifest contains an absolute path")
    for c in manifest.get("clips", []):
        if c.get("source_kind") == SRC_SYNTHETIC and c.get("label") not in SYNTHETIC_LABELS:
            out.append(f"{c.get('shot_id', '?')}: synthetic clip not labelled in the manifest")
        if c.get("source_kind") == SRC_MAP and c.get("label") not in MAP_LABELS:
            out.append(f"{c.get('shot_id', '?')}: map animation not labelled in the manifest")
        if c.get("source_kind") == SRC_GENERATED and c.get("label") not in GENERATED_LABELS:
            out.append(f"{c.get('shot_id', '?')}: generated picture not labelled in the manifest")
    return out
