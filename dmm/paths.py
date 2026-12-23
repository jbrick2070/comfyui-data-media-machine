"""Where DMM keeps its files.

Pack state, caches, logs and intermediate media live in ComfyUI's system user
directory (``folder_paths.get_system_user_directory("data_media_machine")``),
which ComfyUI does not serve at /view. Only the finished report goes to
output/. Outside ComfyUI (tests, scripts) a folder can be set with
``set_state_dir_for_tests``; otherwise a ``.dmm_state`` folder next to this
package is used.
"""
from __future__ import annotations

import re
from pathlib import Path

_PACK_NAME = "data_media_machine"
_override: Path | None = None


def set_state_dir_for_tests(path: str | Path | None) -> None:
    """Point the state dir somewhere else (tests and scripts only)."""
    global _override
    _override = Path(path) if path is not None else None


def state_dir() -> Path:
    if _override is not None:
        base = _override
    else:
        try:
            import folder_paths  # type: ignore  # provided by ComfyUI

            base = Path(folder_paths.get_system_user_directory(_PACK_NAME))
        except Exception:
            base = Path(__file__).resolve().parents[1] / ".dmm_state"
    base.mkdir(parents=True, exist_ok=True)
    return base


def sub_dir(*parts: str) -> Path:
    p = state_dir().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def output_dir() -> Path:
    """ComfyUI's output folder (finished reports only)."""
    if _override is not None:
        p = _override / "output"
    else:
        try:
            import folder_paths  # type: ignore

            p = Path(folder_paths.get_output_directory())
        except Exception:
            p = state_dir() / "output"
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_rel(path: str | Path) -> str:
    """Path relative to the state dir, with forward slashes, for records."""
    return Path(path).resolve().relative_to(state_dir().resolve()).as_posix()


def from_rel(rel: str) -> Path:
    """Resolve a record path; refuses anything that escapes the state dir."""
    base = state_dir().resolve()
    p = (base / rel).resolve()
    if base != p and base not in p.parents:
        raise ValueError("path escapes the DMM state folder")
    return p


_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|/)(?:[^\s'\"<>|]+[\\/])+[^\s'\"<>|]*")


def redact(text: str) -> str:
    """Replace absolute paths in a message with <path>/name, so logs and
    errors never carry a user name or folder layout."""
    def _one(m: re.Match) -> str:
        tail = re.split(r"[\\/]", m.group(0).rstrip("\\/"))[-1]
        return "<path>/" + tail if tail else "<path>"
    return _PATH_RE.sub(_one, str(text))
