# Copied from ComfyUI-OldTimeRadio otr_hf_home_pin.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for DMM: kept the HF_HOME chooser only (no models-config scanner), env through dmm._shared.env, added offline() and hub_cache_dirs().
"""One Hugging Face cache folder for DMM, and no downloads from it at run time.

Stdlib only; nothing happens at import. Two jobs:

* :func:`pin_hf_home` chooses ONE ``HF_HOME`` before ``huggingface_hub`` is
  imported and sets it only when the operator has not. A value already in the
  process environment is always left alone. A candidate too long for the
  Windows path budget is logged with its length and never assigned.
* :func:`offline` is a context manager that sets ``HF_HUB_OFFLINE=1`` and
  ``TRANSFORMERS_OFFLINE=1`` for the duration of a local model load, then puts
  back whatever was there. DMM never fetches a model from a node; the
  ``get_models.py`` (or ``scripts/dmm_provision.py``) does that, once,
  outside ComfyUI.

The global offline switch is deliberately NOT flipped at start: other packs in
the same ComfyUI process may legitimately download, and a process-wide pin
would break them. DMM's own loads go through :func:`offline` instead.

Candidate order for HF_HOME, first qualifier wins (as in OTR):

1. Windows ``HKCU\\Environment\\HF_HOME`` when it fits the room.
2. Process ``HF_HUB_CACHE``, then ``HUGGINGFACE_HUB_CACHE``, same rule.
3. ``<comfy>/models/huggingface`` when not Windows, or it fits, or
   ``LongPathsEnabled=1``, and a write probe succeeds.
4. The user cache (``XDG_CACHE_HOME`` or ``~/.cache``, plus ``huggingface``)
   when it fits and a write probe succeeds.
5. None (leave HF_HOME unset).
"""
from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Iterator, Optional

from ._shared import env as dmm_env

log = logging.getLogger("data_media_machine.hf_cache")

_PACK = Path(__file__).resolve().parent.parent
#: What to type in the ComfyUI folder to fetch the voice.
GET_MODELS_COMMAND = "python custom_nodes/%s/get_models.py" % _PACK.name


def command_line(*parts: str) -> str:
    """A command to paste. Quotes only where they are needed: PowerShell takes a
    quoted program for a piece of text, unless an ampersand stands before it."""
    line = " ".join(str(p) if re.fullmatch(r"[\w:\\/.,+=-]+", str(p)) else '"%s"' % p for p in parts)
    return "& " + line if sys.platform == "win32" and line.startswith('"') else line


def exact_get_models_command(*options: str) -> str:
    """The same command with this computer's own Python and folder, for the log only."""
    return command_line(sys.executable, _PACK / "get_models.py", *options)


_UNSET = object()

#: The longest cache tail DMM asks for, in characters (Windows separators):
#: hub\models--Qwen--Qwen3.5-4B\snapshots\<40-char sha>\model.safetensors-00001-of-00002.safetensors
#: The Kokoro ONNX snapshot's longest file (voices\bf_isabella.bin) is 122.
LONGEST_HF_TAIL = 124
WINDOWS_PATH_BUDGET = 259
ROOM = WINDOWS_PATH_BUDGET - LONGEST_HF_TAIL - 1

OFFLINE_KNOBS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _registry_hf_home() -> Optional[str]:
    """HKCU\\Environment\\HF_HOME, or None. Never raises."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ) as key:
            value, _typ = winreg.QueryValueEx(key, "HF_HOME")
    except Exception:  # noqa: BLE001 -- a missing key is "not set"
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _long_paths_enabled() -> bool:
    """True when Windows' 260-character limit is lifted machine-wide. Never raises."""
    if sys.platform != "win32":
        return False
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return int(winreg.QueryValueEx(key, "LongPathsEnabled")[0]) == 1
    except Exception:  # noqa: BLE001 -- absent key = off
        return False


def _user_hf_cache() -> str:
    base = dmm_env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "huggingface")


def _write_probe(path: str) -> bool:
    """True when ``path`` can be created and a file written there. Never raises.
    The probe file is created exclusively under a unique name and only that
    file is removed."""
    probe = os.path.join(path, ".dmm_hf_write_probe_%d_%s" % (os.getpid(), uuid.uuid4().hex))
    try:
        os.makedirs(path, exist_ok=True)
        handle = open(probe, "x", encoding="ascii")
    except OSError:
        return False
    try:
        with handle:
            handle.write("ok")
        written = True
    except OSError:
        written = False
    try:
        os.remove(probe)
    except OSError:
        pass
    return written


def _comfy_models_adjacent() -> str:
    """``<comfy>/models/huggingface``: ComfyUI's models dir when it is loaded,
    else the folder three levels above this pack (custom_nodes/<pack>/dmm)."""
    try:
        import folder_paths  # type: ignore  # provided by ComfyUI

        return os.path.join(folder_paths.models_dir, "huggingface")
    except Exception:  # noqa: BLE001 -- outside ComfyUI
        return _models_beside(Path(__file__).resolve())


def _models_beside(here: Path) -> str:
    """``<comfy>/models/huggingface`` for this file at custom_nodes/<pack>/dmm/hf_cache.py."""
    return str(here.parents[min(3, len(here.parents) - 1)] / "models" / "huggingface")


def choose_hf_home(
    models_adjacent: str,
    room: int = ROOM,
    *,
    platform=_UNSET,
    registry_value=_UNSET,
    hub_cache=_UNSET,
    legacy_hub_cache=_UNSET,
    long_paths_enabled=_UNSET,
    user_cache=_UNSET,
    write_probe=_UNSET,
    log_fn=_UNSET,
) -> Optional[str]:
    """Return the HF_HOME to assign, or None to leave it unset.

    A too-long value is never returned. Keyword arguments default to the live
    machine; tests pass them so this stays callable without booting.
    """
    if platform is _UNSET:
        platform = sys.platform
    if registry_value is _UNSET:
        registry_value = _registry_hf_home() if platform == "win32" else None
    if hub_cache is _UNSET:
        hub_cache = dmm_env.get("HF_HUB_CACHE")
    if legacy_hub_cache is _UNSET:
        legacy_hub_cache = dmm_env.get("HUGGINGFACE_HUB_CACHE")
    if long_paths_enabled is _UNSET:
        long_paths_enabled = _long_paths_enabled()
    if user_cache is _UNSET:
        user_cache = _user_hf_cache()
    if write_probe is _UNSET:
        write_probe = _write_probe
    if log_fn is _UNSET:
        def log_fn(message):
            log.warning("%s", message)

    def fits(path: str) -> bool:
        return len(path) <= room

    def refuse(path: str, why: str) -> None:
        log_fn("DMM: refused HF_HOME candidate (%d characters): %s" % (len(path), why))

    if platform == "win32" and registry_value:
        if fits(registry_value):
            return registry_value
        refuse(registry_value, "longer than the %d-character room" % room)

    for label, value in (("HF_HUB_CACHE", hub_cache), ("HUGGINGFACE_HUB_CACHE", legacy_hub_cache)):
        if not value:
            continue
        if fits(value):
            return value
        refuse(value, "%s is longer than the %d-character room" % (label, room))

    if platform != "win32" or fits(models_adjacent) or long_paths_enabled:
        if write_probe(models_adjacent):
            return models_adjacent
        refuse(models_adjacent, "write probe failed")
    else:
        refuse(models_adjacent, "longer than the %d-character room and LongPathsEnabled is off" % room)

    if not fits(user_cache):
        refuse(user_cache, "longer than the %d-character room" % room)
    elif write_probe(user_cache):
        return user_cache
    else:
        refuse(user_cache, "write probe failed")

    log_fn("DMM: leaving HF_HOME unset; no candidate fit in %d characters" % room)
    return None


def pin_hf_home() -> Optional[str]:
    """Set HF_HOME once, before huggingface_hub is imported, unless the
    operator already did. Returns the value in effect. Never raises and never
    downloads anything."""
    current = dmm_env.get("HF_HOME")
    if current:
        return current
    try:
        chosen = choose_hf_home(_comfy_models_adjacent())
    except Exception as exc:  # noqa: BLE001 -- start-up must not die here
        log.warning("DMM: HF_HOME choice skipped: %s", exc)
        return None
    if chosen:
        dmm_env.setdefault("HF_HOME", chosen)
    return dmm_env.get("HF_HOME")


def hub_cache_dir() -> Path:
    """The ``hub`` folder huggingface_hub reads, by its own precedence:
    HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, HF_HOME/hub, then the user cache."""
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = (dmm_env.get(name) or "").strip()
        if value:
            return Path(os.path.expanduser(value))
    home = (dmm_env.get("HF_HOME") or "").strip()
    if home:
        return Path(os.path.expanduser(home)) / "hub"
    return Path(_user_hf_cache()) / "hub"


def hub_cache_dirs() -> list[Path]:
    """Every ``hub`` folder a model may already be in, the one new files go to
    first. HF_HUB_CACHE hides HF_HOME/hub and the user cache from
    huggingface_hub, but models fetched before it was set are still there."""
    dirs = [hub_cache_dir()]
    home = (dmm_env.get("HF_HOME") or "").strip()
    if home:
        dirs.append(Path(os.path.expanduser(home)) / "hub")
    dirs.append(Path(_user_hf_cache()) / "hub")
    # get_models.py chooses a home for its own process only: ComfyUI's models folder, as a rule.
    # Its pack may be a link into another folder, so both ways to that folder count.
    chosen = [_registry_hf_home() if sys.platform == "win32" else None, _comfy_models_adjacent(), _models_beside(Path(__file__).resolve()),
              _models_beside(Path(os.path.abspath(__file__)))]
    dirs += [Path(home) / "hub" for home in chosen if home]
    return list(dict.fromkeys(dirs))


def local_snapshot(repo_id: str, required: tuple[str, ...] = ("config.json",)) -> Optional[Path]:
    """The newest local snapshot folder of ``repo_id`` that holds every file in
    ``required``, or None. Folders are tried in :func:`hub_cache_dirs` order.
    Disk only; never imports huggingface_hub."""
    for hub in hub_cache_dirs():
        snap = _snapshot_in(hub / ("models--" + repo_id.replace("/", "--")), required)
        if snap is not None:
            return snap
    return None


def _snapshot_in(repo_dir: Path, required: tuple[str, ...]) -> Optional[Path]:
    snapshots = repo_dir / "snapshots"
    preferred: Optional[str] = None
    ref = repo_dir / "refs" / "main"
    try:
        with open(ref, encoding="utf-8") as fh:
            preferred = fh.read().strip() or None
    except OSError:
        preferred = None
    try:
        candidates = sorted((p for p in snapshots.iterdir() if p.is_dir()),
                            key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return None
    if preferred:
        candidates.sort(key=lambda p: p.name != preferred)
    for snap in candidates:
        if all((snap / rel).is_file() for rel in required):
            return snap
    return None


@contextlib.contextmanager
def offline() -> Iterator[None]:
    """Hugging Face libraries may not touch the network inside this block."""
    saved = {name: dmm_env.get(name) for name in OFFLINE_KNOBS}
    for name in OFFLINE_KNOBS:
        dmm_env.pin(name, "1")
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                dmm_env.unpin(name)
            else:
                dmm_env.pin(name, value)
