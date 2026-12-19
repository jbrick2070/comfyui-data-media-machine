"""Data Media Machine 4.0 for ComfyUI.

Turns any place on Earth into a short local report: nearest live cameras
first, then weather, flights and hazards, voiced locally and cut to video.
Every data feed is free and needs no account or key.

Status: 4.0 is under construction. The v3.7 code
lives in legacy_v37/ for reference while it is ported; that folder is not
shipped and is not loaded. The released v3.7 stays on the main branch.

Loading rules for this pack:
  * Only the standard library at module scope; heavy imports inside nodes.
  * One broken node module must not stop the others from registering.
  * No installer, download or network call runs at import time.
"""

from __future__ import annotations

import importlib
import logging

_LOG = logging.getLogger("data_media_machine")

# ComfyUI always loads this file as a package. A flat load (pytest collecting
# the repo root, for one) has no parent package, so relative imports cannot
# resolve; register nothing in that case instead of failing.
_IS_PACKAGE = bool(__package__)

if _IS_PACKAGE:
    from .dmm.version import DMM_VERSION
else:  # pragma: no cover -- flat load
    DMM_VERSION = "unknown"

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

#: node id -> (module path relative to this package, class name, display name).
#: Each sprint adds its nodes here.
_NODE_MODULES: dict[str, tuple[str, str, str]] = {
    "DMM_Locate": (".dmm.nodes.locate_gather", "DMMLocate", "DMM Locate"),
    "DMM_Gather": (".dmm.nodes.locate_gather", "DMMGather", "DMM Gather"),
    "DMM_SceneSource": (".dmm.nodes.locate_gather", "DMMSceneSource", "DMM Scene Source"),
    "DMM_Script": (".dmm.nodes.script", "DMMScript", "DMM Script"),
    "DMM_Render": (".dmm.nodes.render", "DMMRender", "DMM Render (LTX-2.5)"),
    "DMM_Voice": (".dmm.nodes.voice", "DMMVoice", "DMM Voice (Kokoro)"),
    "DMM_Assemble": (".dmm.nodes.assemble", "DMMAssemble", "DMM Assemble Report"),
}


def _register_nodes() -> None:
    for node_id, (module_path, class_name, display_name) in _NODE_MODULES.items():
        try:
            module = importlib.import_module(module_path, package=__name__)
            NODE_CLASS_MAPPINGS[node_id] = getattr(module, class_name)
            NODE_DISPLAY_NAME_MAPPINGS[node_id] = display_name
        except Exception as exc:  # one bad node must not take down the pack
            _LOG.warning("[DMM] node %s did not load: %s", node_id, exc)


if _IS_PACKAGE:
    _register_nodes()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "DMM_VERSION"]
