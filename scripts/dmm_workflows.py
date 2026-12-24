"""Build the shipped example workflows: one per VRAM tier, and one with Santa mode on.

    python scripts/dmm_workflows.py            # writes example_workflows/*.json
    python scripts/dmm_workflows.py --check    # fails if a file is out of date

The graph is defined once here (``graph(tier)``) and rendered two ways:
the ComfyUI editor format saved to example_workflows/, and the API prompt
format the soak script posts to a local ComfyUI.  Node inputs are read from the
pack's own INPUT_TYPES, so a renamed input breaks the build, not the user.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "example_workflows"
TIERS = ("16gb", "24gb", "8gb_lite")
SANTA = "santa"            # not a tier: the 16gb graph as a Christmas story, fast and without a language model
SEED_NAMES = {"seed", "noise_seed"}
FAST = "fast (no AI)"      # what DMM Render does unless an AI video model is picked

# Per-tier settings.  8gb_lite skips the Qwen rewrite: the 4B model and the
# video lane do not both fit in 8 GB, and the template narration is complete.
TIER_SETTINGS = {
    "16gb": {"llm_rewrite": True, "shots": 3},
    "24gb": {"llm_rewrite": True, "shots": 4},
    "8gb_lite": {"llm_rewrite": False, "shots": 3},
    SANTA: {"llm_rewrite": False, "shots": 3, "tier": "16gb", "santa_mode": "today", "filename": "dmm_santa_report"},
}
PLACES = {SANTA: "Helsinki, FI"}
# Where the nodes stand: (x, y, width, height).  Three workflows run left to right.
ROW = {1: (0, 0), 2: (340, 0), 3: (680, 0), 4: (1040, 0), 5: (1040, 360), 6: (1400, 0), 7: (1760, 0)}
PLAIN = {n: {"at": (x, y, 320, 160)} for n, (x, y) in ROW.items()}
# The Santa one is a Christmas tree, read from the top down: a star, two rows of branches and a trunk.
GOLD, GREEN, RED, BROWN = (("#9a7a1c", "#5f4b12"), ("#1f6b3f", "#12402a"), ("#9b2230", "#5f141d"), ("#6b4a2e", "#40291a"))
TREE = {
    1: {"at": (600, 0, 340, 210), "colors": GOLD},
    2: {"at": (400, 330, 340, 110), "colors": GREEN},
    3: {"at": (800, 330, 340, 260), "colors": RED},
    5: {"at": (200, 710, 340, 150), "colors": GREEN},
    4: {"at": (600, 710, 340, 150), "colors": RED},
    6: {"at": (1000, 710, 340, 110), "colors": GREEN},
    7: {"at": (600, 985, 340, 220), "colors": BROWN},
}
TREE_ROWS = [      # title, (x, y, width, height), color
    ("\u2605 Pick a place", (560, -90, 420, 330), "#b58b1b"),
    ("Its real weather, map and sky, and who visits", (360, 240, 820, 380), "#2f8f57"),
    ("What you see, read and hear", (160, 620, 1220, 270), "#2f8f57"),
    ("The film", (560, 890, 420, 345), "#6b4a2e"),
]
LOOKS = {SANTA: (TREE, TREE_ROWS)}


def load_pack():
    name = "comfyui-data-media-machine"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, REPO / "__init__.py", submodule_search_locations=[str(REPO)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def graph(kind: str, place: str = "", seed: int = 0, video_model: str = FAST) -> list:
    """Nodes as (id, class, {input: value or (src_id, src_slot)}), in run order. ``kind`` is a tier or ``SANTA``."""
    s = TIER_SETTINGS[kind]
    tier, place = s.get("tier", kind), place or PLACES.get(kind, "Los Angeles, US")
    return [
        (1, "DMM_Locate", {"place": place, "radius_km": 50.0, "allow_online_lookup": True,
                            "random_place": False, "seed": 0}),
        (2, "DMM_Gather", {"location": (1, 0), "deadline_s": 30, "include_flights": True}),
        (3, "DMM_SceneSource", {"bundle": (2, 0), "shots": s["shots"], "use_cameras": True,
                                "use_satellite": True, "seed": seed, "use_map": True,
                                "santa_mode": s.get("santa_mode", "off"),
                                "ai_pictures": False}),
        (4, "DMM_Script", {"bundle": (3, 1), "style": "calm documentary",
                           "llm_rewrite": s["llm_rewrite"], "seed": seed, "shots": (3, 0)}),
        (5, "DMM_Render", {"shots": (3, 0), "tier": tier, "seed": seed, "video_model": video_model}),
        (6, "DMM_Voice", {"script": (4, 0), "voice": "af_heart", "speed": 1.0}),
        (7, "DMM_Assemble", {"clips": (5, 0), "voice": (6, 0), "filename": s.get("filename", "dmm_report_" + tier),
                             "hud_style": "minimal", "music": "data ambient", "opener": "globe", "flyover_fill": True,
                             "bundle": (3, 1)}),
    ]


def _is_link(value) -> bool:
    return isinstance(value, tuple)


def _input_specs(cls) -> list:
    """[(name, spec, required)] in declaration order."""
    it = cls.INPUT_TYPES()
    return ([(n, v, True) for n, v in it.get("required", {}).items()]
            + [(n, v, False) for n, v in it.get("optional", {}).items()])


def _is_widget(spec) -> bool:
    kind = spec[0]
    return isinstance(kind, list) or kind in ("INT", "FLOAT", "STRING", "BOOLEAN")


def api_prompt(kind: str, place: str = "", seed: int = 0, video_model: str = FAST) -> dict:
    out = {}
    for node_id, cls_name, values in graph(kind, place, seed, video_model):
        inputs = {}
        for name, value in values.items():
            inputs[name] = [str(value[0]), value[1]] if _is_link(value) else value
        out[str(node_id)] = {"class_type": cls_name, "inputs": inputs}
    return out


def editor_workflow(kind: str) -> dict:
    pack = load_pack()
    mappings = pack.NODE_CLASS_MAPPINGS
    names = getattr(pack, "NODE_DISPLAY_NAME_MAPPINGS", {})
    nodes, links = [], []
    outputs = {}  # (node_id, slot) -> list of link ids
    nodes_spec = graph(kind)
    for node_id, cls_name, values in nodes_spec:
        cls = mappings[cls_name]
        for name, value in values.items():
            if _is_link(value):
                src_id, src_slot = value
                src_cls = mappings[dict((n, c) for n, c, _ in nodes_spec)[src_id]]
                link_id = len(links) + 1
                links.append([link_id, src_id, src_slot, node_id, None, src_cls.RETURN_TYPES[src_slot]])
                outputs.setdefault((src_id, src_slot), []).append(link_id)
    looks, rows = LOOKS.get(kind, (PLAIN, []))
    for order, (node_id, cls_name, values) in enumerate(nodes_spec):
        cls = mappings[cls_name]
        inputs, widgets = [], []
        for name, spec, _required in _input_specs(cls):
            value = values.get(name)
            if _is_widget(spec):
                if value is None:
                    value = (spec[1] if len(spec) > 1 else {}).get("default")
                widgets.append(value)
                if name in SEED_NAMES:
                    # A new random place each run, once random_place is on.
                    widgets.append("randomize" if cls_name == "DMM_Locate" else "fixed")
                continue
            link_id = None
            if _is_link(value):
                for lk in links:
                    if lk[3] == node_id and lk[4] is None and (lk[1], lk[2]) == value:
                        lk[4] = len(inputs)
                        link_id = lk[0]
                        break
            inputs.append({"name": name, "type": spec[0], "link": link_id})
        outs = []
        for slot, (rtype, rname) in enumerate(zip(cls.RETURN_TYPES, getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES))):
            outs.append({"name": rname, "type": rtype, "links": outputs.get((node_id, slot), []),
                         "slot_index": slot})
        look = looks[node_id]
        x, y, width, height = look["at"]
        nodes.append({
            "id": node_id, "type": cls_name, "pos": [x, y],
            "size": [width, height], "flags": {}, "order": order, "mode": 0,
            "inputs": inputs, "outputs": outs,
            "properties": {"Node name for S&R": cls_name},
            "title": names.get(cls_name, cls_name),
            "widgets_values": widgets,
        })
        if "colors" in look:
            nodes[-1]["color"], nodes[-1]["bgcolor"] = look["colors"]
    return {
        "last_node_id": max(n["id"] for n in nodes), "last_link_id": len(links),
        "nodes": nodes, "links": links, "config": {},
        "groups": [{"id": n, "title": title, "bounding": list(box), "color": color, "font_size": 24, "flags": {}}
                   for n, (title, box, color) in enumerate(rows, 1)],
        "extra": {"dmm_tier": TIER_SETTINGS[kind].get("tier", kind)}, "version": 0.4,
    }


def render_file(kind: str) -> str:
    return json.dumps(editor_workflow(kind), indent=1, ensure_ascii=False) + "\n"


def target(kind: str) -> Path:
    return OUT_DIR / ("DMM_santa_report.json" if kind == SANTA else "DMM_report_%s.json" % kind)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if a file is out of date")
    args = ap.parse_args(argv)
    stale = []
    for kind in TIER_SETTINGS:
        text = render_file(kind)
        path = target(kind)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(path.name)
            continue
        OUT_DIR.mkdir(exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print("wrote", path.relative_to(REPO))
    if stale:
        print("out of date:", ", ".join(stale), "- run python scripts/dmm_workflows.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
