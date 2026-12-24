"""DMM_Script: facts from the data, optionally polished by a local LLM that
must keep every number unchanged."""
from __future__ import annotations

from ..contracts import T_BUNDLE, T_SCRIPT, T_SHOTS

STYLES = ["calm documentary", "morning news", "late night radio", "weather channel", "noir dispatch"]


class DMMScript:
    CATEGORY = "DataMediaMachine"
    FUNCTION = "run"
    RETURN_TYPES = (T_SCRIPT, "STRING")
    RETURN_NAMES = ("script", "narration")
    DESCRIPTION = ("Builds the narration from the gathered data. With rewrite on, Qwen3.5-4B (if provisioned) "
                   "rephrases it; the rewrite is discarded if any number changes.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle": (T_BUNDLE,),
                "style": (STYLES, {"default": "calm documentary"}),
                "llm_rewrite": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "shots": (T_SHOTS,),
            },
        }

    def run(self, bundle, style, llm_rewrite, seed, shots=None):
        import time

        from ..distill import build_script, distill
        from ..llm.rewrite import rewrite_narration, template_narration
        from ..record import write_stage

        now = bundle.get("created_at") or time.time()
        if bundle.get("santa"):
            from ..santa import story

            facts, llm_rewrite = story(bundle, now, shots, int(seed)), False      # a story is told as it was written
        else:
            facts = distill(bundle, now, shots=shots, seed=int(seed))
        numbers = build_script(facts, "", False)["numbers"]
        from ..stagelog import stage

        with stage("script", bundle.get("run_id", "")):
            if llm_rewrite:
                narration, rewritten = rewrite_narration(facts, style, numbers, seed=int(seed))
            else:
                narration, rewritten = template_narration(facts), False
        script = build_script(facts, narration, rewritten)
        if bundle.get("run_id"):
            write_stage(bundle["run_id"], "script", dict(script))
        return (script, narration)
