"""Optional LLM polish of the template narration, guarded by the number check.

``rewrite_narration(facts, style, numbers) -> (text, rewritten)``

The template narration (the facts, one sentence each) is always a valid
answer. The LLM may only replace it when its rewrite passes
:func:`dmm.llm.number_check.numbers_preserved`. Every other outcome -- model
not provisioned, torch or transformers absent, the GPU lease busy, a load or
generation error, an exhausted retry ladder -- returns the template with
``rewritten=False``. A missing optional LLM never raises.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

from .number_check import number_problems

log = logging.getLogger("data_media_machine.llm")

BASE_TEMPERATURE = 0.6
STRUCTURAL_RETRY_TEMPERATURE = 0.3
MAX_NEW_TOKENS = 600
#: A rewrite longer than this multiple of the template is refused (rambling
#: is where invented detail hides).
MAX_LENGTH_RATIO = 1.6

SYSTEM_PROMPT = (
    "You write short spoken narration for a local news-style report. "
    "Rewrite the facts you are given as smooth narration in the requested style. "
    "Rules: keep every number exactly as written, character for character, "
    "including signs, decimals, colons and percent signs; never write a number as "
    "words; add no number, date, time or statistic that is not in the facts; add no "
    "fact that is not given. Reply with one JSON object only: {\"narration\": \"...\"}"
)


def _sentence(fact: str) -> str:
    fact = " ".join(str(fact or "").split())
    if fact and fact[-1] not in ".!?":
        fact += "."
    return fact


def template_narration(facts: list) -> str:
    """The facts as narration, one sentence each: the answer when no LLM runs."""
    return " ".join(s for s in (_sentence(f) for f in facts or []) if s)


def build_messages(facts: list, style: str) -> list:
    lines = "\n".join("- " + _sentence(f) for f in facts if str(f).strip())
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Style: %s\nFacts:\n%s" % (str(style or "calm, clear").strip(), lines)},
    ]


def make_validator(template: str, numbers: list) -> Callable[[dict], Optional[str]]:
    limit = max(80, int(len(template) * MAX_LENGTH_RATIO))

    def validate(obj: dict) -> Optional[str]:
        text = obj.get("narration")
        if not isinstance(text, str) or not text.strip():
            return "the JSON object needs a non-empty string field \"narration\""
        if len(text) > limit:
            return "the narration is too long (%d characters, limit %d)" % (len(text), limit)
        problems = number_problems(text, numbers)
        if problems:
            return "; ".join(problems) + ". Keep every number exactly as written in the facts."
        return None

    return validate


def rewrite_narration(facts: list, style: str, numbers: list, *, seed: int = 0,
                      generate: Optional[Callable[..., str]] = None) -> tuple:
    """Return ``(narration, rewritten)``.

    ``generate`` is a test seam: a callable with the loader's
    ``(messages, *, temperature, max_new_tokens) -> str`` signature. When it is
    None the local Qwen3.5-4B is used, if it is provisioned.
    """
    from .structured import StructuredCallFailed, structured_call

    template = template_narration(facts)
    if not template:
        return template, False
    numbers = [str(n) for n in (numbers or [])]
    validate = make_validator(template, numbers)
    messages = build_messages(facts, style)

    def run(gen) -> str:
        obj = structured_call(
            messages=messages, generate=gen, validate=validate,
            base_temperature=BASE_TEMPERATURE,
            structural_retry_temperature=STRUCTURAL_RETRY_TEMPERATURE,
            max_new_tokens=MAX_NEW_TOKENS, helper_name="rewrite_narration")
        return " ".join(obj["narration"].split())

    try:
        if generate is not None:
            text = run(generate)
        else:
            from .loader import ModelMissing, find_model, loaded_llm

            if find_model() is None:
                log.info("[DMM.llm] Qwen3.5-4B is not provisioned; using the template narration")
                return template, False
            try:
                with loaded_llm(seed=seed) as gen:
                    text = run(gen)
            except ModelMissing as exc:
                log.info("[DMM.llm] LLM rewrite unavailable (%s); using the template narration", exc)
                return template, False
    except StructuredCallFailed as exc:
        log.info("[DMM.llm] rewrite rejected (%s); using the template narration", exc.last_error)
        return template, False
    except Exception as exc:  # noqa: BLE001 -- an optional polish never fails a report
        from ..paths import redact

        log.warning("[DMM.llm] rewrite failed (%s: %s); using the template narration",
                    type(exc).__name__, redact(str(exc)))
        return template, False
    # Belt and braces: the validator already checked, but the contract is here.
    if number_problems(text, numbers):
        return template, False
    return text, True


__all__ = ["rewrite_narration", "template_narration", "build_messages", "make_validator"]
