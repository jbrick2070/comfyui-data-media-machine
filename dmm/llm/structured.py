# Copied from ComfyUI-OldTimeRadio nodes/_otr_structured_call.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for DMM: the retry ladder only, over a plain-dict validator (no pydantic, no alternate owner, no capacity errors).
"""The structured-JSON retry ladder, trimmed to what DMM's one LLM job needs.

PURE: no I/O, no GPU, no torch, no ComfyUI. The model is a callable
``generate(messages, *, temperature, max_new_tokens) -> str``.

THE LADDER (OTR's "2B principle": raising entropy during a JSON repair invites
MORE structural hallucination, so retries get calmer, never hotter):

1. Base attempt at ``base_temperature``.
2. Structural retry: the SAME prompt at a strictly lower temperature -- run
   ONLY when the previous reply had no decodable JSON object. A reply that
   decoded but failed validation skips this rung (a re-prompt re-emits the
   same bad content) and goes straight to
3. Typed repair at the static ``REPAIR_TEMPERATURE``: the model is shown its
   own reply and the exact validation error and asked to fix only that.
4. Repair syntax retry: when the repair reply itself had no decodable JSON and
   budget remains, its exact prompt runs once more at a bounded temperature.

At most ``max_attempts`` calls. An exhausted ladder raises
:class:`StructuredCallFailed`; this module never returns a silent sentinel.
The caller decides what failure costs (DMM's rewrite falls back to the
template narration).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Callable, Optional

log = logging.getLogger("data_media_machine.llm")

DEFAULT_MAX_ATTEMPTS = 3
REPAIR_TEMPERATURE = 0.10
REPAIR_SYNTAX_RETRY_FLOOR = 0.25
STRUCTURED_MAX_NEW_TOKENS = 512

GenerateFn = Callable[..., str]
#: ``validate(obj) -> str | None``: an error string rejects, None accepts.
ValidateFn = Callable[[dict], Optional[str]]


class StructuredCallFailed(RuntimeError):
    """The ladder ran out of attempts without a valid reply."""

    def __init__(self, helper_name: str, attempts: int, last_error: str):
        self.helper_name = helper_name
        self.attempts = attempts
        self.last_error = last_error
        super().__init__("[DMM structured call] %r failed after %d attempt(s); last error: %s"
                         % (helper_name, attempts, last_error))


class _NoJSON(ValueError):
    pass


class _Invalid(ValueError):
    pass


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_first_json_object(raw: str) -> dict:
    """The first complete top-level JSON object in ``raw``.

    Tolerates markdown fences, leading prose, a thinking block, and trailing
    prose or a second object after the first. Raises ``ValueError`` when there
    is no decodable object.
    """
    text = str(raw or "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    blocks = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for block in blocks:
        for start in [i for i, ch in enumerate(block) if ch == "{"]:
            try:
                obj, _end = decoder.raw_decode(block, start)
            except (ValueError, RecursionError):
                continue
            if isinstance(obj, dict):
                return {str(k).strip(): v for k, v in obj.items()}
    raise _NoJSON("no decodable top-level JSON object found")


def default_repair_messages(messages: list, failed_output: str, error: str) -> list:
    """The typed-repair turn: the original conversation, the bad reply, and an
    instruction to fix exactly the named problem."""
    return list(messages) + [
        {"role": "assistant", "content": str(failed_output or "")[:4000]},
        {"role": "user", "content": (
            "Your reply was rejected: %s\n"
            "Return ONLY the corrected JSON object, with the same keys, and fix only "
            "that problem." % error)},
    ]


def structured_call(
    *,
    messages: list,
    generate: GenerateFn,
    validate: ValidateFn,
    base_temperature: float,
    structural_retry_temperature: float,
    max_new_tokens: int = STRUCTURED_MAX_NEW_TOKENS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    repair_messages: Callable[[list, str, str], list] = default_repair_messages,
    helper_name: str = "structured_call",
) -> dict:
    """Run ``generate`` through the ladder and return the first valid object."""
    if not structural_retry_temperature < base_temperature:
        raise ValueError(
            "structural_retry_temperature (%s) must be strictly lower than base_temperature (%s)"
            % (structural_retry_temperature, base_temperature))
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1, got %r" % max_attempts)

    last_error = "no attempt ran"
    last_raw = ""
    last_kind: Optional[str] = None
    attempts = 0

    def attempt(msgs: list, temperature: float) -> Optional[dict]:
        nonlocal last_error, last_raw, last_kind, attempts
        attempts += 1
        last_raw = str(generate(msgs, temperature=temperature, max_new_tokens=max_new_tokens) or "")
        try:
            obj = parse_first_json_object(last_raw)
        except _NoJSON as exc:
            last_error, last_kind = str(exc), "json"
            log.info("[DMM.llm] %s attempt %d: %s", helper_name, attempts, last_error)
            return None
        problem = validate(obj)
        if problem:
            last_error, last_kind = str(problem), "invalid"
            log.info("[DMM.llm] %s attempt %d rejected: %s", helper_name, attempts, last_error)
            return None
        return obj

    result = attempt(messages, base_temperature)
    if result is not None:
        return result
    if last_kind == "json" and attempts < max_attempts:
        result = attempt(messages, structural_retry_temperature)
        if result is not None:
            return result
    if attempts < max_attempts:
        repair = repair_messages(messages, last_raw, last_error)
        result = attempt(repair, REPAIR_TEMPERATURE)
        if result is not None:
            return result
        # A repair that did not even decode gets its exact prompt once more,
        # a little warmer than the repair floor but never above the base.
        if last_kind == "json" and attempts < max_attempts:
            result = attempt(repair, min(REPAIR_SYNTAX_RETRY_FLOOR, base_temperature))
            if result is not None:
                return result
    raise StructuredCallFailed(helper_name, attempts, last_error)


__all__ = ["structured_call", "parse_first_json_object", "StructuredCallFailed",
           "REPAIR_TEMPERATURE", "DEFAULT_MAX_ATTEMPTS"]
