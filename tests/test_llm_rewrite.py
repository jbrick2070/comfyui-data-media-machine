"""rewrite_narration and the retry ladder, offline: no torch, no model."""
from __future__ import annotations

import json

import pytest

from dmm import hf_cache
from dmm.llm import rewrite as rw
from dmm.llm.rewrite import rewrite_narration, template_narration
from dmm.llm.structured import StructuredCallFailed, parse_first_json_object, structured_call

FACTS = ["Air temperature is -3 C", "Humidity is 58%", "Sunset at 7:12 PM", "Waves 4.5 m"]
NUMBERS = ["-3", "58%", "7:12 PM", "4.5"]


@pytest.fixture
def empty_hf_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    return tmp_path


def test_falls_back_when_model_absent(empty_hf_cache):
    text, rewritten = rewrite_narration(FACTS, "warm", NUMBERS)
    assert rewritten is False
    assert text == template_narration(FACTS)
    assert text == "Air temperature is -3 C. Humidity is 58%. Sunset at 7:12 PM. Waves 4.5 m."


def test_falls_back_when_snapshot_is_partial(empty_hf_cache):
    snap = empty_hf_cache / "hub" / "models--Qwen--Qwen3.5-4B" / "snapshots" / ("a" * 40)
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    text, rewritten = rewrite_narration(FACTS, "warm", NUMBERS)
    assert (text, rewritten) == (template_narration(FACTS), False)


def test_accepts_a_rewrite_that_keeps_numbers():
    good = "Bundle up: it is -3 C, humidity 58%, sunset at 7:12 PM and waves of 4.5 m."

    def generate(messages, *, temperature, max_new_tokens):
        return "Sure!\n```json\n" + json.dumps({"narration": good}) + "\n```"

    assert rewrite_narration(FACTS, "warm", NUMBERS, generate=generate) == (good, True)


def test_rejects_changed_numbers_after_repair():
    calls = []

    def generate(messages, *, temperature, max_new_tokens):
        calls.append((temperature, messages))
        return json.dumps({"narration": "About minus three, humidity near 60%, sunset 7:12 PM, 4.5 m."})

    text, rewritten = rewrite_narration(FACTS, "warm", NUMBERS, generate=generate)
    assert (text, rewritten) == (template_narration(FACTS), False)
    # base attempt, then straight to the typed repair (no structural retry for
    # a reply that decoded), and the repair names the problem.
    assert [t for t, _ in calls] == [rw.BASE_TEMPERATURE, 0.10]
    assert "missing or changed numbers" in calls[1][1][-1]["content"]


def test_repair_can_fix_a_number():
    replies = iter([
        json.dumps({"narration": "It is -3 C, 58% humid, sunset 7:12 PM, waves 5 m."}),
        json.dumps({"narration": "It is -3 C, 58% humid, sunset 7:12 PM, waves 4.5 m."}),
    ])

    def generate(messages, *, temperature, max_new_tokens):
        return next(replies)

    text, rewritten = rewrite_narration(FACTS, "brisk", NUMBERS, generate=generate)
    assert rewritten is True and "4.5 m" in text


def test_generator_error_never_raises():
    def generate(messages, *, temperature, max_new_tokens):
        raise RuntimeError("CUDA out of memory")

    assert rewrite_narration(FACTS, "warm", NUMBERS, generate=generate) == (template_narration(FACTS), False)


def test_ladder_structural_retry_is_cooler_and_only_for_bad_json():
    temps = []
    replies = iter(["not json at all", '{"narration": "ok"}'])

    def generate(messages, *, temperature, max_new_tokens):
        temps.append(temperature)
        return next(replies)

    out = structured_call(messages=[{"role": "user", "content": "x"}], generate=generate,
                          validate=lambda o: None, base_temperature=0.6,
                          structural_retry_temperature=0.3)
    assert out == {"narration": "ok"} and temps == [0.6, 0.3]


def test_ladder_refuses_a_hotter_retry():
    with pytest.raises(ValueError):
        structured_call(messages=[], generate=lambda *a, **k: "", validate=lambda o: None,
                        base_temperature=0.3, structural_retry_temperature=0.3)


def test_ladder_is_bounded():
    n = []

    def generate(messages, *, temperature, max_new_tokens):
        n.append(1)
        return "nope"

    with pytest.raises(StructuredCallFailed):
        structured_call(messages=[], generate=generate, validate=lambda o: None,
                        base_temperature=0.6, structural_retry_temperature=0.3)
    assert len(n) == 3


def test_parse_first_json_object_tolerates_wrappers():
    raw = '<think>hm</think> Here: {"narration": "a"} and also {"narration": "b"}'
    assert parse_first_json_object(raw) == {"narration": "a"}


def test_offline_context_restores_environment(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    import os

    with hf_cache.offline():
        assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert "HF_HUB_OFFLINE" not in os.environ
    assert os.environ["TRANSFORMERS_OFFLINE"] == "0"
