"""The number check that guards the LLM rewrite. Standard library only."""
from __future__ import annotations

import pytest

from dmm.llm.number_check import extract_numbers, number_problems, numbers_preserved

FACTS_NUMBERS = ["58%", "7:12 PM", "-3", "4.5"]


def test_all_numbers_kept():
    text = "Humidity sits at 58% as of 7:12 PM, with a low of -3 and waves near 4.5 metres."
    assert numbers_preserved(text, FACTS_NUMBERS)


def test_changed_number_fails():
    text = "Humidity sits at 59% as of 7:12 PM, with a low of -3 and waves near 4.5 metres."
    assert not numbers_preserved(text, FACTS_NUMBERS)
    problems = " ".join(number_problems(text, FACTS_NUMBERS))
    assert "58%" in problems and "59%" in problems


def test_dropped_number_fails():
    text = "Humidity sits at 58% as of 7:12 PM, with waves near 4.5 metres."
    assert not numbers_preserved(text, FACTS_NUMBERS)


def test_added_number_fails():
    text = "Humidity sits at 58% as of 7:12 PM, a low of -3, waves near 4.5 metres, gusts to 40."
    assert not numbers_preserved(text, FACTS_NUMBERS)
    assert "40" in " ".join(number_problems(text, FACTS_NUMBERS))


@pytest.mark.parametrize("fact, rewrite, ok", [
    ("-3", "a low of \u22123 tonight", True),        # unicode minus in the rewrite
    ("\u22123", "a low of -3 tonight", True),        # unicode minus in the fact
    ("-3", "a low of 3 tonight", False),             # the sign was lost
    ("-3", "a low of minus 3 tonight", False),
    ("-3", "a low of minus three tonight", False),
])
def test_minus_sign(fact, rewrite, ok):
    assert numbers_preserved(rewrite, [fact]) is ok


@pytest.mark.parametrize("rewrite, ok", [
    ("Sunset comes at 7:12 PM.", True),
    ("Sunset comes at 7:12\u202fPM.", True),         # narrow no-break space
    ("Sunset comes at 7.12 PM.", False),
    ("Sunset comes at 7:13 PM.", False),
    ("Sunset comes at twelve past seven.", False),
])
def test_clock_time(rewrite, ok):
    assert numbers_preserved(rewrite, ["7:12 PM"]) is ok


@pytest.mark.parametrize("rewrite, ok", [
    ("Rain chance is 58%.", True),
    ("Rain chance is 58 percent.", False),
    ("Rain chance is 58.", False),
    ("Rain chance is 0.58.", False),
])
def test_percent(rewrite, ok):
    assert numbers_preserved(rewrite, ["58%"]) is ok


@pytest.mark.parametrize("rewrite, ok", [
    ("Waves of 4.5 metres.", True),
    ("Waves of 4.5.", True),                          # sentence period is not a decimal
    ("Waves of 4,5 metres.", False),
    ("Waves of 4.50 metres.", False),
    ("Waves of 14.5 metres.", False),                 # a substring is not the number
    ("Waves of four and a half metres.", False),
])
def test_decimal(rewrite, ok):
    assert numbers_preserved(rewrite, ["4.5"]) is ok


def test_thin_space_inside_group_is_normalised():
    assert extract_numbers("Pressure 1013\u2009hPa") == ["1013"]


def test_hyphen_after_a_word_is_not_a_sign():
    assert extract_numbers("COVID-19 cases") == ["19"]
    assert extract_numbers("a 5-3 win") == ["5", "3"]


def test_no_numbers_either_side():
    assert numbers_preserved("A quiet, clear evening.", [])
    assert not numbers_preserved("A quiet evening, 2 planes overhead.", [])
