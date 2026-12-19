"""Legal clip lengths for every DMM video tier.

Arithmetic cases ported from ComfyUI-OldTimeRadio tests/test_frame_contract.py
(OTR commit b6d2726); the per-tier cases check the contracts the lanes declare.
"""
from __future__ import annotations

import pytest

from dmm import contracts
from dmm._video import frame_contract as fc
from dmm._video import render


@pytest.fixture
def ltx8():
    return fc.FrameContract(min_frames=9, max_frames=161, quantum=8,
                            continuity=fc.CONTINUITY_STRICT_FIRST_FRAME)


@pytest.mark.parametrize("n,ok", [(8, False), (9, True), (17, True),
                                  (18, False), (161, True), (169, False)])
def test_is_legal_length(ltx8, n, ok):
    assert ltx8.is_legal_length(n) is ok


def test_largest_legal_at_most_clamps_to_the_ceiling(ltx8):
    assert ltx8.largest_legal_at_most(1000) == 161
    assert ltx8.largest_legal_at_most(20) == 17
    assert ltx8.largest_legal_at_most(9) == 9
    assert ltx8.largest_legal_at_most(8) is None


def test_smallest_legal_at_least(ltx8):
    assert ltx8.smallest_legal_at_least(10) == 17
    assert ltx8.smallest_legal_at_least(1) == 9
    assert ltx8.smallest_legal_at_least(162) is None


def test_the_169_frame_case_decomposes(ltx8):
    first = ltx8.largest_legal_at_most(169)
    successor = ltx8.smallest_legal_at_least(169 - first + 1)
    assert (first, successor) == (161, 9)
    assert first + (successor - 1) == 169


@pytest.mark.parametrize("kwargs", [
    {"min_frames": 0},
    {"quantum": 0},
    {"min_frames": 100, "max_frames": 50},
])
def test_impossible_bounds_are_rejected(kwargs):
    with pytest.raises(fc.FrameContractError):
        fc.FrameContract(**kwargs)


def test_discrete_frames_require_tail_trim():
    with pytest.raises(fc.FrameContractError):
        fc.FrameContract(discrete_frames=(97,), allow_tail_trim=False)
    fc.FrameContract(discrete_frames=(97,), allow_tail_trim=True)


def test_contract_is_frozen(ltx8):
    with pytest.raises(Exception):
        ltx8.max_frames = 9999


@pytest.mark.parametrize("tier", [contracts.TIER_16GB, contracts.TIER_24GB])
def test_ltx25_tiers_have_exactly_one_legal_length(tier):
    contract = render.lane_class(tier).frame_contract
    legal = [n for n in range(1, 400) if contract.is_legal_length(n)]
    assert legal == [97]
    assert contract.smallest_legal_at_least(98) is None


def test_8gb_lite_legal_lengths_are_8n_plus_1_from_9_to_161():
    contract = render.lane_class(contracts.TIER_8GB_LITE).frame_contract
    legal = [n for n in range(1, 400) if contract.is_legal_length(n)]
    assert legal == list(range(9, 162, 8))


@pytest.mark.parametrize("tier", contracts.TIERS)
def test_the_default_length_is_legal_on_every_tier(tier):
    assert render.lane_class(tier).frame_contract.is_legal_length(render.DEFAULT_FRAMES)
    assert render.DEFAULT_FRAMES == 97


def test_every_tier_has_a_lane():
    assert {t: render.lane_class(t).__name__ for t in contracts.TIERS} == {
        contracts.TIER_16GB: "Ltx25VideoEngine",
        contracts.TIER_24GB: "Ltx25Video24gbEngine",
        contracts.TIER_8GB_LITE: "Ltx8gbEngine",
    }
    with pytest.raises(ValueError):
        render.lane_class("12gb")
