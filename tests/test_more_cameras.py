"""Iceland and Austin cameras, their credits, and shots from different spots."""
from __future__ import annotations

import pytest

from dmm import geo
from dmm.contracts import CAMERA_LABEL, SRC_CAMERA
from dmm.providers.cameras import CAMERA_PROVIDERS, Camera
from dmm.scene import _spread, choose_scenes


@pytest.mark.parametrize("place, provider, credit", [
    ("Reykjavik, IS", "vegagerdin", "CC BY 4.0, fetched 20"),
    ("Austin, US", "austin", "City of Austin"),
])
def test_new_networks_give_labelled_credited_shots(place, provider, credit, replay_cams_more):
    loc = geo.locate(place, allow_online=False)
    bundle = {"run_id": "", "location": loc, "lanes": {}, "credits": [], "created_at": 0}
    shots, credits, notes = choose_scenes(bundle, 3, use_satellite=False, use_map=False)
    cams = [s for s in shots if s["source_kind"] == SRC_CAMERA]
    assert len(cams) == 2, notes
    assert all(s["label"].startswith(CAMERA_LABEL) and s["camera"]["provider"] == provider for s in cams)
    assert len({s["camera"]["name"] for s in cams}) == 2
    assert any(credit in c for c in credits)


def test_iceland_credit_carries_what_its_licence_asks_for():
    text = CAMERA_PROVIDERS["vegagerdin"].credit_on("2026-12-22")
    for part in ("Icelandic Road and Coastal Administration", "Road cameras", "2026-12-22", "CC BY 4.0", "motion added"):
        assert part in text


def test_views_from_one_pole_do_not_crowd_out_other_spots():
    def cam(cid, lat, km):
        return Camera(provider="p", id=cid, name=cid, lat=lat, lon=0.0, image_url="", distance_km=km)

    cams = [cam("a1", 1.0, 0.3), cam("a2", 1.0, 0.3), cam("a3", 1.0, 0.3), cam("b1", 1.01, 1.1), cam("far", 1.3, 40.0)]
    assert [c.id for c in _spread(cams)] == ["a1", "b1", "a2", "a3", "far"]
