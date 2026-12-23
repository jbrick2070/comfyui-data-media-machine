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
    assert len(cams) == 3, notes          # no satellite picture, so a camera takes the wide shot
    assert all(s["label"].startswith(CAMERA_LABEL) and s["camera"]["provider"] == provider for s in cams)
    assert len({s["camera"]["name"] for s in cams}) >= 2
    assert any(credit in c for c in credits)


def test_iceland_credit_carries_what_its_licence_asks_for():
    text = CAMERA_PROVIDERS["vegagerdin"].credit_on("2026-12-22")
    for part in ("Icelandic Road and Coastal Administration", "Road cameras", "2026-12-22", "CC BY 4.0", "picture edited"):
        assert part in text


def test_views_from_one_pole_do_not_crowd_out_other_spots():
    def cam(cid, lat, km):
        return Camera(provider="p", id=cid, name=cid, lat=lat, lon=0.0, image_url="", distance_km=km)

    cams = [cam("a1", 1.0, 0.3), cam("a2", 1.0, 0.3), cam("a3", 1.0, 0.3), cam("b1", 1.01, 1.1), cam("far", 1.3, 40.0)]
    assert [c.id for c in _spread(cams)] == ["a1", "b1", "a2", "a3", "far"]


def test_a_busy_feed_gets_one_more_try_and_a_missing_one_does_not(monkeypatch):
    from dmm import net
    from dmm.providers import base

    calls = []

    def fake(status, then=None):
        def fetch_json(url, **_kw):
            calls.append(url)
            if then is not None and len(calls) > 1:
                return then, None
            err = net.FetchError("HTTP %d" % status)
            err.status = status
            raise err
        return fetch_json

    monkeypatch.setattr(base, "RETRY_AFTER_S", 0.0)
    monkeypatch.setattr(net, "fetch_json", fake(429, {"ok": 1}))
    assert base.Provider().get_json("https://x") == {"ok": 1} and len(calls) == 2
    for status, tries in ((429, 2), (404, 1)):
        calls.clear()
        monkeypatch.setattr(net, "fetch_json", fake(status))
        with pytest.raises(net.FetchError):
            base.Provider().get_json("https://x")
        assert len(calls) == tries


@pytest.mark.parametrize("count, words", [(1, "1 aircraft is flying within 50 kilometres, at 2,050 feet."),
                                          (3, "3 aircraft are flying within 50 kilometres; the highest is at 2,050 feet.")])
def test_aircraft_line_matches_the_count(count, words, state_dir):
    from dmm.distill import distill

    lane = {"lane": "flights", "status": "live", "source": "x", "fetched_at": 0.0, "observed_at": None, "error": "",
            "data": {"count": count, "radius_km": 50, "highest": {"alt_ft": 2050}}}
    bundle = {"run_id": "", "location": geo.locate("Reykjavik, IS", allow_online=False), "lanes": {"flights": lane},
              "credits": [], "created_at": 0.0}
    assert words in str(distill(bundle, now=1797920000.0))
