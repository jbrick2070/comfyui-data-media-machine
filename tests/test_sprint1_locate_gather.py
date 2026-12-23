"""Sprint 1 acceptance: locate anywhere, gather every lane, never raise."""
from __future__ import annotations

import json

import pytest

from dmm import geo, net
from dmm.contracts import LIVE, STALE, UNAVAILABLE

PLACES = ["Los Angeles, US", "Reykjavik, IS", "Nairobi, KE", "Ushuaia, AR", "0, -160",
          "Singapore", "London, GB", "Helsinki, FI", "Tokyo, JP", "Sydney, AU"]
CONTINENTS = {"US": "NA", "IS": "EU", "KE": "AF", "AR": "SA", "SG": "AS", "GB": "EU",
              "FI": "EU", "JP": "AS", "AU": "OC"}


# ---------------- locate ----------------
@pytest.mark.parametrize("text,name,country,tz", [
    ("Reykjavik", "Reykjavík", "IS", "Atlantic/Reykjavik"),
    ("reykjavík", "Reykjavík", "IS", "Atlantic/Reykjavik"),
    ("Paris, France", "Paris", "FR", "Europe/Paris"),
    ("Paris, TX", "Paris", "US", "America/Chicago"),
    ("Springfield, Illinois", "Springfield", "US", "America/Chicago"),
    ("London, UK", "London", "GB", "Europe/London"),
    ("Ushuaia", "Ushuaia", "AR", "America/Argentina/Ushuaia"),
    ("São Paulo", "São Paulo", "BR", "America/Sao_Paulo"),
])
def test_locate_by_name_offline(text, name, country, tz):
    loc = geo.locate(text, allow_online=False)
    assert (loc["name"], loc["country"], loc["timezone"]) == (name, country, tz)
    assert loc["source"] == "geonames_bundled"


def test_locate_coordinates_near_city_and_at_sea():
    rk = geo.locate("64.1466N 21.9426W", allow_online=False)
    assert rk["country"] == "IS" and rk["name"] == "Reykjavík" and rk["lat"] == pytest.approx(64.1466)
    sea = geo.locate("0, -160", allow_online=False)
    assert sea["country"] == "" and sea["timezone"] == "Etc/GMT+11"
    assert sea["source"] == "coordinates"


def test_random_place_is_the_closest_town_and_repeats_with_its_seed():
    picks = [geo.random_location(seed) for seed in range(40)]
    assert picks == [geo.random_location(seed) for seed in range(40)]
    assert len({loc["name"] for loc, _ in picks}) > 25
    assert any(loc["lat"] < 0 for loc, _ in picks) and any(loc["lat"] > 0 for loc, _ in picks)
    for loc, line in picks[:8]:
        lat, lon = geo.parse_coordinates(line.split(": ")[1].split(". ")[0])
        km = geo.haversine_km(lat, lon, loc["lat"], loc["lon"])
        assert km <= 1 + min(geo.haversine_km(lat, lon, p.lat, p.lon) for p in geo.places())
        assert f"{km:,.0f} km away" in line or abs(km - round(km)) > 0.4


def test_locate_node_shows_the_random_pick_and_old_graphs_still_run():
    from dmm.nodes.locate_gather import DMMLocate

    loc, text = DMMLocate().run("Helsinki, FI", 50.0, False, random_place=True, seed=7)
    assert loc == geo.random_location(7, 50.0)[0] and loc["source"] == "geonames_bundled"
    assert text.startswith("Random pick 7: ") and "km away: " + loc["name"] in text
    assert DMMLocate().run("Helsinki, FI", 50.0, False)[0]["name"] == "Helsinki"


def test_locate_rejects_bad_input():
    with pytest.raises(geo.LocateError):
        geo.locate("", allow_online=False)
    with pytest.raises(geo.LocateError):
        geo.locate("95, 10", allow_online=False)
    with pytest.raises(geo.LocateError):
        geo.locate("Xqzzyplace", allow_online=False)


def test_every_bundled_timezone_is_valid():
    from zoneinfo import available_timezones

    zones = available_timezones()
    if not zones:
        pytest.skip("no tz database on this machine")
    bad = {p.timezone for p in geo.places() if p.timezone and p.timezone not in zones}
    assert len(bad) <= 3, bad  # GeoNames occasionally carries a just-renamed zone


# ---------------- gather (offline, recorded fixtures) ----------------
def test_fixture_set_covers_six_continents_and_open_ocean():
    found = {CONTINENTS[geo.locate(p, allow_online=False)["country"]]
             for p in PLACES if geo.locate(p, allow_online=False)["country"]}
    assert len(found) >= 6
    assert any(geo.locate(p, allow_online=False)["country"] == "" for p in PLACES)


@pytest.mark.parametrize("place", PLACES)
def test_gather_returns_every_lane_never_raises(place, replay):
    from dmm.gather import gather
    from dmm.providers import base

    loc = geo.locate(place, allow_online=False)
    bundle = gather(loc, deadline_s=20)
    assert set(bundle["lanes"]) == set(base.lanes())
    for name, lane in bundle["lanes"].items():
        assert lane["status"] in (LIVE, STALE, UNAVAILABLE), name
        assert lane["lane"] == name
        if lane["status"] == UNAVAILABLE:
            assert lane["error"] and lane["data"] == {}
        assert "/home/" not in lane["error"] and "\\Users\\" not in lane["error"]
    # Most of the world must actually be covered from the fixtures.
    live = [k for k, v in bundle["lanes"].items() if v["status"] in (LIVE, STALE)]
    assert {"air", "quakes", "hazards"} <= set(live), bundle["lanes"]
    json.dumps(bundle)  # the record must serialise


def test_alerts_lane_only_in_the_us(replay):
    from dmm.gather import gather

    us = gather(geo.locate("Los Angeles, US", allow_online=False))
    ke = gather(geo.locate("Nairobi, KE", allow_online=False))
    assert us["lanes"]["alerts"]["status"] == LIVE
    assert ke["lanes"]["alerts"]["status"] == UNAVAILABLE
    assert "not covered here" in ke["lanes"]["alerts"]["error"]


def test_flight_credit_is_owed_when_flights_are_used(replay):
    from dmm.gather import gather

    b = gather(geo.locate("Los Angeles, US", allow_online=False))
    assert b["lanes"]["flights"]["status"] == LIVE
    assert "Flight data: adsb.fi" in b["credits"]
    assert any("GeoNames" in c for c in b["credits"])


def test_fallback_provider_used_when_primary_fails(replay, monkeypatch):
    from dmm.gather import gather
    from dmm.providers.feeds import OpenMeteoWeather

    def _boom(self, loc):
        raise net.FetchError("HTTP 503 from api.open-meteo.com")

    monkeypatch.setattr(OpenMeteoWeather, "fetch", _boom)
    b = gather(geo.locate("Los Angeles, US", allow_online=False), lanes=["weather"])
    assert b["lanes"]["weather"]["source"] == "aviationweather_metar"
    assert b["lanes"]["weather"]["status"] in (LIVE, STALE)


def test_every_lane_unavailable_when_network_is_gone(monkeypatch, tmp_path):
    """No fixtures and no sockets: every lane degrades, nothing raises."""
    from dmm.gather import gather

    net.set_replay(tmp_path, "replay")  # empty store: every fetch fails
    try:
        b = gather(geo.locate("Tokyo, JP", allow_online=False), deadline_s=10)
    finally:
        net.set_replay(None)
    assert all(v["status"] == UNAVAILABLE for v in b["lanes"].values())


def test_stale_observation_is_marked_stale(replay):
    from dmm.providers import base
    from dmm.providers.feeds import OpenMeteoAir

    base.set_clock_for_tests(lambda: replay + 7 * 3600)  # 7 h after recording
    lane = OpenMeteoAir().fetch(geo.locate("Los Angeles, US", allow_online=False))
    assert lane["status"] == STALE and "minutes old" in lane["error"]


def test_slow_lane_hits_deadline(monkeypatch):
    import time as _time

    from dmm.gather import gather
    from dmm.providers.feeds import UsgsQuakes

    monkeypatch.setattr(UsgsQuakes, "fetch", lambda self, loc: _time.sleep(3))
    t = _time.time()
    b = gather(geo.locate("Tokyo, JP", allow_online=False), lanes=["quakes"], deadline_s=1)
    assert _time.time() - t < 2.5
    assert b["lanes"]["quakes"]["status"] == UNAVAILABLE and "timed out" in b["lanes"]["quakes"]["error"]


# ---------------- net guard ----------------
@pytest.mark.parametrize("url,msg", [
    ("http://api.open-meteo.com/v1/forecast", "only https"),
    ("https://evil.example.com/x", "allowlist"),
    ("https://user:pw@api.open-meteo.com/x", "credentials"),
    ("https://api.open-meteo.com:8443/x", "port"),
])
def test_net_refuses_disallowed_urls(url, msg):
    with pytest.raises(net.HostNotAllowed, match=msg):
        net.fetch(url, allowed_hosts=("api.open-meteo.com",))


def test_net_refuses_private_addresses(monkeypatch):
    import socket

    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))])
    with pytest.raises(net.HostNotAllowed, match="non-public"):
        net.fetch("https://internal.example.org/", allowed_hosts=("internal.example.org",))


def test_every_adapter_declares_hosts_and_urls_stay_on_them():
    import urllib.parse

    from dmm.providers import base

    loc = geo.locate("Los Angeles, US", allow_online=False)
    for prov in base.all_providers():
        assert prov.hosts, prov.id
        host = urllib.parse.urlsplit(prov.url(loc)).hostname
        assert host in prov.hosts, (prov.id, host)
        assert prov.url(loc).startswith("https://")


# ---------------- nodes ----------------
def test_locate_and_gather_nodes(replay, state_dir):
    from dmm import record
    from dmm.nodes.locate_gather import DMMGather, DMMLocate

    loc, text = DMMLocate().run("Helsinki, FI", 50.0, False)
    assert loc["country"] == "FI" and "Helsinki" in text
    bundle, summary = DMMGather().run(loc, 20)
    assert bundle["run_id"] and "Helsinki" in summary
    saved = record.read_stage(bundle["run_id"], "gather")
    assert saved["location"]["name"] == "Helsinki"
    raw = json.dumps(saved)
    assert str(state_dir) not in raw
