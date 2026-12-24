"""Santa mode: who comes where, what the voice says, and a traveller who is always
labelled, never in front of a house that hides them, and never on a picture without sky."""
from __future__ import annotations

import calendar
import json
import math
import re
import shutil
from datetime import datetime, timezone

import pytest

from dmm import contracts, geo, santa, sun

np = pytest.importorskip("numpy")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
TIMBUKTU = (16.7735, -3.0074)
EVE = float(calendar.timegm((2026, 12, 24, 20, 0, 0)))
SANTA = {"team": "nine reindeer", "look": santa._SANTA, "way": "air"}


def _at(*parts) -> float:
    return float(calendar.timegm((*parts, 0, 0)))


def _bundle(place: str, now: float = EVE, mode: str = contracts.SANTA_NOW, **weather) -> dict:
    data = {"temp_c": 4.0, "condition": "overcast", "wind_kmh": 12, "wind_dir_deg": 200, "cloud_pct": 90, **weather}
    bundle = {"run_id": "", "location": geo.locate(place, allow_online=False), "credits": [], "created_at": now,
              "lanes": {"weather": {"status": "live", "data": data}}}
    bundle["santa"] = santa.plan(bundle, mode, now, use_map=False)
    return bundle


def _everyone() -> list:
    rows = [(country, one) for country, found in santa.TRADITIONS.items() for one in found]
    rows += [(country, one) for (country, _parts), found in santa.REGIONS.items() for one in found]
    return rows + [(country, {**one, **one["old"]}) for country, one in rows if one.get("old")]


# ---------------- who comes ----------------
def test_everyone_who_comes_can_be_drawn_and_named():
    from dmm import flight, sleigh

    seen = set()
    for country, one in _everyone():
        assert geo.country_name(country) and one["who"] and one["how"], country
        assert one["night"] in santa.WHEN, (country, one["night"])
        assert one["way"] in flight.SPEED and one["team"] in sleigh.TEAMS, (country, one["team"], one["way"])
        assert one["team"] in santa.RECEIVER or one["team"] == "bell", f"nobody gets the last present in {country}"
        key = json.dumps([one["team"], one["look"]], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        look = json.loads(json.dumps(one["look"]))            # as a helper process gets it
        bare = len(sleigh.build(one["team"], look, None).faces)
        for stride, present in ((0.3, None), *((None, present) for present in santa.PRESENTS)):
            mesh = sleigh.build(one["team"], dict(look, present=present, unpacked=bool(present)), stride)
            assert not present or len(mesh.faces) > bare, (country, one["team"], present)
            assert len(mesh.faces) > 20 and np.isfinite(mesh.points).all(), (country, one["team"])
            assert mesh.points[:, 2].min() > -1.5 and np.ptp(mesh.points[:, 0]) < 30, (country, one["team"])


@pytest.mark.parametrize("place, team, way", [
    ("Rome, IT", "nine reindeer", "air"), ("Damascus", "camel", "street"), ("Helsinki", "two reindeer", "street"),
    ("Moscow", "troika", "street"), ("Honolulu", "canoe", "air"), ("Munich", "bell", "air"),
    ("Warsaw", "horse sleigh", "street"), ("Reykjavik", "on foot", "street"),
])
def test_each_country_gets_its_own(place, team, way):
    plan = _bundle(place)["santa"]
    assert plan["team"] == team and way in (None, plan["way"])


def test_where_no_custom_is_known_the_report_says_so():
    told = " ".join(santa.story(_bundle("Lima"), EVE, [], 0))
    assert "If Peru has a gift-bringer of its own, we have not met yet." in told and "on a visit" in told


@pytest.mark.parametrize("now, said", [
    (_at(2026, 12, 23, 20), "That is tomorrow"), (_at(2026, 12, 24, 20), "That is tonight"), (_at(2026, 12, 25, 2), "That is tonight"),
    (_at(2026, 12, 25, 12), "That was last night, so tonight is an encore"), (_at(2026, 12, 26, 12), "That was 2 nights ago"),
    (_at(2026, 12, 20, 12), "That is 4 nights away, so tonight is a rehearsal"), (_at(2027, 6, 20, 12), "187 nights away, so tonight is a very early"),
])
def test_the_story_knows_the_date(now, said):
    from dmm import sun

    assert sun._zone("Europe/Dublin")
    assert said in " ".join(santa.story(_bundle("Dublin", now), now, [], 0))


def test_christmas_eve_is_the_night_wherever_somebody_comes_on_it():
    """On December 24 nobody hears of 12 or 346 nights while somebody is on the way there."""
    late = {country for country, found in santa.TRADITIONS.items() if not any(one["night"] == santa.CHRISTMAS_EVE for one in found)}
    assert late == {"UA", "RU", "GE", "AM", "GR", "CY", "TR"}
    for ones in santa.REGIONS.values():
        assert any(one["night"] == santa.CHRISTMAS_EVE for one in ones)


@pytest.mark.parametrize("place, now, mode, who, after", [
    ("Rome, IT", (2026, 12, 24, 20), contracts.SANTA_NOW, "Babbo Natale", "And on the night of January 5 comes La Befana."),
    ("Rome, IT", (2026, 12, 26, 20), contracts.SANTA_NOW, "Babbo Natale", "comes La Befana."), ("Rome, IT", (2027, 1, 2, 20), contracts.SANTA_NOW, "La Befana", ""),
    ("Rome, IT", (2026, 12, 24, 20), contracts.SANTA_OLD, "La Befana", ""), ("Madrid", (2026, 12, 24, 20), contracts.SANTA_NOW, "Papá Noel", "come the three kings."),
    ("Amsterdam", (2026, 12, 4, 20), contracts.SANTA_NOW, "Sinterklaas", "And on Christmas Eve comes the Kerstman."),
    ("Amsterdam", (2026, 12, 25, 20), contracts.SANTA_NOW, "the Kerstman", ""), ("Liege, BE", (2026, 12, 4, 20), contracts.SANTA_NOW, "Saint Nicolas", "Père Noël."),
    ("Gent, BE", (2026, 12, 4, 20), contracts.SANTA_NOW, "Sinterklaas", "the Kerstman."), ("Geneva", (2026, 12, 24, 20), contracts.SANTA_NOW, "Père Noël", ""),
    ("Geneva", (2026, 12, 24, 20), contracts.SANTA_OLD, "the Christ Child, Enfant Jésus", ""), ("Lugano, CH", (2026, 12, 24, 20), contracts.SANTA_NOW, "Babbo Natale", ""),
    ("Zurich", (2026, 12, 6, 12), contracts.SANTA_NOW, "Samichlaus", "Christkind."), ("Budapest", (2026, 12, 24, 20), contracts.SANTA_NOW, "the Christ Child, Jézuska", ""),
    ("Honolulu", (2026, 12, 24, 20), contracts.SANTA_NOW, "Santa, or Kanakaloka", ""), ("Damascus", (2026, 12, 24, 20), contracts.SANTA_NOW, "a camel", ""),
])
def test_who_comes_depends_on_the_night_the_region_and_the_mode(place, now, mode, who, after):
    bundle = _bundle(place, _at(*now), mode)
    told = " ".join(santa.story(bundle, _at(*now), [], 0))
    assert bundle["santa"]["who"] == who and after in told and ("And on the night of" in told or "And on Christmas Eve" in told) == bool(after)


@pytest.mark.parametrize("now, said, away", [
    ((2026, 12, 23, 12), "Next comes Candle-Stealer. One comes tonight.", 0), ((2026, 12, 24, 20), "All thirteen are in town tonight", 0),
    ((2026, 12, 25, 3), "All thirteen are in town tonight", 0), ((2026, 12, 25, 12), "Twelve of them are still in town", 0),
    ((2027, 1, 4, 12), "Two of them are still in town", 0), ((2027, 1, 5, 12), "Only one of them is still in town, and he goes home tomorrow", 0),
    ((2027, 1, 6, 12), "Next comes Sheep-Cote Clod. That is 339 nights away", 339), ((2026, 12, 9, 12), "Next comes Sheep-Cote Clod. That is 2 nights away", 2),
])
def test_the_yule_lads_come_and_go_one_a_day(now, said, away):
    bundle = _bundle("Reykjavik", _at(*now))
    assert said in " ".join(santa.story(bundle, _at(*now), [], 0)) and bundle["santa"]["away"] == away


def test_the_flight_is_by_night_and_takes_the_forecast_for_it():
    noon = _at(2026, 12, 24, 12)
    bundle = _bundle("Dublin", noon)
    times = [noon - 3600 * 5 + 3600 * k for k in range(31)]
    hours = {"time": times, "temp_c": [float(k) for k in range(31)], "humidity_pct": [70] * 31, "code": [3] * 31,
             "cloud_pct": [80] * 31, "wind_kmh": [10] * 31}
    plan = santa.plan(bundle, contracts.SANTA_NOW, noon, use_map=False, hours=hours)
    assert plan["at"] == noon + 11.5 * 3600                     # half past eleven that evening
    assert plan["weather"]["temp_c"] == pytest.approx(16.5, abs=0.6)
    assert santa.plan(bundle, contracts.SANTA_NOW, _at(2026, 12, 24, 22), use_map=False)["at"] == _at(2026, 12, 24, 22)


def test_a_run_before_breakfast_waits_for_the_coming_night():
    early, late = _at(2026, 12, 24, 6), _at(2026, 12, 24, 3)
    assert santa.plan(_bundle("Dublin", early), contracts.SANTA_NOW, early, use_map=False)["at"] == _at(2026, 12, 24, 23) + 1800
    assert santa.plan(_bundle("Dublin", late), contracts.SANTA_NOW, late, use_map=False)["at"] == late


def test_midsummer_in_the_north_still_gets_a_flight():
    plan = _bundle("Tromso", _at(2026, 6, 21, 12))["santa"]
    assert 0 < plan["at"] - _at(2026, 6, 21, 12) < 86400


# ---------------- what the voice says ----------------
def test_the_voice_counts_the_yule_lads_that_are_drawn():
    bundle = _bundle("Reykjavik")
    bundle["santa"].update(mapped=True, sights=[])
    told = " ".join(santa.story(bundle, EVE, [], 0))
    assert "Come along with four of them, down the real streets of Reykjav" in told and len(bundle["santa"]["look"]["file"]) == 4
    for now, count in (((2027, 1, 5, 12), 1), ((2027, 1, 4, 12), 2), ((2027, 1, 1, 12), 4), ((2026, 12, 11, 20), 1), ((2026, 12, 13, 20), 3), ((2026, 7, 1, 12), 4)):
        assert len(_bundle("Reykjavik", _at(*now))["santa"]["look"]["file"]) == count, now
    assert len(santa._LADS["file"]) == 4                          # the one in the table stays as it is


def test_a_midsummer_night_is_short():
    """In Reykjavik the sun sets a few minutes after midnight in June, and rises the same morning."""
    now = _at(2026, 6, 21, 12)
    bundle = _bundle("Reykjavik", now)
    told = santa._night_line(bundle["location"], datetime.fromtimestamp(now, sun._zone("Atlantic/Reykjavik")))
    assert "about 3 hours" in told
    assert "about 20 hours" in santa._night_line(bundle["location"], datetime.fromtimestamp(EVE, sun._zone("Atlantic/Reykjavik")))


def test_the_present_is_for_the_animal_that_walks_along():
    bundle = _bundle("Zurich, CH", _at(2026, 12, 6, 19))
    bundle["santa"].update(mapped=True, sights=[])
    assert bundle["santa"]["look"]["beside"] == "donkey" and ", for the donkey." in " ".join(santa.story(bundle, _at(2026, 12, 6, 19), [], 0))


def test_there_is_one_last_present_also_when_an_animal_walks_along():
    from dmm import sleigh

    look = {**santa._SANTA, "beside": "donkey"}
    size = {name: len(sleigh.build("on foot", {**look, "present": name, "unpacked": True}, None).points) - len(sleigh.build("on foot", look, None).points)
            for name in santa.PRESENTS}
    alone = {name: len(sleigh.build("on foot", {**santa._SANTA, "present": name, "unpacked": True}, None).points)
             - len(sleigh.build("on foot", santa._SANTA, None).points) for name in santa.PRESENTS}
    assert size == alone and all(size.values())


def test_without_a_street_the_way_keeps_clear_of_the_houses_and_is_not_called_one():
    """A hamlet whose map has houses and no road."""
    from dmm import flight, place_scene

    def house(x, y):
        return place_scene.Building(np.array([(x - 6.0, y - 6.0), (x - 6.0, y + 6.0), (x + 6.0, y + 6.0), (x + 6.0, y - 6.0)]), 12.0, 0.0, None, True, (x, y))

    place = place_scene.Place(66.5, 25.7, buildings=[house(30.0 * k, 4.0 * k) for k in range(-7, 8)])
    route = flight.find_route(place)
    assert not route.street and not route.roof.any()
    loc = geo.locate("Rovaniemi, FI", allow_online=False)
    said = santa._way_line({"way": "street", "mapped": True, "street": False, "sights": [], "look": {}}, loc)
    assert said == "Come along, right across Rovaniemi."


def test_the_last_present_is_the_one_that_is_drawn():
    """It differs from place to place, never between two reports about one, and the lone bell keeps the scarf."""
    seen = set()
    for place in ("Oslo", "Chicago, US", "Lima", "Sydney, AU", "Rome, IT", "Duluth, US", "Honolulu"):
        bundle = _bundle(place)
        present = bundle["santa"]["look"]["present"]
        what, why = santa.PRESENTS[present]
        told = " ".join(santa.story(bundle, EVE, [], 0))
        assert f"It is {what}, for {santa.RECEIVER[bundle['santa']['team']]}. {why}" in told
        assert _bundle(place)["santa"]["look"]["present"] == present
        seen.add(present)
    assert seen == set(santa.PRESENTS)
    munich = _bundle("Munich")
    assert munich["santa"]["look"]["present"] == "scarf" and "It is a scarf, so it goes to the bell" in " ".join(santa.story(munich, EVE, [], 0))


def test_the_story_tells_only_what_the_data_says():
    bundle = _bundle("Oslo", temp_c=-6.4)
    lines = santa.story(bundle, EVE, [], 0)
    told = " ".join(lines)
    assert "This is Oslo, Norway." in told and "-6 degrees" in told.replace("minus 6", "-6")
    assert told.count(santa.REVEAL) == 1 and 0.4 < told.index(santa.REVEAL) / len(told) < 0.95
    assert "aircraft" not in told and "camera" not in told.lower().replace("no live camera", "")
    assert all(line.strip().endswith((".", "!")) for line in lines)
    assert 60 < len(told.split()) < 220


@pytest.mark.parametrize("level, km, told", [("Green", 921, False), ("Green", 120, True), ("Red", 921, True)])
def test_a_story_leaves_out_small_faraway_alerts(level, km, told):
    from dmm import distill

    bundle = _bundle("Rome, IT")
    bundle["lanes"]["hazards"] = {"status": "live", "data": {"count": 1, "events": [{"alert": level, "type": "drought", "distance_km": km}]}}
    assert ("GDACS" in " ".join(santa.story(bundle, EVE, [], 0))) == told
    assert distill.alert_lines(bundle)                    # a normal report still has it


def test_the_old_ways_are_told_as_old():
    told = " ".join(santa.story(_bundle("London, GB", mode=contracts.SANTA_OLD), EVE, [], 0))
    assert "Around 1900" in told
    assert "1900" not in " ".join(santa.story(_bundle("London, GB"), EVE, [], 0))


def test_the_script_node_never_rewrites_a_story(monkeypatch, state_dir):
    from dmm.nodes import script

    monkeypatch.setattr(script, "rewrite_narration", lambda *_a, **_k: pytest.fail("the story was rewritten"), raising=False)
    node = script.DMMScript()
    out = getattr(node, node.FUNCTION)(_bundle("Rome, IT"), "calm documentary", True, 0, shots=[])
    assert santa.REVEAL in json.dumps(out[0] if isinstance(out, tuple) else out["result"][0])


# ---------------- the switch ----------------
def test_the_switch_is_off_and_last_so_old_graphs_load():
    from dmm.nodes.locate_gather import DMMSceneSource

    inputs = DMMSceneSource.INPUT_TYPES()
    options, extra = inputs["optional"]["santa_mode"]
    assert list(inputs["optional"]) == ["santa_mode", "ai_pictures"] and options == list(contracts.SANTA_MODES)
    assert extra["default"] == contracts.SANTA_OFF == options[0]
    assert santa.plan({"location": {}}, contracts.SANTA_OFF, 0.0) is None


def test_off_leaves_the_bundle_alone_and_on_marks_it(monkeypatch, state_dir):
    from dmm import scene
    from dmm.nodes import locate_gather

    given = []
    monkeypatch.setattr(scene, "choose_scenes", lambda bundle, *_a, **_k: (given.append(bundle), ([], [], []))[1])
    monkeypatch.setattr("dmm.providers.feeds.OpenMeteoHours.fetch", lambda self, _loc: {"status": "live", "data": None, "ahead": self.ahead})
    bundle = {k: v for k, v in _bundle("Rome, IT").items() if k != "santa"}
    node = locate_gather.DMMSceneSource()
    run = getattr(node, node.FUNCTION)
    run(bundle, 3, True, True, 0)
    run(bundle, 3, True, True, 0, True, contracts.SANTA_NOW)
    assert "santa" not in given[0] and "santa" not in bundle
    assert given[1]["santa"]["who"] == "Babbo Natale" and given[1]["lanes"]["hours"]["ahead"] == 26
    assert "hours" not in bundle["lanes"]
    json.dumps(given[1]["santa"])


def test_the_forecast_for_the_night_brings_its_credit(monkeypatch):
    from dmm.nodes.locate_gather import _with_santa
    from dmm.providers.feeds import OpenMeteoHours

    bundle = {k: v for k, v in _bundle("Rome, IT").items() if k != "santa"}
    monkeypatch.setattr(OpenMeteoHours, "fetch", lambda _self, _loc: {"status": "live", "data": None})
    assert _with_santa(bundle, contracts.SANTA_NOW, False)["credits"] == [OpenMeteoHours.credit] and bundle["credits"] == []
    assert _with_santa(dict(bundle, credits=[OpenMeteoHours.credit]), contracts.SANTA_NOW, False)["credits"] == [OpenMeteoHours.credit]
    monkeypatch.setattr(OpenMeteoHours, "fetch", lambda _self, _loc: {"status": "failed", "data": None})
    assert _with_santa(bundle, contracts.SANTA_NOW, False)["credits"] == []


@pytest.mark.parametrize("day, hour, lad, away", [
    (24, 2, "Candle-Stealer", 0), (12, 2, "Sheep-Cote Clod", 0), (12, 20, "Gully Gawk", 0), (23, 20, "Candle-Stealer", 0),
])
def test_after_midnight_it_is_still_the_night_of_the_same_yule_lad(day, hour, lad, away):
    from datetime import datetime

    assert santa._yule_lad(datetime(2026, 12, day, hour)) == (lad, away)


@pytest.mark.parametrize("place, hat", [("Cartagena, CO", False), ("Sydney, AU", True)])
def test_a_straw_hat_needs_somebody_to_wear_it(place, hat):
    bundle = _bundle(place, temp_c=28.0)
    told = " ".join(" ".join(santa.story(bundle, EVE + k * 86400, [], 0)) for k in range(4))
    assert (bundle["santa"]["look"].get("hat") == "straw") == hat and (hat or "straw hat" not in told)


@pytest.mark.parametrize("place, mapped, said, never", [
    ("Rome, IT", True, "over the real streets of Rome", "made up"), ("Rome, IT", False, "no street map of Rome", "real streets"),
    ("Rome, IT", None, "through the night of Rome", "real streets"), ("23.5, 11", False, "across the empty land", "water"),
    ("0, -160", False, "over the water", "streets"), ("-37.07, -12.31", True, "over the real roads out here", "water"),
])
def test_the_voice_says_what_the_flight_can_show(place, mapped, said, never):
    bundle = _bundle(place)
    bundle["santa"]["mapped"] = mapped
    told = " ".join(santa.story(bundle, EVE, [], 0))
    assert said in told and never not in told
    assert ("Sleep well" in told) == (place == "Rome, IT")


# ---------------- labels ----------------
def test_every_picture_with_the_traveller_says_so():
    from dmm import day

    assert {contracts.SANTA_LABEL, contracts.SANTA_SKY_LABEL} <= set(contracts.MAP_LABELS)
    assert set(day.SANTA_LABELS) == set(day.LABELS) and set(day.SANTA_LABELS.values()) <= set(contracts.SYNTHETIC_LABELS)
    assert not set(day.SANTA_LABELS.values()) & set(day.LABELS.values())
    assert {contracts.CAMERA_FILM_SANTA_LABEL, contracts.CAMERA_INSET_SANTA_LABEL} <= set(contracts.CAMERA_LABELS)
    for label in (contracts.SANTA_LABEL, contracts.SANTA_SKY_LABEL, *day.SANTA_LABELS.values()):
        assert "not a live view" in label


def test_a_drawn_day_is_labelled_for_what_is_in_it(replay_map):
    from dmm.scene import choose_scenes

    now = replay_map
    hours = {"time": [now - 90000 + 3600 * k for k in range(28)], "temp_c": [25.0] * 28, "humidity_pct": [20] * 28, "code": [0] * 28,
             "cloud_pct": [0] * 28, "wind_kmh": [5] * 28}
    loc = geo.locate("Timbuktu, ML", allow_online=False)
    bundle = {"run_id": "", "location": loc, "lanes": {"hours": {"status": "live", "data": hours}}, "credits": [], "created_at": now}
    bundle["santa"] = santa.plan(bundle, contracts.SANTA_NOW, now)
    shots, _credits, _notes = choose_scenes(bundle, 3, use_cameras=False, use_satellite=False)
    marked = [s for s in shots if s["label"] == contracts.DAY_MAP_SANTA_LABEL]
    plain = [s for s in shots if s["label"] == contracts.DAY_MAP_LABEL]
    assert len(marked) + len(plain) == 3 and marked
    assert all("santa" in s["drawing"] for s in marked) and not any("santa" in s["drawing"] for s in plain)
    json.dumps(shots)


@pytest.mark.parametrize("place, home, gold", [("Sydney, AU", ("the North Pole", 90.0, 0.0), True), ("Rovaniemi, FI", ("Korvatunturi", 68.07, 29.32), False),
                                               ("Vienna, AT", None, False)])
def test_the_way_from_home_is_drawn_on_the_globe_and_said_so(place, home, gold, monkeypatch, state_dir):
    from dmm import drawing, globe

    seen = {}
    monkeypatch.setattr(globe.Opener, "_load_tiles", lambda self: None)
    monkeypatch.setattr(drawing, "pictures", lambda job: seen.update(json.loads(json.dumps(job))) or [])
    monkeypatch.setattr(globe, "_write_clip", lambda _pictures, *_a: 12)
    loc = geo.locate(place, allow_online=False)
    clip, _credits = globe.render_opener(loc, EVE, (416, 240), 25.0, "", home)
    assert clip["label"] == (contracts.MAP_SANTA_LABEL if gold else contracts.MAP_LABEL) and clip["label"] in contracts.MAP_LABELS
    draw, plain = globe.opener_painter(seen), globe.opener_painter({k: v for k, v in seen.items() if k != "home"})
    changed = [int((np.abs(np.asarray(draw(i)).astype(int) - np.asarray(plain(i)).astype(int)).max(axis=2) > 40).sum()) for i in (0, 65, 174)]
    assert changed[0] == changed[2] == 0 and (changed[1] > 60) == gold, changed


def test_a_story_told_without_a_map_is_not_flown_over_one(monkeypatch, state_dir):
    from dmm import day, drawing, flight, globe

    seen = {}
    monkeypatch.setattr(day, "town", lambda *_a: pytest.fail("the map was switched off"))
    monkeypatch.setattr(drawing, "pictures", lambda job: seen.update(job) or [])
    monkeypatch.setattr(globe, "_write_clip", lambda _pictures, *_a: 500)
    monkeypatch.setattr(globe, "_clip", lambda _name, _out, frames, _fps, _t, label: {"label": label, "frames": frames})
    clip, _credits = flight.render_flight(_bundle("Rome, IT"), EVE, 20.0, (416, 240), 25.0, 12.0)
    assert clip["label"] == contracts.SANTA_SKY_LABEL and seen["worked_out"] is None


def test_the_strip_says_when_it_is_a_forecast():
    from dmm import hud

    now = _at(2026, 12, 24, 12)
    hours = {"time": [now - 3600 + 3600 * k for k in range(20)], "temp_c": [1.0] * 20, "humidity_pct": [70] * 20, "code": [3] * 20,
             "cloud_pct": [80] * 20, "wind_kmh": [10] * 20}
    bundle = {"location": geo.locate("Dublin", allow_online=False), "created_at": now, "lanes": {"hours": {"status": "live", "data": hours}}}
    assert hud._lines_at(bundle, now + 11 * 3600, "minute")[1].startswith("FORECAST")
    assert not hud._lines_at(bundle, now, "minute")[1].startswith("FORECAST")


def test_a_long_last_clip_keeps_its_credits_for_the_end(monkeypatch, state_dir):
    from dmm import hud
    from dmm.assemble import mux

    seen = []
    monkeypatch.setattr(mux, "_video_size", lambda _p: (416, 240))
    monkeypatch.setattr(mux, "_run_fed", lambda _argv, chunks, _step: list(chunks))
    monkeypatch.setattr(hud, "overlay_image", lambda size, label, top="", strip="", credits="", style="": (seen.append(credits), _street())[1])
    clip = {"shot_id": "santa", "mp4_path": "clips/x.mp4", "frames": 500, "fps": 25.0, "source_kind": contracts.SRC_MAP, "label": contracts.SANTA_LABEL,
            "film": {"times": [EVE + k for k in range(20)], "show": 25, "clock": "minute"}}
    bundle = {"location": geo.locate("Dublin", allow_online=False), "lanes": {}, "credits": ["Map: x"], "created_at": EVE}
    hud.burn_overlays([dict(clip, credits_s=6.0)], bundle, EVE)
    assert [bool(c) for c in seen] == [False] * 14 + [True] * 6
    seen.clear()
    hud.burn_overlays([clip], bundle, EVE)
    assert all(seen) and len(seen) == 20


# ---------------- the flight ----------------
@pytest.fixture
def town(replay_map):
    from dmm import place_scene

    return place_scene.load(*TIMBUKTU)


@pytest.mark.parametrize("team, look, way", [("nine reindeer", santa._SANTA, "air"), ("three camels", santa._KINGS, "street"),
                                             ("donkey", santa._SANTA, "roofs")])
def test_the_flight_stays_clear_of_the_houses(town, team, look, way):
    from dmm import flight

    f = flight.Flight(town, team, look, way, 24.0, reveal=13.0)
    names = [name for name, *_ in f.scenes]
    assert names == ["chase", "corner", "stop", "farewell"] and f.scenes[-1][2] == 24.0
    assert all(a[2] == b[1] for a, b in zip(f.scenes, f.scenes[1:]))
    for t in np.arange(0.0, 24.0, 0.7):
        eye, target = f.view(t).eye, f.view(t).target
        assert all(map(math.isfinite, (*eye, *target))), t
        assert eye[2] > flight.roofs_near(f.place.buildings, [eye[:2]], 0.01)[0], f"the camera is inside a house at {t:.1f} s"
        if way == "air" and f.scene(t)[0] == "chase":
            x, y, z, *_ = f.pose(t, "chase")
            assert z > flight.roofs_near(f.place.buildings, [(x, y)], 0.5)[0], f"through a roof at {t:.1f} s"
    assert not f.opened(12.9 - 2) and f.opened(23.0)


def test_the_traveller_is_never_lost_behind_a_house(replay_map):
    """A block of tall houses all round: the camera and the way out must cope with it."""
    from dmm import flight, place_scene

    blocks = [_house(x, y, x + 26, y + 26, 14 + (x * 7 + y * 3) % 23) for x in range(-300, 300, 40) for y in range(-300, 300, 40)]
    roads = [(8, np.array([(-300.0, y - 7), (300.0, y - 7)])) for y in range(-300, 300, 40)]
    f = flight.Flight(place_scene.Place(41.9, 12.5, buildings=blocks, roads=roads), "broom", santa._BEFANA, "air", 22.0, 10.0)
    lost = {}
    for name, a, b in f.scenes:
        gone = []
        for t in np.arange(a + 0.1, b, 0.5):
            x, y, z, *_ = f.pose(t, name)
            gone.append(f._hidden(f.view(t).eye, [(x, y, z + f.tall * 0.5)]))
        lost[name] = sum(gone) / len(gone)
    assert lost["chase"] == lost["stop"] == lost["farewell"] == 0 and lost["corner"] < 0.35, lost
    assert f._hidden((0.0, -7.0, 5.0), [(0.0, 60.0, 5.0)]) == 1            # the check itself can fail


def test_footpaths_lie_under_the_street():
    from dmm import place_scene

    street, path = np.array([(0.0, 0.0), (0.0, 80.0)]), np.array([(-20.0, 24.0), (20.0, 24.0)])
    view = place_scene.View((0.0, 0.0, 9.0), (0.0, 30.0, 0.0))

    def picture(roads):
        return place_scene.draw(place_scene.Place(41.9, 12.5, roads=roads), view, {"cloud_pct": 90}, EVE, (416, 240), supersample=1.0,
                                figure=_Marked((0.0, 300.0, 200.0)))

    x, y, _far = place_scene._Lens(view, 416, 240).spot(0.0, 24.0, 0.0, near=1.0)
    alone, both = picture([(12, street)]), picture([(12, street), (3, path)])
    assert both.getpixel((int(x), int(y))) == alone.getpixel((int(x), int(y)))
    assert both.getpixel((int(x) + 120, int(y))) != alone.getpixel((int(x) + 120, int(y)))


def test_helpers_get_the_same_flight(town):
    from dmm import flight

    a = flight.Flight(town, "white horse", santa._BISHOP, "roofs", 22.0, 12.0)
    b = flight.Flight(town, "white horse", json.loads(json.dumps(santa._BISHOP)), "roofs", 22.0, 12.0,
                      worked_out=json.loads(json.dumps(a.worked_out())))
    for t in (0.0, 3.3, 9.0, 12.5, 16.0, 21.9):
        assert a.view(t) == b.view(t) and a.pose(t, a.scene(t)[0]) == pytest.approx(b.pose(t, b.scene(t)[0]))


class _Marked:
    """A bright block in place of the team, to count what is left of it in the picture."""

    def __init__(self, at):
        self.at = [(at[0], at[1] + k, at[2]) for k in (-0.5, 0.0, 0.5)]

    def paint(self, img, lens):
        from PIL import ImageDraw

        x, y, *_ = lens.spot(*self.at[1])
        ImageDraw.Draw(img).rectangle((x - 9, y - 9, x + 9, y + 9), fill=(255, 0, 255))


def _house(x0, y0, x1, y1, height):
    from dmm.place_scene import Building

    return Building(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float), height, 0.0, None, True, ((x0 + x1) / 2, (y0 + y1) / 2))


@pytest.mark.parametrize("houses, seen", [
    ([], True),
    ([_house(-8, 20, 8, 30, 25)], False),               # between the camera and the team
    ([_house(-8, 60, 8, 70, 25)], True),                # behind the team
    ([_house(12, 20, 30, 30, 25)], True),               # beside the line of sight
    ([_house(-40, 18, -6, 34, 25), _house(6, 18, 40, 34, 25)], True),      # a street with the team in it
])
def test_a_house_in_front_hides_the_traveller_and_no_other_does(houses, seen):
    from dmm import place_scene

    place = place_scene.Place(41.9, 12.5, buildings=list(houses))
    view = place_scene.View((0.0, 0.0, 6.0), (0.0, 45.0, 5.0))
    img = place_scene.draw(place, view, {"cloud_pct": 0}, EVE, (416, 240), supersample=1.0, figure=_Marked((0.0, 45.0, 5.0)))
    pink = (np.asarray(img, int) @ (1, -2, 1) > 300).sum()
    assert pink > 200 if seen else pink == 0


def test_a_wall_beside_the_camera_does_not_cover_the_picture():
    from dmm import place_scene

    place = place_scene.Place(41.9, 12.5, buildings=[_house(3, -40, 20, 90, 18)])       # runs past the camera on the right
    view = place_scene.View((0.0, 0.0, 6.0), (0.0, 45.0, 5.0))
    bare = place_scene.draw(place_scene.Place(41.9, 12.5), view, {"cloud_pct": 0}, EVE, (416, 240), supersample=1.0, figure=_Marked((0.0, 45.0, 5.0)))
    img = place_scene.draw(place, view, {"cloud_pct": 0}, EVE, (416, 240), supersample=1.0, figure=_Marked((0.0, 45.0, 5.0)))
    changed = (np.abs(np.asarray(img, int) - np.asarray(bare, int)).sum(axis=2) > 24)
    assert changed[:, 300:].mean() > 0.4 and changed[:, :200].mean() < 0.02


@needs_ffmpeg
def test_the_flight_is_a_labelled_clip_even_at_sea(monkeypatch, state_dir):
    from dmm import day, flight

    monkeypatch.setattr(day, "town", lambda *_a: None)
    monkeypatch.setattr(flight, "SHORTEST_S", 1.2)
    now = _at(2026, 12, 24, 12)
    bundle = {"run_id": "", "location": geo.locate("30.0, -40.0", allow_online=False), "lanes": {}, "created_at": now}
    bundle["santa"] = santa.plan(bundle, contracts.SANTA_NOW, now)
    clip, credits = flight.render_flight(bundle, now, 1.2, (208, 120), 25, None)
    assert clip["label"] == contracts.SANTA_SKY_LABEL and clip["source_kind"] == contracts.SRC_MAP and credits == []
    assert clip["frames"] == 30 and clip["film"]["times"][0] == bundle["santa"]["at"] and 0 < clip["postcard_s"] < 1.2


@pytest.mark.parametrize("seconds", [20.0, 24.0, 45.0, 70.0])
@pytest.mark.parametrize("reveal", [None, 0.0, 12.0, 60.0])
def test_the_postcard_from_the_sea_has_the_traveller_on_it(seconds, reveal):
    from dmm import flight, visitor

    turn = flight._sea_turn(seconds, reveal)
    at = min(turn + 0.5 * (seconds - turn), seconds - flight.CREDITS_S - 1)            # as in assemble._postcard
    then = visitor.Crossing(SANTA, (1664, 960), seconds - turn, 0.27 * 960, lambda _u: 400, 1.2, -0.2)
    x, half = then.start + (then.end - then.start) * (at - turn) / then.seconds, then.long * then.lens.f / then.away / 2
    assert at > turn and 0 < x - half and x + half < 1664


@pytest.fixture
def ending(monkeypatch, state_dir):
    """The end of a report with stand-ins for every clip, in the order they were asked for."""
    from dmm import flight, globe
    from dmm.nodes import assemble

    made = []

    def clip(name):
        def make(*args, **_k):
            seconds = next((a for a in args if isinstance(a, float) and 0 < a < 1000), 8.0) if name != "opener" else 8.0
            made.append((name, seconds))
            return {"shot_id": name, "frames": math.ceil(seconds * 25), "fps": 25.0}, []
        return make

    monkeypatch.setattr("dmm.assemble.mux._video_size", lambda _p: (416, 240))
    monkeypatch.setattr(globe, "render_opener", clip("opener"))
    monkeypatch.setattr(globe, "render_flyover", clip("flyover"))
    monkeypatch.setattr(flight, "render_flight", clip("flight"))
    one = {"shot_id": "s01", "mp4_path": "x.mp4", "frames": 100, "fps": 25.0}

    def run(seconds, opener, fill):
        made.clear()
        clips, _b = assemble._with_map_clips([one], {"seconds": seconds}, _bundle("Rome, IT"), opener, fill)
        shown = sum(c["frames"] / c["fps"] for c in clips) - assemble_fade() * (len(clips) - 1)
        return [c["shot_id"] for c in clips], shown
    return run


def assemble_fade() -> float:
    from dmm.assemble.mux import CROSSFADE_S

    return CROSSFADE_S


def test_santa_comes_even_with_opener_and_flyover_off(ending):
    names, shown = ending(30.0, False, False)
    assert names == ["s01", "flight"] and shown >= 30.0


@pytest.mark.parametrize("seconds, opener, names", [
    (50.0, True, ["opener", "s01", "flight"]), (70.0, True, ["opener", "s01", "flyover", "flight"]), (70.0, False, ["s01", "flyover", "flight"]),
])
def test_a_long_story_over_few_shots_never_ends_on_a_frozen_picture(ending, seconds, opener, names):
    from dmm import flight

    got, shown = ending(seconds, opener, True)
    assert got == names and seconds <= shown < seconds + 6
    got, shown = ending(seconds, opener, False)
    assert "flyover" not in got and shown >= seconds, "without the flyover the flight is longer"
    assert flight.LONGEST_S == 45.0


def test_a_postcard_that_fails_does_not_cost_the_report(monkeypatch, state_dir):
    from dmm.nodes import assemble

    clip = {"shot_id": "s01", "mp4_path": "x.mp4", "frames": 100, "fps": 25.0}
    monkeypatch.setattr(assemble, "_with_map_clips", lambda clips, _v, bundle, *_a: (clips, bundle))
    monkeypatch.setattr("dmm.hud.burn_overlays", lambda clips, **_k: clips)
    monkeypatch.setattr("dmm.acceptance.check_clips", lambda _clips: None)
    monkeypatch.setattr("dmm.assemble.mux_report", lambda *_a, **_k: "report.mp4")
    bundle = _bundle("Rome, IT")
    assert assemble.DMMAssemble().execute([clip], {"seconds": 4.0}, music="off", bundle=bundle)["result"] == ("report.mp4",)


@pytest.mark.parametrize("team, look, way", [("nine reindeer", santa._SANTA, "air"), ("three camels", santa._KINGS, "street"),
                                             ("on foot", santa._LADS, "street"), ("donkey", santa._SANTA, "roofs")])
def test_every_sight_the_story_names_lies_beside_the_way_travelled(town, team, look, way):
    import dataclasses

    from dmm import flight

    route = flight.find_route(town).points
    sights = [(f"Sight {k}", float(route[k][0]) + 30, float(route[k][1])) for k in range(15, len(route), 45)]
    place = dataclasses.replace(town, landmarks=sights) if dataclasses.is_dataclass(town) else town
    named = flight.sights_on_the_way(place, team, look, way)
    assert named, "a way this full of sights has one to name"
    at = {name: (x, y) for name, x, y in sights}
    for seconds in (20.0, 45.0):
        for reveal in (0.3 * seconds, 0.8 * seconds):
            f = flight.Flight(place, team, look, way, seconds, reveal, sights=named)
            stop = next(a for name, a, _b in f.scenes if name == "stop")
            way_there = [f.pose(t, f.scene(t)[0])[:2] for t in np.arange(0.0, stop, 0.6)]
            for name in named:
                gap = min(math.dist(p, at[name]) for p in way_there)
                assert gap <= flight.BESIDE_M + 5, (name, round(gap), seconds, reveal)
    ahead = (route[1] - route[0]) / math.dist(route[1], route[0])
    behind = dataclasses.replace(town, landmarks=[("Left Behind", *(route[0] - 100 * ahead))])       # nobody starts at the first metre
    assert flight.sights_on_the_way(behind, team, look, way, flight.find_route(town)) == []


# ---------------- roofs ----------------
@pytest.mark.parametrize("shape", ["gabled", "hipped", "skillion", "pyramidal", "dome"])
def test_roofs_stand_on_their_walls(shape):
    from dmm import roofs

    faces, eaves = roofs.build(np.array([(0, 0), (14, 0), (14, 9), (0, 9)], float), 0.0, 12.0, shape)
    points = np.concatenate(faces)
    assert 3 <= eaves < 12 and points[:, 2].min() >= eaves - 1e-6 and points[:, 2].max() == pytest.approx(12.0, abs=0.01)
    assert points[:, 0].min() > -0.5 and points[:, 0].max() < 14.5
    assert roofs.build(np.array([(0, 0), (14, 0), (14, 9), (0, 9)], float), 0.0, 12.0, "onion")[0] == []       # not known: flat


def test_no_answer_means_flat_roofs(town, monkeypatch):
    from dmm import maptiles, roofs

    def busy(*_a, **_k):
        raise maptiles.MapUnavailable("504")

    monkeypatch.setattr(maptiles, "_cached", busy)
    assert roofs.fetch(*TIMBUKTU, 400.0) == [] and roofs.put_on(town, []) == 0


# ---------------- the real films ----------------
def _street(sky=(120, 160, 210), shift: int = 0, wires: bool = False):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (416, 240), sky)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 130 + shift, 416, 240), fill=(70, 66, 60))
    for k in range(0, 416, 26):
        draw.rectangle((k, 140 + shift, k + 12, 170 + shift), fill=(150, 140, 120))
    if wires:
        for k in range(-240, 416, 9):
            draw.line((k, 0, k + 200, 240), fill=(30, 30, 30), width=2)
    return img


def test_the_sky_is_found_and_doubt_means_no():
    from dmm import visitor

    top, ends = visitor.skyline([_street((120 + k, 160, 210)) for k in range(10)])
    assert top < 0.2 and np.median(ends) == pytest.approx(130 / 240, abs=0.04)
    assert visitor.skyline([_street(wires=True)] * 10) is None
    assert visitor.skyline([_street(shift=(k % 2) * -60) for k in range(10)]) is None      # a camera that turns
    assert visitor.skyline([_street()] * 2) is None


def test_the_traveller_stays_in_the_sky_of_the_picture():
    from dmm import visitor

    times = [_at(2026, 12, 23, 12) + 1800 * k for k in range(49)]
    start = visitor.through_the_sky(SANTA, 52.0, 0.0, (416, 240), 25.0)
    add = start(times, [_street()] * 49, 6)
    night = _street((14, 18, 34))
    changed = np.zeros((240, 416), bool)
    frames = 0
    for n in range(0, 49 * 6, 5):
        after = add(night, n)
        if after is not night:
            frames += 1
            changed |= np.abs(np.asarray(after, int) - np.asarray(night, int)).sum(axis=2) > 6
    assert frames > 10 and changed.sum() > 500
    assert not changed[134:].any(), "the traveller was drawn over the houses"
    assert add(night, 0) is night and add(night, 49 * 6 - 1) is night          # by day there is nobody


@pytest.mark.parametrize("way, look, wires, turn", [("street", "three camels", False, 0), ("air", "nine reindeer", True, 0), ("air", "nine reindeer", True, 1)])
def test_without_a_sky_or_on_foot_the_pass_is_close_in_front(way, look, wires, turn):
    from dmm import visitor

    times = [_at(2026, 12, 23, 12) + 1800 * k for k in range(49)]
    who = {"team": look, "look": santa._KINGS if look == "three camels" else santa._SANTA, "way": way, "turn": turn}
    add = visitor.through_the_sky(who, 52.0, 0.0, (416, 240), 25.0)(times, [_street(wires=wires)] * 49, 6)
    night, middles, lowest = _street((14, 18, 34)), [], 0
    for n in range(0, 49 * 6, 5):
        after = add(night, n)
        rows, cols = np.nonzero(np.abs(np.asarray(after, int) - np.asarray(night, int)).sum(axis=2) > 90)
        if len(cols) > 60:
            middles.append(float(np.median(cols)))
            lowest = max(lowest, int(np.quantile(rows, 0.98)))
    assert len(middles) > 8 and max(middles) - min(middles) > 200, "it crosses the whole picture"
    assert (middles[-1] > middles[0]) == (turn == 0)
    if way == "street":
        assert abs(lowest - visitor.CAPTION * 240) < 14, "hooves on the edge of the caption"
    assert add(night, 0) is night


def test_no_night_and_no_long_day_means_no_traveller():
    from dmm import visitor

    times = [_at(2026, 12, 23, 12) + 60 * k for k in range(4)]
    assert visitor.through_the_sky(SANTA, 52.0, 0.0, (416, 240), 25.0)(times, [_street()] * 4, 6) is None


def test_the_gold_trail_ends_at_the_place():
    from PIL import Image

    from dmm import visitor

    loc = geo.locate("Dublin", allow_online=False)
    times = [_at(2026, 12, 23, 12) + 600 * k for k in range(145)]
    add = visitor.trail(loc, 0.0)(times)
    last = np.zeros((480, 832), int)
    for n in range(145):
        img = Image.new("RGB", (832, 480), (10, 10, 20))
        add(img, float(n))
        now = np.abs(np.asarray(img, int) - (10, 10, 20)).sum(axis=2)
        last = now if now.any() else last
    rows, cols = np.nonzero(last > 20)
    assert len(rows) and abs(cols.mean() - 416) < 80 and rows.max() < 300


@needs_ffmpeg
def test_a_film_hands_over_every_video_frame(state_dir):
    import io

    from dmm import films, paths

    rows = []
    for k in range(4):
        body = io.BytesIO()
        _street((60 * k, 90, 120)).save(body, "PNG")
        rows.append((float(k), body.getvalue()))
    seen = []
    film = films.write_film(rows, (416, 240), paths.sub_dir("clips") / "x.mp4", seconds=0.8, over=lambda img, n: (seen.append(n), img)[1])
    assert seen == list(range(film["frames"])) and film["frames"] == 4 * film["show"]


# ---------------- the sound ----------------
def test_the_bells_ring_only_in_santa_mode(state_dir):
    from dmm import music

    plain, bells = music.render(6.0, {}, 1), music.render(6.0, {}, 1, bells=True)
    assert plain.shape == bells.shape and np.abs(plain - bells).max() > 0.005 and np.abs(bells).max() < 1.0
    assert music.write_bed(3.0, {}, 1) == music.write_bed(3.0, {}, 1, bells=False) != music.write_bed(3.0, {}, 1, bells=True)


@pytest.mark.parametrize("hourly, said", [(True, "Thick cloud is forecast for tonight, so the red nose goes first."),
                                          (False, "The sky is thick with cloud, so the red nose goes first.")])
def test_only_a_forecast_is_called_a_forecast(hourly, said):
    noon = datetime(2026, 12, 24, 17, tzinfo=timezone.utc).timestamp()
    loc = {"name": "New York City", "country": "US", "lat": 40.71, "lon": -74.01, "timezone": "America/New_York"}
    hours = {"time": [noon + 3600 * k for k in range(-24, 25)], "temp_c": [1.0] * 49, "humidity_pct": [80] * 49, "code": [3] * 49,
             "cloud_pct": [97] * 49, "wind_kmh": [5.0] * 49, "snow_m": [0.0] * 49}
    at, weather = santa.tonight(loc, noon, hours if hourly else None, {"cloud_pct": 95, "temp_c": 2.0})
    assert at > noon + 9 * 3600
    traveller = {"home": None, "team": "nine reindeer", "way": "air", "weather": weather, "look": {}, "at": at}
    assert santa._asides({"created_at": noon, "lanes": {}}, traveller, loc) == [said]


def test_a_home_with_two_names_is_said_with_its_commas():
    bundle = _bundle("Athens, GR")
    said = santa._asides(bundle, bundle["santa"], bundle["location"])[0]
    assert re.fullmatch(r"From Caesarea, now Kayseri, it is about [\d,]+ kilometres to here\.", said), said
