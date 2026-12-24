"""Beneath your feet: real heights, the sea where the map has it, and the slice that ends a report."""
from __future__ import annotations

import io
import math
import re
import shutil

import pytest

np = pytest.importorskip("numpy")
from PIL import Image  # noqa: E402

from dmm import acceptance, contracts, drawing, globe, ground, maptiles, paths  # noqa: E402
from dmm.distill import _ground_line  # noqa: E402
from dmm.nodes import assemble  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SIZE = (640, 368)
LAT, LON = 32.0, -64.0
LOC = {"name": "Testholm", "country": "BM", "lat": LAT, "lon": LON, "timezone": "UTC", "radius_km": 50.0}


def _km(lat, lon):
    return (lon - LON) * 111.2 * math.cos(math.radians(LAT)), (lat - LAT) * 111.2


def _island(lat, lon):
    """A cone 900 m high, 12 km to the east, on a floor that falls away to the south."""
    e, n = _km(lat, lon)
    return np.maximum(900 - 100 * np.hypot(e - 12, n), -1500 + 40 * np.clip(n, -39, 0))


@pytest.fixture
def world(monkeypatch, state_dir):
    """Height tiles from a formula, and a map whose sea is everything outside a ring."""
    def use(height, island_km=None, bad=()):
        def tile(url, _hosts, _age, *_a):
            z, x, y = map(int, re.search(r"/(\d+)/(\d+)/(\d+)\.png", url).groups())
            at = (np.arange(256) + 0.5) / 256
            lon = (x + at) / 2 ** z * 360 - 180
            lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + at) / 2 ** z))))
            lon, lat = np.meshgrid(lon, lat)
            metres = np.asarray(height(lat, lon), dtype=float) + np.zeros_like(lat)
            for level, (e, n), value in bad:              # one bad point in the finest level only
                far = np.hypot(*(a - b for a, b in zip(_km(lat, lon), (e, n))))
                if z == level and far.min() < 0.12:
                    metres[np.unravel_index(far.argmin(), far.shape)] = value
            v = np.round((metres + 32768) * 256).astype(np.int64)
            out = io.BytesIO()
            Image.fromarray(np.stack([v >> 16, v >> 8 & 255, v & 255], axis=-1).astype(np.uint8), "RGB").save(out, "PNG")
            return out.getvalue()

        def water(_lat, _lon, _z, _wanted, _span):
            if island_km is None:
                return {"water": []}
            turn = np.linspace(0, 2 * np.pi, 73)
            box = np.array([[-2, 2], [2, 2], [2, -2], [-2, -2], [-2, 2]]) + (LON, LAT)
            ring = np.column_stack([LON + (12 + island_km * np.cos(turn)) / (111.2 * math.cos(math.radians(LAT))),
                                    LAT + island_km * np.sin(turn) / 111.2])
            return {"water": [(3, {"class": "ocean"}, [box, ring])]}

        monkeypatch.setattr(maptiles, "_cached", tile)
        monkeypatch.setattr(maptiles, "features_near", water)
        monkeypatch.setattr(drawing, "helper_count", lambda _n: 0)     # the helpers would ask the real servers
    return use


def test_land_and_sea_floor_are_read_as_they_are(world):
    world(_island, island_km=9.0)
    f = ground.facts(ground.load(LAT, LON))
    assert f["highest_m"] == pytest.approx(900, abs=25) and f["deepest_m"] == pytest.approx(3060, abs=60)
    assert f["lowest_m"] == 0 and f["here_m"] == pytest.approx(-300, abs=20) and f["radius_km"] == 40


def test_land_below_sea_level_stays_dry(world):
    """Death Valley is 86 m below the sea and has none."""
    world(lambda lat, lon: np.maximum(-80, 30 * np.abs(_km(lat, lon)[0]) - 200))
    block = ground.load(LAT, LON)
    f = ground.facts(block)
    assert not block.sea.any() and f["deepest_m"] is None and -80 <= f["lowest_m"] < -70
    assert "80 metres below sea level" in _ground_line(f)


def test_bad_points_are_not_hills_or_trenches(world):
    fine = int(math.log2(2 * math.pi * ground.EARTH_KM * math.cos(math.radians(LAT)) / 88)) + ground.FINER
    world(_island, island_km=9.0, bad=[(fine, (12.0, 5.0), 2400.0), (fine, (-20.0, 10.0), -9000.0)])
    f = ground.facts(ground.load(LAT, LON))
    assert f["highest_m"] < 930 and f["deepest_m"] < 3130

    def plain(lat, lon):                                       # a mast that both levels know
        return np.where(np.hypot(*(a - b for a, b in zip(_km(lat, lon), (10, 10)))) < 0.3, 150.0, 5.0)

    world(plain)
    assert ground.facts(ground.load(LAT, LON))["highest_m"] < 10


def _needle(e, n, level):
    """A point 150 m high on level ground, seen by both zoom levels."""
    return lambda lat, lon: np.where(np.hypot(*(a - b for a, b in zip(_km(lat, lon), (e, n)))) < 0.3, 150.0, level)


def test_a_pylon_on_a_flat_shore_is_not_land_but_a_rock_in_the_sea_is(world):
    world(_needle(12 + 8.6, 0.0, 3.0), island_km=9.0)                       # 400 m from the shore of a flat island
    assert ground.facts(ground.load(LAT, LON))["highest_m"] < 10
    def low_cone(lat, lon):                                                 # 20 m high, in water of 10 m
        e, n = _km(lat, lon)
        return np.maximum(20 - 40 * np.hypot(e - 12, n), -10.0)
    world(low_cone, island_km=0.5)
    assert ground.facts(ground.load(LAT, LON))["highest_m"] >= 10
    world(_needle(12, 0.0, -20.0), island_km=0.5)                           # as Ball's Pyramid stands
    assert ground.facts(ground.load(LAT, LON))["highest_m"] > 100


@pytest.mark.parametrize("lat, lon", [(-16.8, 179.9), (52.0, -179.8), (88.0, 10.0), (-90.0, 0.0)])
def test_no_slice_where_the_heights_are_torn_or_end(lat, lon, world):
    world(_island)
    with pytest.raises(maptiles.MapUnavailable):
        ground.load(lat, lon)
    assert ground.render_slice(dict(LOC, lat=lat, lon=lon), 6.0, SIZE, 25.0) is None


def test_the_cut_face_shows_the_real_profile(world):
    world(_island, island_km=9.0)
    s = ground.Slice(LOC, SIZE, 1.0)
    picture = np.asarray(s.frame(1.0)).astype(int)
    line = np.abs(picture - (236, 206, 160)).sum(axis=-1) < 60           # the outline of the ground
    checked = 0
    for px in range(60, 580, 40):
        x = (px + 0.5 - SIZE[0] / 2) / s._scale(1.0)
        if abs(x) < 6 or abs(x) > 36:                                    # the pin, the edge
            continue
        east, north = x * math.cos(s.bearing), -x * math.sin(s.bearing)
        bed = float(_island(LAT + north / 111.2, LON + east / (111.2 * math.cos(math.radians(LAT)))))
        row = s._y(0.0, bed, 1.0)
        assert line[round(row) - 3:round(row) + 4, px].any(), (px, bed, row)
        if bed < -900:
            r, _g, b = picture[round((row + s._y(0.0, 0.0, 1.0)) / 2), px]
            assert b > r + 40                                            # water above it
        checked += 1
    assert checked >= 8


def test_the_whole_slice_moves_and_fits_the_picture(world):
    world(_island, island_km=9.0)
    s = ground.Slice(LOC, SIZE, 1.0)
    frames = [np.asarray(s.frame(u)).astype(int) for u in (0.0, 0.1, 0.3, 0.5, 0.7, 0.85)]
    assert all(np.abs(a - b).mean() > 1.0 for a, b in zip(frames, frames[1:]))
    assert s._y(0.0, s.floor, 1.0) < 0.87 * SIZE[1] and s._x(ground.REACH_KM, 0.0, 1.0) < SIZE[0]
    assert s.stretch in ground.STRETCHES


@pytest.mark.parametrize("facts, said", [
    ((23, 82, 0, 4127), "the land rises to about 80 metres and the sea floor drops to about 4,100 metres"),
    ((-4233, None, None, 4496), "lies about 4,200 metres down, and about 4,500 at its deepest within 40 kilometres"),
    ((-4460, None, None, 4496), "the sea floor lies about 4,500 metres down."),
    ((7, 50, 0, 2376), "The land here is low, and within 40 kilometres the sea floor drops to about 2,400 metres"),
    ((-13, 3, -29, None), "about 30 metres below sea level to about 5 metres above"),
    ((-13, -8, -29, None), "All the land within 40 kilometres lies below sea level, by up to about 30 metres"),
    ((276, 291, 232, None), "rises no higher than about 290 metres above sea level"),
    ((1606, 4496, 269, None), "climbs from about 270 to about 4,500 metres above sea level"),
    ((0, None, None, 0), None),
    ((-2, None, None, 80), "The water here is shallow, and within 40 kilometres the sea floor drops to about 80 metres."),
    ((1, 2, 1, None), "the land lies hardly higher than the sea"),
    ((-9, 2, -29, None), "about 30 metres below sea level to the level of the sea."),
])
def test_what_the_voice_says(facts, said):
    line = _ground_line(dict(zip(("here_m", "highest_m", "lowest_m", "deepest_m"), facts), radius_km=40))
    assert (said in line and line.endswith(".")) if said else line == ""


@pytest.mark.parametrize("facts, said", [
    ((23, 82, 0, 4127), "Within about 25 miles, the land rises to about 270 feet and the sea floor drops to about 13,500 feet"),
    ((1606, 4496, 269, None), "climbs from about 880 to about 14,800 feet above sea level")])
def test_the_voice_says_feet_and_miles_in_the_united_states(facts, said):
    assert said in _ground_line(dict(zip(("here_m", "highest_m", "lowest_m", "deepest_m"), facts), radius_km=40), "F", "mph")


@pytest.mark.parametrize("country, sign", [("US", "ft"), ("CA", "m")])
def test_the_lines_on_the_cut_are_round_numbers_in_both_units(world, country, sign):
    world(_island, island_km=9.0)
    s = ground.Slice(dict(LOC, country=country), SIZE, 1.0)
    assert s.sign == sign and round(s.step / s.unit, 6) in ground.STEPS and s.frame(0.9)


def test_the_ground_lane_speaks_near_the_end_and_fails_quietly(world, monkeypatch):
    from dmm.distill import distill
    from dmm.gather import gather

    world(_island, island_km=9.0)
    bundle = gather(LOC, lanes=["ground"])
    assert bundle["lanes"]["ground"]["status"] == contracts.LIVE and maptiles.DEM_CREDIT in bundle["credits"]
    assert "sea floor drops to about 3,100 metres" in distill(bundle, bundle["created_at"])[-2]
    monkeypatch.setattr(maptiles, "features_near", lambda *_a: (_ for _ in ()).throw(maptiles.MapUnavailable("offline")))
    bundle = gather(LOC, lanes=["ground"])
    assert bundle["lanes"]["ground"]["status"] == contracts.UNAVAILABLE and bundle["credits"] == []
    assert not any("sea floor" in f for f in distill(bundle, bundle["created_at"]))


@pytest.mark.parametrize("missing, has_ground, has_town, expect", [
    (3.0, True, True, ["flyover"]),                    # too short to cut anything open
    (8.0, True, True, ["slice"]),
    (30.0, True, True, ["flyover", "slice"]),
    (30.0, True, False, ["closing", "slice"]),         # at sea: the region from space first
    (30.0, False, True, ["flyover"]),
])
def test_the_ending_always_covers_the_narration(missing, has_ground, has_town, expect, monkeypatch):
    from dmm.assemble.mux import CROSSFADE_S

    def maker(name, there=True):
        def make(*args):
            seconds = next(a for a in args if isinstance(a, float) and a != 1.5)
            return ({"shot_id": name, "seconds": seconds}, [name + " credit"]) if there else None
        return make

    monkeypatch.setattr(ground, "render_slice", maker("slice", has_ground))
    monkeypatch.setattr(globe, "render_flyover", maker("flyover", has_town))
    monkeypatch.setattr(assemble, "_closing", lambda _b, _n, s, *_a: ([{"shot_id": "closing", "seconds": s}], ["closing credit"]))
    clips, owed = assemble._ending({"location": LOC, "lanes": {}}, 1.5, missing, SIZE, 25)
    assert [c["shot_id"] for c in clips] == expect and owed == [name + " credit" for name in expect]
    assert sum(c["seconds"] for c in clips) - CROSSFADE_S * len(clips) >= missing
    assert all(c["seconds"] >= assemble.SHORTEST_VIEW_S - 0.5 for c in clips)


@needs_ffmpeg
def test_the_slice_is_a_labelled_clip(world):
    from dmm.assemble.mux import probe_duration

    world(_island, island_km=9.0)
    clip, owed = ground.render_slice(LOC, 1.0, (416, 240), 25.0)
    assert probe_duration(paths.from_rel(clip["mp4_path"]), "v:0") >= 1.0
    assert clip["source_kind"] == contracts.SRC_MAP and clip["label"] == contracts.SLICE_LABEL
    assert owed == [maptiles.MAP_CREDIT, maptiles.DEM_CREDIT]
    assert acceptance.clip_problems([dict(clip, label_burned=True)]) == []
    assert acceptance.clip_problems([dict(clip, label="Slice", label_burned=True)])
    assert acceptance.manifest_problems({"clips": [dict(clip, label="Slice")]})


# ---------------- lakes and rivers ----------------
def _ring(east_km, north_km, radius_km, hole=False):
    turn = np.linspace(0, 2 * np.pi, 73) * (1 if hole else -1)
    return np.column_stack([LON + (east_km + radius_km * np.cos(turn)) / (111.2 * math.cos(math.radians(LAT))), LAT + (north_km + radius_km * np.sin(turn)) / 111.2])


@pytest.fixture
def lake_land(world, monkeypatch):
    """A plain at 200 m that rises to the north, with a lake whose bed the heights have, and
    a river bed 60 m deep."""
    def height(lat, lon):
        e, n = _km(lat, lon)
        plain = 200 + 10 * np.clip(n, 0, None)
        plain = np.where(np.hypot(e, n + 15) < 9, 200 - 12 * (9 - np.hypot(e, n + 15)), plain)
        plain = np.where(np.hypot(e, n + 15) < 2, 215, plain)                     # an island
        return np.where(np.hypot(e - 25, n + 10) < 2, 140, plain)

    world(height)

    def use(*water):
        monkeypatch.setattr(maptiles, "features_near", lambda *_a: {"water": list(water)})
        return ground.load(LAT, LON)
    return use


def test_a_lake_is_filled_up_to_its_shore(lake_land):
    bed = ground.facts(lake_land())
    assert bed["lowest_m"] < 150, "without the map the bed of the lake counts as land"
    lake = (3, {"class": "lake"}, [_ring(0, -15, 9), _ring(0, -15, 2, hole=True)])
    block = lake_land(lake, (3, {"class": "river"}, [_ring(25, -10, 2)]))
    f = ground.facts(block)
    assert f["lowest_m"] == pytest.approx(200, abs=3) and f["deepest_m"] is None
    assert np.ptp(block.ground[block.lake]) < 4 and block.ground[block.lake].mean() == pytest.approx(198, abs=4)
    row = round((-15 / ground.REACH_KM + 1) / 2 * (ground.CELLS - 1))
    assert block.ground[row, ground.CELLS // 2] == pytest.approx(215, abs=3) and not block.lake[row, ground.CELLS // 2], "the island stays"


def test_two_lakes_side_by_side_keep_their_own_levels():
    heights, sea = np.full((60, 60), 300.0, np.float32), np.zeros((60, 60), bool)
    heights[:, 30:] = 120.0
    def pool(x0, x1):
        return [np.array([(x0, 10), (x1, 10), (x1, 50), (x0, 50)], float)]
    filled, _lakes = ground._fill_lakes(heights, [pool(5, 28), pool(31, 45)], sea)          # a dam of two cells between them
    assert filled[30, 15] == pytest.approx(300) and filled[30, 40] == pytest.approx(120)


def test_a_lake_in_two_map_tiles_has_one_level(lake_land):
    whole = _ring(0, -15, 9)
    left, right = np.array(whole), np.array(whole)
    left[:, 0], right[:, 0] = np.minimum(whole[:, 0], LON), np.maximum(whole[:, 0], LON)
    block = lake_land((3, {"class": "lake"}, [left]), (3, {"class": "lake"}, [right]))
    level = block.ground[block.lake & (block.ground < 205)]                     # the island is not on this map
    assert np.ptp(level) < 4 and level.mean() == pytest.approx(198, abs=4)
