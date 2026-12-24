"""Globe opener, real-building scenes and the flyover that replaces a frozen frame."""
from __future__ import annotations

import calendar
import math
import shutil

import pytest

from dmm import geo, globe, maptiles, paths
from dmm.contracts import MAP_LABEL, MOVE_ZOOM, SRC_CAMERA, SRC_MAP, SRC_SYNTHETIC, SYNTHETIC_LABEL

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
TIMBUKTU = (16.7735, -3.0074)


def _utc(*parts):
    return float(calendar.timegm((*parts, 0, 0)))


def test_sun_position_known_cases():
    from dmm.sun import subsolar_point, sun_position

    lat, _lon = subsolar_point(_utc(2026, 6, 21, 12, 0))
    assert lat == pytest.approx(23.43, abs=0.05)
    lat, lon = subsolar_point(_utc(2026, 3, 20, 12, 0))
    assert abs(lat) < 0.3 and lon == pytest.approx(1.9, abs=0.4)     # equation of time, about -7.5 min
    alt, az = sun_position(51.48, 0.0, _utc(2026, 6, 21, 12, 0))
    assert alt == pytest.approx(90 - 51.48 + 23.43, abs=0.2) and az == pytest.approx(180, abs=2)
    assert sun_position(51.48, 0.0, _utc(2026, 6, 21, 6, 0))[1] < 120      # morning sun is in the east


def test_every_opener_starts_on_the_same_view_and_ends_on_the_place():
    first = {globe.camera_at(0.0, lat, lon, 1700.0) for lat, lon in ((64.1, -21.9), (-33.9, 151.2), (0, -160))}
    assert len({tuple(round(v, 6) for v in f) for f in first}) == 1
    for lat, lon in ((64.1, -21.9), (-33.9, 151.2), (-12.0, 150.0), (12.0, -30.0)):   # the last two: opposite, same
        c = globe.camera_at(globe.OPENER_S, lat, lon, 1700.0)
        assert geo.haversine_km(c[0], c[1], lat, lon) < 0.01 and c[2] == pytest.approx(1700.0)
        path = [globe.camera_at(t / 10, lat, lon, 1700.0) for t in range(71)]
        assert all(math.isfinite(v) for view in path for v in view)
        assert all(min(lat, 12.0) - 1e-6 <= view[0] <= max(lat, 12.0) + 1e-6 for view in path)     # never over a pole


@pytest.mark.parametrize("centre, land, sea", [
    ((20.0, 10.0), (15.0, 20.0), (0.0, -20.0)),
    ((-40.0, 175.0), (-25.0, 135.0), (-40.0, -160.0)),    # opposite side is land (Spain)
    ((40.0, -4.0), (47.0, 3.0), (45.0, -25.0)),
    ((-80.0, 0.0), (-85.0, 90.0), (-55.0, 0.0)),
])
def test_globe_fills_land_and_not_sea(centre, land, sea, monkeypatch):
    monkeypatch.setattr(globe, "camera_at", lambda *_a: (*centre, globe.GLOBE_VIEW_M))
    monkeypatch.setattr(globe, "_ease", lambda _t: 0.0)
    monkeypatch.setattr("dmm.sun.subsolar_point", lambda _t: centre)     # full daylight on this side
    op = globe.Opener({"name": "X", "lat": centre[0], "lon": centre[1], "country": ""}, 0.0, (832, 480), online=False)
    img = op.frame(0.0)
    c = globe._unit(*centre)
    la, lo = map(math.radians, centre)
    r = 832 / globe.GLOBE_VIEW_M * globe.EARTH_M

    def pixel(p):
        v = globe._unit(*p)
        x = -math.sin(lo) * v[0] + math.cos(lo) * v[1]
        y = -math.sin(la) * math.cos(lo) * v[0] - math.sin(la) * math.sin(lo) * v[1] + math.cos(la) * v[2]
        assert v @ c > 0.2
        return img.getpixel((int(416 + r * x), int(240 - r * y)))

    assert max(abs(a - b) for a, b in zip(pixel(land), globe.LAND)) < 40
    assert max(abs(a - b) for a, b in zip(pixel(sea), globe.SEA)) < 30


def test_tile_reader_refuses_junk():
    for junk in (b"\x1a\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff", b"\x1a\x05\x0a\x03abc\xff", b"<html>nope</html>"):
        try:
            assert maptiles.decode_tile(junk, ("building",)) in ({}, {"building": []})
        except maptiles.MapUnavailable:
            pass


def test_negative_tile_numbers_are_unzigzagged():
    assert maptiles._value(b"\x30\x0a") == 5      # stored as 10; doubling this once doubled every height


def test_place_is_real_and_marks_guessed_heights(replay_map):
    from dmm import place_scene

    place = place_scene.load(*TIMBUKTU)
    assert len(place.buildings) > 1000 and place.roads
    assert not any(b.mapped_height for b in place.buildings)      # no height on record there: all dashed
    assert 240 < place.ground_m < 300
    assert maptiles.MAP_CREDIT in place.credits and maptiles.DEM_CREDIT in place.credits


def test_drawn_scene_follows_the_weather_and_the_sun(replay_map):
    import numpy as np

    from dmm import place_scene

    place = place_scene.load(*TIMBUKTU)
    view = place_scene.view_for(place, "street")

    def mean(weather, hour):
        img = place_scene.draw(place, view, weather, _utc(2026, 12, 22, hour, 0), (416, 240), supersample=1.0)
        return float(np.asarray(img).mean())

    noon, midnight = mean({"cloud_pct": 0}, 12), mean({"cloud_pct": 0}, 0)
    assert midnight < noon * 0.6
    assert mean({"condition": "snow", "cloud_pct": 90}, 12) > mean({"condition": "rain", "cloud_pct": 90}, 12)


def test_the_ground_is_as_white_as_the_snow_on_it(replay_map):
    import numpy as np

    from dmm import place_scene, synthetic_still

    place = place_scene.load(*TIMBUKTU)
    view = place_scene.view_for(place, "wide")

    def ground(weather, hour):
        img = place_scene.draw(place, view, {"cloud_pct": 20, **weather}, _utc(2026, 12, 22, hour, 0), (416, 240), supersample=1.0)
        return np.asarray(img)[150:].astype(float).mean(axis=(0, 1))

    bare, thin, deep = (ground({"snow_m": m}, 12).mean() for m in (0.0, 0.01, 0.2))
    assert bare + 5 < thin < deep - 15
    night = ground({"snow_m": 0.2}, 0)
    assert night.mean() > ground({"snow_m": 0.0}, 0).mean() + 25 and night.max() < 200 and night[2] - night[0] < 60
    assert synthetic_still.snow_cover({"condition": "light snow", "snow_m": 0.0}) == 0, "it falls, but does not stay"
    assert synthetic_still.snow_cover({"condition": "light snow"}) == 1 and synthetic_still.snow_cover({"condition": "rain", "snow_m": None}) == 0


@pytest.mark.parametrize("place, fine_one_answers, height, asked", [
    ("New Orleans, US", True, 0.4, [12]), ("New Orleans, US", False, 16.0, [12, 9]),
    ("Reykjavik, IS", True, 16.0, [9]), ("Ushuaia, AR", True, 0.4, [12])])
def test_the_height_is_the_ground_and_not_the_rooftops(replay_map, monkeypatch, place, fine_one_answers, height, asked):
    """Fine heights north of 60 degrees count from the ellipsoid, 66 m under the sea in Iceland."""
    from dmm import globe, maptiles

    levels = []

    class Heights:
        def __init__(self, _lat, _lon, z=9, reach=0.5):
            levels.append(z)
            if z == 12 and not fine_one_answers:
                raise maptiles.MapUnavailable("busy")
            self.height = 0.4 if z == 12 else 16.0

        def at(self, *_a):
            return self.height

    monkeypatch.setattr(maptiles, "Elevation", Heights)
    opener = globe.Opener(geo.locate(place, allow_online=False), replay_map, (416, 240))
    assert opener.elevation == height and levels == asked and opener.credits.count(maptiles.DEM_CREDIT) == 1


def test_no_height_is_shown_where_the_height_tiles_end(replay_map, monkeypatch):
    from dmm import globe, maptiles

    class Nowhere:
        def __init__(self, *_a, **_k):
            pass

        def at(self, *_a):
            return float("nan")

    monkeypatch.setattr(maptiles, "Elevation", Nowhere)
    opener = globe.Opener(geo.locate("-90, 0", allow_online=False), replay_map, (416, 240))
    assert opener.elevation is None and opener.frame(3.0, supersample=1.0).size == (416, 240)


@pytest.mark.parametrize("country, metres, said", [
    ("US", -86.0, "282 FT BELOW SEA LEVEL"), ("US", 1609.0, "5,279 FT ABOVE SEA LEVEL"), ("NL", -3.4, "3 M BELOW SEA LEVEL"),
    ("NL", -0.7, "0 M ABOVE SEA LEVEL"), ("CH", 1822.0, "1,822 M ABOVE SEA LEVEL")])
def test_the_opening_shows_the_height_of_the_place(replay_map, monkeypatch, country, metres, said):
    from PIL import ImageDraw

    from dmm import globe

    written, text = [], ImageDraw.ImageDraw.text
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", lambda self, xy, words, *a, **k: (written.append(words), text(self, xy, words, *a, **k))[1])
    opener = globe.Opener(dict(geo.locate("Timbuktu, ML", allow_online=False), country=country), replay_map, (416, 240))
    opener.elevation = metres
    opener.frame(3.0, supersample=1.0)
    assert any(words.endswith(said) for words in written)


def test_scene_source_uses_the_map_and_keeps_the_label(replay_map):
    from dmm.scene import choose_scenes

    loc = geo.locate("Timbuktu, ML", allow_online=False)
    bundle = {"run_id": "", "location": loc, "lanes": {}, "credits": [], "created_at": 0.0}
    shots, credits, _notes = choose_scenes(bundle, 2, use_cameras=False, use_satellite=False)
    assert {s["label"] for s in shots} == {SYNTHETIC_LABEL} and {s["source_kind"] for s in shots} == {SRC_SYNTHETIC}
    assert maptiles.MAP_CREDIT in credits
    assert {(s["motion"], s["prompt"]) for s in shots} == {(MOVE_ZOOM, "")}  # the video model adds clouds to a clear sky
    _shots, credits, _notes = choose_scenes(bundle, 1, use_cameras=False, use_satellite=False, use_map=False)
    assert credits == []


def test_map_clips_must_carry_their_label():
    from dmm.acceptance import clip_problems, manifest_problems

    clip = {"shot_id": "opener", "source_kind": SRC_MAP, "label": MAP_LABEL, "label_burned": True}
    assert clip_problems([clip]) == []
    assert clip_problems([dict(clip, label="")])
    assert manifest_problems({"clips": [dict(clip, label="x")]})


def test_long_credits_wrap_inside_the_picture():
    import numpy as np

    from dmm.hud import overlay_image

    img = overlay_image((512, 288), "", credits=" · ".join("Source number %d (CC BY 4.0)" % i for i in range(9)))
    alpha = np.asarray(img)[..., 3]
    assert alpha[:, :100].max() == 0 and (alpha.max(axis=1) > 0).sum() > 40


@needs_ffmpeg
def test_flyover_covers_narration_that_outlasts_the_shots(replay_map, monkeypatch):
    import subprocess

    from dmm.assemble.mux import plan_timeline, probe_duration
    from dmm.nodes.assemble import _with_map_clips

    monkeypatch.setattr(globe, "OPENER_S", 3.6)
    src = paths.sub_dir("clips") / "s01.mp4"
    subprocess.run([shutil.which("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=gray:s=416x240:r=25:d=2", "-pix_fmt", "yuv420p", str(src)], check=True)
    clip = {"shot_id": "s01", "mp4_path": paths.to_rel(src), "frames": 50, "fps": 25.0,
            "source_kind": SRC_CAMERA, "label": "Live camera still, motion generated: x"}
    bundle = {"run_id": "", "location": geo.locate("Timbuktu, ML", allow_online=False), "lanes": {}, "credits": []}
    clips, owed = _with_map_clips([clip], {"seconds": 9.0}, bundle, True, True)
    assert [c["shot_id"] for c in clips] == ["opener", "s01", "flyover"]
    lengths = [probe_duration(paths.from_rel(c["mp4_path"]), "v:0") for c in clips]
    assert plan_timeline(lengths, 9.0, 25.0)["hold_s"] < 0.1            # no frozen last frame
    assert maptiles.MAP_CREDIT in owed["credits"] and bundle["credits"] == []
    assert _with_map_clips([clip], {"seconds": 9.0}, bundle, False, False)[0] == [clip]


@needs_ffmpeg
def test_opener_still_works_offline(state_dir, replay, monkeypatch):
    monkeypatch.setattr(globe, "OPENER_S", 3.3)
    clip, credits = globe.render_opener(geo.locate("Lagos, NG", allow_online=False), 0.0, (416, 240), 12.0)
    assert clip["label"] == MAP_LABEL and clip["frames"] == 40 and credits == ["Globe: Natural Earth"]


def test_flyover_changes_view_and_names_real_sights(replay_map):
    from dmm import place_scene
    from dmm.hud import _font

    place = place_scene.load(*TIMBUKTU)
    names = [n for n, _x, _y in place.landmarks]
    assert "Musée MANUSCRIT" in names and len(names) == len(set(names))
    assert "Famille El Oumrany" not in names                      # a look-out point, not a sight
    legs = place_scene.tour(place, 36.0)
    assert len(legs) == 4 and len(place_scene.tour(place, 4.0)) == 1
    targets = {tuple(round(v) for v in leg(0.5).target) for leg in legs}
    assert len(targets) == 4
    size, font = (1280, 736), _font(19)
    shown = [place_scene.sights_in(place, leg(0.5), size, font) for leg in legs]
    assert sum(map(bool, shown)) >= 3
    for name, x, y, foot, box in place_scene._placed(place, legs[1](0.5), size, font):
        assert name in names and y < foot and box[0] >= 0 and box[2] <= size[0] and box[1] >= size[1] * 0.24


def test_sights_drop_offices_shops_and_letters_the_font_lacks():
    import numpy as np

    from dmm.place_scene import _landmarks

    def poi(name, cls, sub, x):
        return (1, {"name": name, "class": cls, "subclass": sub}, [np.array([[float(x), 0.0]])])

    rows = [poi("City Museum", "museum", "museum", 0), poi("Book Shop", "library", "books", 200),
            poi("BLOCK B", "town_hall", "public_building", 400), poi("Some Clinic", "hospital", "clinic", 600),
            poi("東京国立博物館", "museum", "museum", 800), poi("Далёкий музей", "museum", "museum", 900)]
    assert [n for n, _x, _y in _landmarks(rows, lambda p: p)] == ["City Museum", "Далёкий музей"]


def test_the_best_known_sight_comes_first_and_a_station_is_called_one():
    """OpenStreetMap has a "Wodworth Building" beside the Woolworth Building, which 40 languages know."""
    import numpy as np

    from dmm.place_scene import SIGHTS, _landmarks

    def poi(name, cls, sub, x, languages=0):
        more = {f"name:x{k}": name for k in range(languages)}
        return (1, {"name": name, "name:latin": name, "class": cls, "subclass": sub, **more}, [np.array([[float(x), 0.0]])])

    rows = [poi("Wodworth Building", "monument", "monument", 100), poi("Woolworth Building", "attraction", "attraction", 140, 40),
            poi("Corner Museum", "museum", "museum", 300), poi("Little Shrine", "attraction", "attraction", 460, 2),
            poi("Edinburgh Waverley", "railway", "station", 620, 12), poi("Gare de Lyon", "railway", "station", 780), poi("Parque", "railway", "subway", 940, 20)]
    names = [n for n, _x, _y in _landmarks(rows, lambda p: p)]
    assert names == ["Woolworth Building", "Edinburgh Waverley station", "Corner Museum", "Gare de Lyon", "Little Shrine"]
    many = [poi(f"Museum {k}", "museum", "museum", 10, 0) for k in range(60)]
    spread = iter(range(0, 60 * 140, 140))
    assert len(_landmarks(many, lambda p: np.array([[next(spread) / 8.0, 0.0]]))) <= SIGHTS


def test_font_has_accented_letters():
    from dmm.hud import _font

    font = _font(24)
    missing = bytes(font.getmask("\uffff"))
    for c in "áíðþæöÞŁőşãçéĐạМοθ°©·–":
        assert bytes(font.getmask(c)) != missing, c


@pytest.mark.parametrize("lat", [0.0, 34.05, 51.5, 64.14, -54.8, 69.65])
def test_opener_ends_on_the_street_map_at_any_latitude(lat, state_dir, monkeypatch):
    """At 64 degrees north the last step once fell back to a map without buildings."""
    used = []
    monkeypatch.setattr(maptiles, "features_near", lambda *_a, **_k: {"water": [1]})
    monkeypatch.setattr(maptiles, "Elevation", lambda *_a: (_ for _ in ()).throw(maptiles.MapUnavailable("x")))
    monkeypatch.setattr(globe.Opener, "_draw_tiles", lambda _s, _d, level, *_a: used.append(level[0]))
    op = globe.Opener({"name": "X", "lat": lat, "lon": 20.0, "country": ""}, 0.0, (416, 240))
    op.frame(globe.OPENER_S)
    assert used == [14] and op.end_view == pytest.approx(globe.PIN_VIEW_M)


def test_lone_bad_heights_are_removed_and_real_peaks_stay():
    import numpy as np

    from dmm import maptiles

    grid = np.zeros((64, 64), np.float32)
    grid[10, 10] = 2838.0                      # one bad point on a coast
    grid[30, 30], grid[30, 31] = 1517.0, 1182.0  # two that touch
    peak = np.hypot(*(np.mgrid[0:64, 0:64] - 50)) < 8
    grid[peak] = 2400.0
    grid[50, 50] = 2470.0                      # a real summit on its mountain
    out = maptiles._without_spikes(grid)
    assert out[10, 10] == 0 and out[30, 30] < 121 and out[30, 31] < 121
    assert out[50, 50] == 2470.0 and (out[peak] >= 2400.0).all()
    assert grid[10, 10] == 2838.0              # the input is not changed


@pytest.mark.parametrize("name", ["Funafuti", "Adamstown, PN"])
def test_land_never_fills_open_ocean_on_the_turning_globe(name, monkeypatch):
    """A coast near the exact far side of the globe jumped straight across the
    ocean in front, and a wedge of the Pacific was painted as land."""
    import numpy as np

    from dmm import geo, globe

    monkeypatch.setattr(globe, "LAND", (255, 0, 0))
    monkeypatch.setattr(globe, "SEA", (0, 0, 255))
    loc = geo.locate(name, allow_online=False)
    opener = globe.Opener(loc, 1797991000.0, (320, 184), online=False)
    pacific = globe._unit(np.array([-30.0, -40.0, -15.0, 0.0]), np.array([-120.0, -130.0, -115.0, -150.0]))
    for second in np.arange(1.0, 2.6, 0.1):
        lat, lon, width = globe.camera_at(float(second), loc["lat"], loc["lon"], opener.end_view)
        img = np.asarray(opener._map((lat, lon, width), 1.0)[0].convert("RGB"), dtype=int)
        r, la, lo = 320 / width * globe.EARTH_M, np.radians(lat), np.radians(lon)
        x = pacific @ [-np.sin(lo), np.cos(lo), 0.0]
        y = pacific @ [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)]
        for px, py, z in zip(160 + r * x, 92 - r * y, pacific @ globe._unit(lat, lon)):
            if z > 0.2 and 1 < px < 318 and 1 < py < 182:
                red, _, blue = img[int(py), int(px)]
                assert blue > red, (name, round(float(second), 1))


def test_a_run_of_numbers_in_a_tile_is_read_like_one_after_the_other():
    from dmm import maptiles

    values = [0, 1, 127, 128, 300, 2 ** 14, 2 ** 32 + 5, 7]
    raw = b""
    for v in values:
        while v > 127:
            raw += bytes([v & 127 | 128])
            v >>= 7
        raw += bytes([v])
    assert maptiles._packed(raw) == values and maptiles._packed(b"") == []
    with pytest.raises(IndexError):
        maptiles._packed(raw + b"\x80")              # cut off in the middle of a number
    with pytest.raises(ValueError):
        maptiles._packed(b"\xff" * 12 + b"\x01")


def test_outsides_and_holes_are_told_apart_in_one_go():
    import numpy as np

    from dmm import place_scene

    square = np.array([[0.0, 0], [0, 4], [4, 4], [4, 0], [0, 0]])        # an outside goes clockwise with north up
    triangle = np.array([[10.0, 0], [13, 0], [10, 3], [10, 0]])
    rings, areas, middles = place_scene._rings([square, triangle, square + 100])
    assert [r.shape for r in rings] == [(5, 2), (4, 2), (5, 2)] and np.array_equal(rings[1], triangle)
    assert areas.tolist() == [-32, 9, -32]                               # twice the area
    assert middles.tolist() == [[2, 2], [11, 1], [102, 102]]
