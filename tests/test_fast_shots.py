"""The default way to move a picture: films of real pictures and a drawn day, with no video model."""
from __future__ import annotations

import io
import shutil
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from dmm import acceptance, contracts, day, distill, drawing, films, hud, maptiles, net, paths
from dmm._video import render
from dmm.providers import cameras
from dmm.providers.cameras import CAMERA_PROVIDERS

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not found")
NOW = 1797979200.0          # 2026-12-22 22:40 UTC
SMALL = (208, 120)
SEA = {"name": "At sea", "lat": 0.0, "lon": -140.0, "country": "", "timezone": "UTC"}
NAIROBI = {"name": "Nairobi", "lat": -1.29, "lon": 36.82, "country": "KE", "timezone": "Africa/Nairobi"}


def _hours(first=-30, last=2, low=10.0, high=22.0):
    times = [NOW + 3600 * k for k in range(first, last + 1)]
    n = len(times)
    return {"time": times, "temp_c": [low + (high - low) * i / (n - 1) for i in range(n)], "humidity_pct": [60] * n,
            "code": [3] * n, "cloud_pct": [90] * n, "wind_kmh": [12] * n}


def _picture(seed: int, dark: bool = False) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 6 if dark else 255, (18, 32, 3), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).resize((320, 180)).save(out, "JPEG")
    return out.getvalue()


def _answers(bodies, headers=None):
    return [None if b is None else SimpleNamespace(body=b, headers=(headers or [{}] * len(bodies))[i])
            for i, b in enumerate(bodies)]


@pytest.fixture(autouse=True)
def alone(state_dir, monkeypatch):
    """No network and no map: anything a test does not hand over is missing."""
    def refuse(url, **_k):
        raise net.FetchError("no network in this test: " + url)

    monkeypatch.setattr(net, "fetch", refuse)


# ---------------- the picker ----------------
def test_fast_is_the_first_choice_and_the_default():
    from dmm.nodes.render import DMMRender

    options, extra = DMMRender.INPUT_TYPES()["optional"]["video_model"]
    assert options[0] == extra["default"] == contracts.MODEL_FAST == "fast (no AI)"


def _camera_shot():
    still = paths.sub_dir("stills") / "s01.jpg"
    still.write_bytes(_picture(1))
    job = {"kind": "inset", "lat": 0.0, "lon": -140.0, "weather": {"condition": "overcast", "cloud_pct": 90}, "marine": {},
           "now": NOW, "seed": 1, "index": 0, "timezone": "UTC", "still_path": paths.to_rel(still)}
    return {"shot_id": "s01", "role": "street", "source_kind": contracts.SRC_CAMERA, "still_path": paths.to_rel(still),
            "prompt": "x", "label": contracts.CAMERA_LABEL + " Main St, City, 09:00", "motion": contracts.MOVE_MODEL,
            "frames": 97, "camera": {"provider": "digitraffic", "id": "C0158700", "name": "Main St"}, "drawing": job}


@pytest.fixture()
def no_model(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("the fast choice must not touch a video model")

    for name in ("_require_weights", "_make_lane", "evict_other_heavy_models"):
        monkeypatch.setattr(render, name, refuse)
    monkeypatch.setattr(render, "FAST_SIZE", SMALL)
    monkeypatch.setattr(drawing, "helper_count", lambda _count: 0)


@needs_ffmpeg
@pytest.mark.parametrize("tier", contracts.TIERS)
def test_a_camera_that_keeps_no_pictures_shows_its_live_still(no_model, tier):
    [clip] = render.render_shots([_camera_shot()], tier, 1, video_model=contracts.MODEL_FAST)
    assert clip["label"] == "Live camera still on a drawn map: Main St, City, 09:00"
    assert "film" not in clip and clip["frames"] == 124 and clip["peak_vram_gib"] == 0.0
    from dmm.assemble.mux import _video_size
    assert _video_size(paths.from_rel(clip["mp4_path"])) == SMALL
    assert acceptance.clip_problems([dict(clip, label_burned=True)]) == []


@needs_ffmpeg
def test_a_camera_that_keeps_pictures_shows_them(no_model, monkeypatch):
    older = [(NOW - 1200 * k, "https://weathercam.digitraffic.fi/%d.jpg" % k) for k in range(71, -1, -1)]
    monkeypatch.setattr(type(CAMERA_PROVIDERS["digitraffic"]), "history", lambda *_a: older)
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([_picture(i) for i in range(len(urls))]))
    [clip] = render.render_shots([_camera_shot()], "16gb", 1, video_model=contracts.MODEL_FAST)
    assert clip["label"] == "Real camera pictures, time-lapse: Main St, Fintraffic Digitraffic, 24 hours"
    assert clip["film"]["times"] == [t for t, _ in older] and clip["frames"] == 72 * clip["film"]["show"]
    assert acceptance.clip_problems([dict(clip, label_burned=True)]) == []


# ---------------- films of real pictures ----------------
def test_ten_minute_satellites_cover_the_americas_and_the_pacific_only():
    assert films.goes_for(40.7, -74.0) == "GOES-East" and films.goes_for(0.0, -140.0) == "GOES-West"
    for lat, lon in ((60.2, 24.9), (-1.3, 36.8), (1.35, 103.8), (-33.9, 151.2), (89.0, 0.0)):
        assert films.goes_for(lat, lon) is None


@needs_ffmpeg
def test_a_satellite_day_skips_lost_pictures_and_keeps_the_times(monkeypatch):
    asked = []

    def fetch(urls, *_a, **_k):
        asked.extend(urls)
        return _answers([None if i % 9 == 0 else _picture(i) for i in range(len(urls))])

    monkeypatch.setattr(films, "_fetch", fetch)
    film, label, last = films.satellite_day(SEA, NOW, SMALL, paths.sub_dir("films") / "a.mp4")
    assert len(asked) == 144 and len(film["times"]) == 128 and all("GOES-West" in u for u in asked)
    assert film["times"] == sorted(film["times"]) and NOW - 3 * 3600 < film["times"][-1] <= NOW - 7200
    assert film["frames"] == len(film["times"]) * film["show"] and film["clock"] == "minute"
    assert label.startswith(contracts.SATELLITE_LABEL) and "GOES-West" in label and last.size == (320, 180)

    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([None] * 100 + [_picture(1)] * 44))
    with pytest.raises(films.NoFilm, match="44 of 144"):
        films.satellite_day(SEA, NOW, SMALL, paths.sub_dir("films") / "b.mp4")
    with pytest.raises(films.NoFilm, match="no 10-minute satellite"):
        films.satellite_day(NAIROBI, NOW, SMALL, paths.sub_dir("films") / "b.mp4")


def _box(url):
    """(south, west, north, east, width) asked from NASA."""
    asked = dict(p.split("=", 1) for p in url.split("?", 1)[1].split("&"))
    return (*map(float, asked["BBOX"].split(",")), int(asked["WIDTH"]))


@pytest.mark.parametrize("lon", (178.44, -176.66, 180.0, -180.0, 175.32, -175.32, 174.76, -157.86, 0.0))
def test_no_satellite_picture_is_asked_past_the_180_degree_line(lon):
    half = films.HALF_KM / 111.0
    parts = [_box(u) for u in cameras.gibs_urls(0.0, lon, "2026-12-22", half_km=films.HALF_KM)]
    assert len(parts) == (2 if abs(lon) + half > 180 else 1) and sum(p[4] for p in parts) == 1280
    assert all(-180 <= west < east <= 180 and wide > 0 for _s, west, _n, east, wide in parts)
    assert sum(east - west for _s, west, _n, east, _w in parts) == pytest.approx(2 * half, abs=1e-3)
    assert (parts[0][1] - (lon - half)) % 360 == pytest.approx(0, abs=1e-3) or \
        (parts[0][1] - (lon - half)) % 360 == pytest.approx(360, abs=1e-3)
    assert len(cameras.gibs_urls(0.0, 180 - half + 1e-5, "2026-12-22", half_km=films.HALF_KM)) == 1     # nothing to add
    if len(parts) == 2:                                               # they meet on the line, at the same scale
        assert parts[0][3] == 180 and parts[1][1] == -180
        for _s, west, _n, east, wide in parts:
            assert wide == pytest.approx(1280 * (east - west) / (2 * half), abs=1)


def test_each_side_of_the_180_degree_line_gets_its_own_day():
    def days(lon, day):
        return [u.rsplit("TIME=", 1)[1] for u in cameras.gibs_urls(-20.0, lon, day, half_km=300)]

    assert days(179.0, "2026-12-22") == ["2026-12-22", "2026-12-21"]
    assert days(-179.0, "2026-12-22") == ["2026-12-23", "2026-12-22"]
    assert days(100.0, "2026-12-22") == ["2026-12-22"]
    assert days(179.0, "2026-12-22T10:20:00Z") == ["2026-12-22T10:20:00Z"] * 2       # one moment, both sides


@pytest.mark.parametrize("lon, zone", ((174.76, "Pacific/Auckland"), (178.44, "Pacific/Fiji"), (-175.2, "Pacific/Tongatapu"),
                                       (-176.66, "America/Adak"), (-157.86, "Pacific/Honolulu"), (36.82, "Africa/Nairobi")))
def test_a_daily_picture_shows_the_date_it_had_where_it_was_taken(lon, zone):
    for now in (NOW, NOW + 4 * 3600, NOW + 12 * 3600):
        passes = cameras.gibs_passes(lon, 10, now)
        assert len(passes) == 10 and passes == sorted(passes) and passes[-1][0] <= now - cameras.GIBS_LAG_S
        local = [datetime.fromtimestamp(t, day_zone(zone)) for t, _day in passes]
        assert all(12 <= at.hour <= 15 for at in local)               # in the early afternoon there
        assert now - passes[-1][0] < 54 * 3600


def test_the_line_itself_leaves_no_dark_columns():
    def part(wide, dark):
        pixels = np.full((64, wide, 3), 180, dtype=np.uint8)
        pixels[:, dark] = 40
        out = io.BytesIO()
        Image.fromarray(pixels).save(out, "PNG")
        return out.getvalue()

    whole = Image.open(io.BytesIO(films.side_by_side([part(100, [98, 99]), part(60, [0, 1])])))
    assert whole.size == (160, 64) and np.asarray(whole).min() > 170
    assert films.side_by_side([b"one"]) == b"one" and films.side_by_side([part(8, []), b""]) == b""
    assert films.side_by_side([part(8, []), b"broken"]) == b""


@needs_ffmpeg
def test_a_satellite_day_across_the_180_degree_line_has_no_black_part(monkeypatch):
    def fetch(urls, *_a, **_k):
        bodies = []
        for i, url in enumerate(urls):
            wide, out = _box(url)[4], io.BytesIO()
            pixels = np.random.default_rng(i).integers(60, 255, (46, max(1, wide // 16), 3), dtype=np.uint8)
            Image.fromarray(pixels).resize((wide, 736), Image.NEAREST).save(out, "JPEG")
            bodies.append(None if i == 7 else out.getvalue())         # the right part of the fourth picture
        return _answers(bodies)

    monkeypatch.setattr(films, "_fetch", fetch)
    fiji = dict(SEA, name="Suva", lat=-18.14, lon=178.44)
    film, _label, last = films.satellite_day(fiji, NOW, SMALL, paths.sub_dir("films") / "a.mp4")
    assert len(film["times"]) == 143 and last.size == (1280, 736)     # half a picture is not shown
    assert np.asarray(last).min(axis=(0, 2)).max() > 0 and np.asarray(last).mean(axis=(0, 2)).min() > 60


@needs_ffmpeg
def test_daily_satellite_pictures_leave_out_the_dark_ones(monkeypatch):
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([_picture(i, dark=i < 3) for i in range(10)]))
    film, label, _last = films.satellite_days(NAIROBI, NOW, SMALL, paths.sub_dir("films") / "a.mp4")
    assert len(film["times"]) == 7 and film["clock"] == "day" and label.endswith("one picture a day, 7 days")
    assert max(film["times"]) < NOW - NOW % 86400                     # today is not finished yet
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([_picture(i, dark=i in (3, 5)) for i in range(10)]))
    assert films.satellite_days(NAIROBI, NOW, SMALL, paths.sub_dir("films") / "a.mp4")[1].endswith("one picture a day, 8 of 10 days")
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([_picture(i, dark=True) for i in range(10)]))
    with pytest.raises(films.NoFilm, match="0 of 10"):                # polar night
        films.satellite_days(NAIROBI, NOW, SMALL, paths.sub_dir("films") / "a.mp4")


@needs_ffmpeg
def test_camera_films_use_the_pictures_own_time_once_each(monkeypatch):
    camera = {"provider": "caltrans", "id": "d07-1", "name": "US-101"}
    base = CAMERA_PROVIDERS["caltrans"].image_prefixes[0]
    monkeypatch.setattr(type(CAMERA_PROVIDERS["caltrans"]), "history",
                        lambda *_a: [(None, "%spic-%d.jpg" % (base, i)) for i in range(13)])
    stamp = [{"Last-Modified": time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime(NOW - 900 * (12 - i)))} for i in range(13)]
    bodies = [_picture(0 if i < 3 else i) for i in range(13)]        # the first three are one picture
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers(bodies, stamp))
    out = paths.sub_dir("films") / "c.mp4"
    film, label = films.camera_film(camera, NOW, day_zone("UTC"), SMALL, out)
    assert len(film["times"]) == 11 and film["times"][-1] == NOW
    assert label == "Real camera pictures, time-lapse: US-101, Caltrans, 19:40 to 22:40"
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([_picture(1)] * 13, stamp))
    with pytest.raises(films.NoFilm, match="only 1 different"):      # a camera stuck on one picture
        films.camera_film(camera, NOW, day_zone("UTC"), SMALL, out)
    with pytest.raises(films.NoFilm, match="keeps no older pictures"):
        films.camera_film({"provider": "tfl_jamcams", "id": "x", "name": "y"}, NOW, day_zone("UTC"), SMALL, out)


def day_zone(name):
    from dmm.sun import _zone

    return _zone(name)


def test_camera_films_never_leave_the_providers_own_addresses(monkeypatch):
    monkeypatch.setattr(type(CAMERA_PROVIDERS["digitraffic"]), "history", lambda *_a: [(NOW, "https://example.com/a.jpg")])
    monkeypatch.setattr(films, "_fetch", lambda *_a, **_k: pytest.fail("a foreign address was fetched"))
    with pytest.raises(Exception, match="(?i)image|address|allow"):
        films.camera_film({"provider": "digitraffic", "id": "C1", "name": "x"}, NOW, day_zone("UTC"), SMALL,
                          paths.sub_dir("films") / "d.mp4")


def test_finnish_history_keeps_every_other_picture_and_the_newest(monkeypatch):
    prov = CAMERA_PROVIDERS["digitraffic"]
    rows = [{"lastModified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(NOW - 600 * k)), "imageUrl": "u%d" % k}
            for k in range(6)]
    monkeypatch.setattr(prov, "get_json", lambda _u: {"presets": [{"id": "other", "history": rows},
                                                                  {"id": "C0158700", "history": rows}]})
    assert prov.history("C0158700", NOW) == [(NOW - 2400, "u4"), (NOW - 1200, "u2"), (NOW, "u0")]
    assert prov.history("../x", NOW) == [] and prov.history("C0158799", NOW) == []


def test_singapore_is_asked_once_for_all_cameras_of_a_report(monkeypatch):
    prov, asked = CAMERA_PROVIDERS["data_gov_sg"], []
    prefix = cameras.DataGovSg.image_prefixes[0]

    def answer(url):
        asked.append(url)
        if len(asked) == 5:
            raise net.FetchError("busy")
        when = url.split("=")[1] + "+08:00"
        return {"items": [{"cameras": [{"camera_id": c, "timestamp": when, "image": prefix + c} for c in ("1", "2")]}]}

    monkeypatch.setattr(prov, "get_json", answer)
    monkeypatch.setattr(prov, "_lists", (None, []))
    first, second = prov.history("1", NOW), prov.history("2", NOW)
    assert len(asked) == 49 and len(first) == len(second) == 48       # one lost answer costs one picture
    assert max(t for t, _ in first) == NOW and {u for _, u in second} == {prefix + "2"}


# ---------------- the drawn day ----------------
def test_weather_moves_between_the_hours_and_gaps_are_bridged():
    hours = {"time": [0, 3600, 7200], "temp_c": [10, None, 20], "humidity_pct": [50, 60, 70], "code": [0, 61, 3],
             "cloud_pct": [None, None, None], "wind_kmh": [1, 2, 3]}
    now = day.weather_at(hours, 3600)
    assert now["temp_c"] == 15 and now["humidity_pct"] == 60 and now["cloud_pct"] is None and now["condition"]
    assert day.covers(hours, 0, 7200) and not day.covers(hours, -1, 7200) and not day.covers(None, 0, 1)
    assert day.weather_at(hours, 1800)["condition"] == day.weather_at(hours, 1801)["condition"] == "light rain"


@pytest.mark.parametrize(("condition", "rain"), [
    ("light snow showers", False), ("snow showers", False), ("heavy snow", False), ("light showers", True),
    ("freezing rain", True), ("drizzle", True), ("thunderstorm with hail", True), ("fog", False), ("", False), (None, False)])
def test_no_rain_falls_in_snow_showers(condition, rain):
    import random

    from dmm import synthetic_still
    from dmm.providers import feeds

    assert feeds.rain_falls(condition) is rain
    sky = synthetic_still._weather_marks(Image.new("RGB", (832, 480), (20, 22, 60)), {"condition": condition, "wind_kmh": 7}, random.Random(1), 2.0)  # noqa: S311 -- drawing
    assert bool((np.asarray(sky) == (190, 200, 215)).all(axis=2).any()) is rain


def _day_job(count=12):
    return {"kind": "sky_day", "lat": 0.0, "lon": -140.0, "hours": _hours(), "start": NOW - 86400, "end": NOW, "part": [0, 1],
            "role": "wide", "index": 0, "seed": 3, "marine": {}, "size": [64, 36], "count": count}


def test_a_drawn_day_has_a_night_and_a_noon():
    draw, job = day.painter(_day_job(25)), _day_job(25)
    light = [float(np.asarray(draw(i).convert("L"), float).mean()) for i in range(25)]
    clock = [time.gmtime(t - 140 / 15 * 3600).tm_hour for t in day.times(job)]       # sun time at 140 W
    noon, midnight = clock.index(12), clock.index(0)
    assert light[noon] > 2 * light[midnight]


def test_helpers_draw_the_same_pictures_in_the_same_order(monkeypatch):
    monkeypatch.setattr(drawing, "MAX_HELPERS", 2)
    job = _day_job(12)
    alone = [day.painter(job)(i).convert("RGB").tobytes() for i in range(12)]
    assert list(drawing._from_helpers(job, 2)) == alone and drawing.helper_count(12) >= 1


def test_helpers_start_in_the_python_of_the_portable_comfyui(monkeypatch):
    """It never looks for modules in the folder it is started in, as with this setting (Python 3.11 and newer)."""
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    job = _day_job(12)
    assert list(drawing._from_helpers(job, 2)) == [day.painter(job)(i).convert("RGB").tobytes() for i in range(12)]


def test_a_helper_that_says_nothing_is_stopped(monkeypatch):
    from dmm._shared import proc

    real = proc.popen
    monkeypatch.setattr(proc, "popen", lambda argv, **kw: real([argv[0], "-c", "import time; time.sleep(60)"], **kw))
    monkeypatch.setattr(drawing, "PATIENCE_S", 0.5)
    t0 = time.monotonic()
    with pytest.raises(drawing.HelperStopped):
        list(drawing._from_helpers({"size": [32, 18], "count": 12}, 2))
    assert time.monotonic() - t0 < 30


def test_a_stopped_helper_loses_no_picture(monkeypatch):
    def stops(job, _helpers):
        draw = day.painter(job)
        for i in range(3):
            yield draw(i).convert("RGB").tobytes()
        raise drawing.HelperStopped("gone")

    job = _day_job(12)
    monkeypatch.setattr(drawing, "_from_helpers", stops)
    seen = []
    assert list(drawing.pictures(job, seen.append)) == [day.painter(job)(i).convert("RGB").tobytes() for i in range(12)]
    assert seen == list(range(1, 13))


def test_a_tile_another_helper_is_reading_does_not_stop_the_drawing(monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(net, "fetch", lambda *_a, **_k: SimpleNamespace(body=b"tile"))

    def busy(*_a):
        raise PermissionError(13, "in use")

    monkeypatch.setattr(Path, "replace", busy)
    assert maptiles._cached("https://x/1", ("x",), 60) == b"tile"
    assert list(paths.sub_dir("cache", "map").iterdir()) == []


# ---------------- choosing, labels and the clock ----------------
def _bundle(loc, **lanes):
    return {"run_id": "", "location": dict(loc, radius_km=50), "created_at": NOW, "credits": [],
            "lanes": {k: {"status": "live", "data": v} for k, v in lanes.items()}}


@needs_ffmpeg
def test_drawn_shots_share_the_day_around_the_satellite_film(monkeypatch):
    from dmm import scene

    monkeypatch.setattr(scene.base, "now", lambda: NOW)
    monkeypatch.setattr(scene, "STILL_W", SMALL[0])
    monkeypatch.setattr(scene, "STILL_H", SMALL[1])
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([_picture(i) for i in range(len(urls))]))
    shots, credits, _notes = scene.choose_scenes(_bundle(SEA, hours=_hours(), weather={"condition": "overcast"}))
    assert [s["motion"] for s in shots] == [contracts.MOVE_DRAW, contracts.MOVE_FILM, contracts.MOVE_DRAW]
    assert [s["drawing"].get("part") for s in shots] == [[0, 0.5], None, [0.5, 1]]
    assert shots[0]["label"] == contracts.DAY_SKY_LABEL and films.GEOCOLOR_CREDIT in credits
    assert len(shots[1]["film"]["times"]) == 144 and shots[1]["frames"] == shots[1]["film"]["frames"]
    clocks = [t for s in (shots[0], shots[2]) for t in day.times(dict(s["drawing"], count=10))]
    assert clocks == sorted(clocks) and clocks[0] == NOW - 86400 and clocks[-1] == NOW


def test_without_the_hours_a_drawing_says_scene_not_24_hours(monkeypatch):
    from dmm import scene

    monkeypatch.setattr(scene.base, "now", lambda: NOW)
    for lanes in ({}, {"hours": _hours(first=-5)}):                   # missing, or too short
        shots, _credits, _notes = scene.choose_scenes(_bundle(SEA, **lanes), n_shots=2)
        assert {(s["motion"], s["label"]) for s in shots} == {(contracts.MOVE_ZOOM, contracts.SYNTHETIC_LABEL)}


def test_the_clock_runs_with_the_pictures():
    bundle = _bundle(NAIROBI, hours=_hours(low=10, high=26), weather={"temp_c": 26, "condition": "clear"},
                     air={"us_aqi": 77}, flights={"count": 4})
    top, strip = hud._lines_at(bundle, NOW - 15 * 3600, "minute")
    assert top == "Nairobi  |  Tue 22 Dec 10:40  |  18°C"
    assert "OVERCAST" in strip and "AQI" not in strip and "AIRCRAFT" not in strip     # those are only known for now
    assert hud._lines_at(bundle, NOW, "day") == ("Nairobi  |  Tue 22 Dec", "")
    top, strip = hud._lines_at(_bundle(NAIROBI), NOW, "minute")
    assert top == "Nairobi  |  Wed 23 Dec 01:40" and strip.startswith("SUN")


@needs_ffmpeg
def test_every_film_picture_gets_its_own_clock(monkeypatch):
    film = films.write_film([(NOW + 60 * i, _picture(i)) for i in range(10)], SMALL, paths.sub_dir("films") / "a.mp4", seconds=2)
    clip = {"shot_id": "s02", "mp4_path": film["clip"], "frames": film["frames"], "fps": 25.0,
            "source_kind": contracts.SRC_SATELLITE, "label": contracts.SATELLITE_LABEL,
            "film": {k: film[k] for k in ("times", "show", "clock")}}
    seen, real = [], hud.overlay_image
    monkeypatch.setattr(hud, "overlay_image", lambda size, label, top="", *a: (seen.append((label, top)), real(size, label, top, *a))[1])
    [burned] = hud.burn_overlays([clip], bundle=_bundle(NAIROBI, hours=_hours()))
    assert [top.split("  |  ")[1][-5:] for _l, top in seen] == ["01:%d" % (40 + i) for i in range(10)]
    assert {label for label, _t in seen} == {contracts.SATELLITE_LABEL} and burned["label_burned"]
    from dmm.assemble.mux import probe_duration
    assert abs(probe_duration(paths.from_rel(burned["mp4_path"]), "v:0") - film["frames"] / 25) < 0.05


# ---------------- what is said ----------------
def test_narration_matches_what_is_shown():
    def said(shots, **lanes):
        return " ".join(distill.distill(_bundle(NAIROBI, **lanes), NOW, shots))

    camera = {"source_kind": contracts.SRC_CAMERA, "motion": contracts.MOVE_MODEL}
    drawn = {"source_kind": contracts.SRC_SYNTHETIC, "motion": contracts.MOVE_DRAW}
    still = {"source_kind": contracts.SRC_SYNTHETIC, "motion": contracts.MOVE_ZOOM}
    above = {"source_kind": contracts.SRC_SATELLITE, "motion": contracts.MOVE_FILM, "film": {"times": [86400 * k for k in (0, 1, 2, 5, 6, 7, 8)], "clock": "day"}}
    text = said([camera, above], hours=_hours(low=1, high=20))
    assert "street pictures come from public cameras" in text and "live" not in text.lower()
    assert "satellite pictures show the last 9 days" in text
    assert "satellite pictures show the last 24 hours" in said([dict(above, film={"times": [0], "clock": "minute"})])
    assert "the last 24 hours are drawn" in said([drawn]) and "24 hours" not in said([still])
    assert "ranged from" in text and "ranged" not in said([camera], hours=_hours(first=-5))
    assert "stayed close to 1 degree." in said([camera], hours=_hours(low=1, high=1.2))


# ---------------- the ending with no map ----------------
@needs_ffmpeg
def test_the_ending_over_open_sea_is_the_region_from_space_or_a_moving_sky(monkeypatch):
    from dmm.nodes import assemble

    monkeypatch.setattr(drawing, "helper_count", lambda _count: 0)
    bundle = _bundle(SEA, weather={"condition": "overcast", "cloud_pct": 90, "wind_kmh": 20, "temp_c": 28})
    [sky], credits = assemble._closing(bundle, NOW, 2.0, SMALL, 25.0)
    assert (sky["label"], sky["frames"], credits) == (contracts.SYNTHETIC_LABEL, 50, [])
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([_picture(i) for i in range(len(urls))]))
    [space], credits = assemble._closing(bundle, NOW, 16.0, SMALL, 25.0)
    assert space["frames"] / 25 >= 16 and "GOES-West" in space["label"] and films.GEOCOLOR_CREDIT in credits
    assert acceptance.clip_problems([dict(c, label_burned=True) for c in (sky, space)]) == []
    assert assemble._closing(_bundle(SEA), NOW, 2.0, SMALL, 25.0)[0]       # the sky needs weather, space does not


@needs_ffmpeg
def test_a_satellite_picture_that_reaches_the_polar_night_says_so(monkeypatch):
    def half_black(seed):
        pixels = np.random.default_rng(seed).integers(60, 255, (18, 32, 3), dtype=np.uint8)
        pixels[:6] = 0
        out = io.BytesIO()
        Image.fromarray(pixels).resize((320, 180), Image.NEAREST).save(out, "JPEG")
        return out.getvalue()

    moscow = dict(SEA, name="Moscow", lat=55.75, lon=37.62)
    out = paths.sub_dir("films") / "a.mp4"
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([half_black(i) for i in range(10)]))
    assert films.satellite_days(moscow, NOW, SMALL, out)[1].endswith("10 days" + contracts.DUSK_NOTE)
    assert films.satellite_days(NAIROBI, NOW, SMALL, out)[1].endswith("10 days"), "no polar night in Kenya"
    monkeypatch.setattr(films, "_fetch", lambda urls, *_a, **_k: _answers([_picture(i) for i in range(10)]))
    assert films.satellite_days(moscow, NOW, SMALL, out)[1].endswith("10 days"), "nothing black"
