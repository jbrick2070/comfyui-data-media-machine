"""Sprint 4 acceptance: facts from data, numbers survive, labels burn in, A/V match."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone

import pytest

from dmm import geo, paths
from dmm.contracts import SRC_CAMERA, SRC_SATELLITE, SRC_SYNTHETIC, SYNTHETIC_LABEL

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")


# ---------------- snow on the ground ----------------
@pytest.mark.parametrize("country, snow_m, said", [
    ("FI", 0.19, "About 19 centimetres of snow cover the ground."), ("US", 0.19, "About 7 inches of snow cover the ground."),
    ("US", 0.02, "A thin layer of snow covers the ground."), ("FI", 0.0, None), ("FI", None, None),
])
def test_the_voice_tells_the_snow_that_lies(country, snow_m, said):
    from dmm import distill

    weather = {"temp_c": -5.0, "condition": "overcast", "snow_m": snow_m}
    bundle = {"location": {"country": country}, "lanes": {"weather": {"status": "live", "data": weather}}}
    for brief in (True, False):
        told = [line for line in distill.weather_lines(bundle, brief=brief) if "snow" in line]
        assert told == ([said] if said else [])


def test_snow_is_read_to_the_centimetre():
    from dmm import day
    from dmm.providers.feeds import OpenMeteoHours, OpenMeteoWeather

    loc = geo.locate("Oslo", allow_online=False)
    now, times = OpenMeteoWeather(), [1000 + 3600 * k for k in range(26)]
    now.get_json = lambda _url: {"current": {"time": 1000, "temperature_2m": -3.0, "snow_depth": 0.19}}
    assert "snow_depth" in now.url(loc) and now.fetch(loc)["data"]["snow_m"] == 0.19
    hours = OpenMeteoHours()
    hours.get_json = lambda _url: {"hourly": {"time": times, "temperature_2m": [-3.0] * 26, "snow_depth": [0.01 * k for k in range(26)]}}
    assert "snow_depth" in hours.url(loc)
    assert day.weather_at(hours.fetch(loc)["data"], 1000 + 3600 * 5.5)["snow_m"] == pytest.approx(0.055)


# ---------------- sun ----------------
@pytest.mark.parametrize("lat,lon,tz,rise,sset", [
    (34.0522, -118.2437, "America/Los_Angeles", "06:53", "16:46"),
    (51.5085, -0.1257, "Europe/London", "08:02", "15:52"),
    (-33.8678, 151.2073, "Australia/Sydney", "05:40", "20:04"),
])
def test_sun_times_match_published_values(lat, lon, tz, rise, sset):
    from dmm.sun import sun_day

    sd = sun_day(lat, lon, tz, datetime(2026, 12, 19, 20, 0, tzinfo=timezone.utc))
    assert sd.state == "normal"
    assert sd.sunrise.strftime("%H:%M") == rise and sd.sunset.strftime("%H:%M") == sset


def test_sun_polar_night_and_day():
    from dmm.sun import sun_day

    when = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    assert sun_day(69.65, 18.96, "Europe/Oslo", when).state == "polar_night"
    assert sun_day(-77.85, 166.67, "Antarctica/McMurdo", when).state == "polar_day"


# ---------------- distiller ----------------
def _gathered(place, replay):
    from dmm.gather import gather

    return gather(geo.locate(place, allow_online=False))


def test_us_report_uses_fahrenheit_and_mph(replay):
    from dmm.distill import distill

    facts = distill(_gathered("Los Angeles, US", replay), replay)
    text = " ".join(facts)
    assert facts[0].startswith("This is Los Angeles, California.")
    assert "metres" not in text and "within about 30 miles" in text
    assert "miles per hour" in text and "kilometres per hour" not in text
    w = _gathered("Los Angeles, US", replay)["lanes"]["weather"]["data"]
    assert f"{round(w['temp_c'] * 9 / 5 + 32)} degrees" in text


@pytest.mark.parametrize("km, said", [(0, "less than a mile"), (1.2, "about 1 mile"), (6, "about 4 miles"), (50, "about 30 miles"),
                                      (300, "about 190 miles"), (2400, "about 1,490 miles")])
def test_distances_in_miles_are_round_and_never_nothing(km, said):
    from dmm.distill import _distance

    assert _distance(km, "mph") == said and "kilometre" in _distance(km, "kmh")


@pytest.mark.parametrize("condition, said", [
    ("snow", "It is 5 degrees with snow."), ("clear sky", "It is 5 degrees and clear."), ("unknown", "It is 5 degrees."),
    ("light rain", "It is 5 degrees with light rain."), ("overcast", "It is 5 degrees and overcast."), (None, "It is 5 degrees."),
    ("thunderstorm with hail", "It is 5 degrees with thunderstorms and hail.")])
def test_the_weather_is_a_sentence_a_person_would_say(condition, said):
    from dmm.contracts import LIVE
    from dmm.distill import weather_lines

    bundle = {"location": {"country": "DE"}, "lanes": {"weather": {"status": LIVE, "data": {"temp_c": 5.0, "condition": condition}}}}
    assert weather_lines(bundle, brief=True)[0] == said


@pytest.mark.parametrize("place, unit, said", [
    ("12 km NNE of Cabazon, CA", "mph", "about 7 miles north-northeast of Cabazon, CA"),
    ("85 km SW of Hihifo, Tonga", "kmh", "85 kilometres southwest of Hihifo, Tonga"),
    ("1 km E of Selfoss, Iceland", "kmh", "1 kilometre east of Selfoss, Iceland"),
    ("south of the Fiji Islands", "kmh", "south of the Fiji Islands")])
def test_the_voice_says_where_an_earthquake_was(place, unit, said):
    from dmm.distill import _quake_place

    assert _quake_place(place, unit) == said


def test_metric_report_elsewhere(replay):
    from dmm.distill import distill

    text = " ".join(distill(_gathered("Reykjavik, IS", replay), replay))
    assert "kilometres per hour" in text and "Iceland" in text


def test_open_ocean_is_named_plainly(replay):
    from dmm.distill import distill

    facts = distill(_gathered("0, -160", replay), replay)
    assert facts[0].startswith("This is the open ocean, 0.0 degrees north, 160.0 degrees west.")


@pytest.mark.parametrize(("count", "event", "said"), [
    (1, "Extreme Cold Warning", "1 weather alert is active: an extreme cold warning."),
    (3, "Winter Storm Warning", "3 weather alerts are active, including a winter storm warning."),
    (2, "", "2 weather alerts are active."),
])
def test_a_warning_gets_the_right_article(count, event, said):
    from dmm import distill

    bundle = {"location": {"country": "US"}, "lanes": {
        "alerts": {"status": "live", "data": {"count": count, "alerts": [{"event": event}]}},
        "hazards": {"status": "live", "data": {"count": 1, "events": [{"alert": "Orange", "type": "wildfire", "distance_km": 100}]}}}}
    assert distill.alert_lines(bundle) == [said, "GDACS lists an orange alert wildfire, about 60 miles away."]


def test_a_city_that_is_a_country_is_named_once():
    from dmm import distill, geo

    for place, said in (("Singapore", "This is Singapore. It is"), ("Oslo", "This is Oslo, Norway. It is")):
        assert distill.place_line({"location": geo.locate(place, allow_online=False)}, 1798000000.0).startswith(said)


@pytest.mark.parametrize("spot, said", [
    ("23.5, 11", "This is a spot far from any town, 23.5 degrees north, 11.0 degrees east."),
    ("42.5, 105", "This is near Dalandzadgad, Mongolia."), ("-17, 179", "This is open water near Labasa, Fiji."),
])
def test_a_desert_is_not_called_an_ocean(spot, said):
    from dmm.distill import place_line

    assert place_line({"location": geo.locate(spot, allow_online=False)}, 0.0).startswith(said)


def test_every_number_in_facts_comes_from_the_data(replay):
    """No invented figures: each number in the facts appears in the bundle
    (after unit conversion), the clock, or the fixed thresholds we state."""
    from dmm.distill import _distance, build_script, distill

    bundle = _gathered("London, GB", replay)
    facts = distill(bundle, replay)
    script = build_script(facts, " ".join(facts), False)
    assert script["numbers"], facts
    raw = json.dumps(bundle)
    fixed = {"2.5"}  # the stated earthquake magnitude floor
    for n in script["numbers"]:
        bare = n.rstrip("%").replace(",", "")
        computed = [f for f in facts if f.startswith(("This is", "Sunrise", "Sunset"))]  # clock and sun math
        traced = bare in raw or n in fixed or ":" in n or any(n in f for f in computed)
        if not traced:  # converted values: wind mph, rounded temperatures
            traced = any(bare == str(round(v)) for v in _all_numbers(bundle))
            traced = traced or any(bare == str(round(v / 1.609)) for v in _all_numbers(bundle))
            traced = traced or any(f"about {n} miles" == _distance(v, "mph") for v in _all_numbers(bundle))
        assert traced, (n, facts)


def _all_numbers(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _all_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _all_numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield obj


def test_unavailable_lanes_are_not_mentioned(replay):
    from dmm.distill import distill

    bundle = _gathered("Nairobi, KE", replay)
    text = " ".join(distill(bundle, replay)).lower()
    assert "alert is active" not in text and "alerts are active" not in text
    assert "waves" not in text  # marine unavailable inland


def test_camera_honesty_line(replay):
    from dmm.distill import distill

    b = _gathered("Tokyo, JP", replay)
    synth = [{"source_kind": SRC_SYNTHETIC}]
    assert "drawn from the data" in " ".join(distill(b, replay, shots=synth))
    cam = [{"source_kind": SRC_CAMERA}]
    assert "public cameras" in " ".join(distill(b, replay, shots=cam))


def test_script_node_keeps_template_when_rewrite_changes_a_number(replay, monkeypatch, state_dir):
    from dmm.llm import rewrite as rw
    from dmm.nodes.script import DMMScript

    bundle = _gathered("London, GB", replay)
    real = rw.rewrite_narration

    def fake_rewrite(facts, style, numbers, **_):
        return real(facts, style, numbers,
                                    generate=lambda *a, **k: json.dumps({"narration": "It is 99 degrees."}))

    monkeypatch.setattr(rw, "rewrite_narration", fake_rewrite)
    script, narration = DMMScript().run(bundle, "calm documentary", True, 0)
    assert script["rewritten"] is False
    assert narration == rw.template_narration(script["facts"])


def test_script_node_without_rewrite(replay, state_dir):
    from dmm.nodes.script import DMMScript

    script, narration = DMMScript().run(_gathered("Sydney, AU", replay), "morning news", False, 0)
    assert script["rewritten"] is False and "Sydney" in narration and script["numbers"]


# ---------------- overlay, acceptance, assembly ----------------
def _make_clip(state, shot_id, kind, label, seconds=2.0, colour="0x334455"):
    import subprocess

    out = paths.sub_dir("clips") / f"{shot_id}.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"color=c={colour}:s=832x480:r=24:d={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(out)], check=True)
    return {"shot_id": shot_id, "mp4_path": paths.to_rel(out), "frames": int(seconds * 24), "fps": 24.0,
            "source_kind": kind, "label": label, "seconds_to_render": 0.0, "peak_vram_gib": 0.0}


def _make_voice(seconds=4.0):
    import numpy as np

    from dmm.voice.wav import write_float_wav

    out = paths.sub_dir("voice") / "v.wav"
    t = np.linspace(0, seconds, int(24000 * seconds), endpoint=False)
    write_float_wav(out, (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32"), 24000)
    return {"wav_path": paths.to_rel(out), "seconds": seconds, "sample_rate": 24000}


def test_acceptance_refuses_unburned_or_unlabelled_clips():
    from dmm.acceptance import AcceptanceError, check_clips

    good = {"shot_id": "s01", "source_kind": SRC_SYNTHETIC, "label": SYNTHETIC_LABEL, "label_burned": True}
    check_clips([good])
    with pytest.raises(AcceptanceError, match="not burned"):
        check_clips([dict(good, label_burned=False)])
    with pytest.raises(AcceptanceError, match="synthetic label"):
        check_clips([dict(good, label="A lovely view")])
    with pytest.raises(AcceptanceError, match="satellite label"):
        check_clips([dict(good, source_kind=SRC_SATELLITE, label="x")])


def test_overlay_image_draws_label_area():
    import numpy as np

    from dmm.hud import overlay_image

    img = overlay_image((832, 480), SYNTHETIC_LABEL, "Tokyo | Sat 19 Dec 16:32", "CLEAR   HUM 40%", "Credits")
    alpha = np.asarray(img)[..., 3]
    assert alpha[380:450, 0:200].max() > 0      # label box, lower left
    assert alpha[0:30, 0:100].max() > 0         # top line
    assert alpha[200:300, 300:500].max() == 0   # middle stays clear


@needs_ffmpeg
def test_burn_overlays_marks_and_changes_every_clip(state_dir):
    from dmm.hud import burn_overlays

    clips = [_make_clip(state_dir, "s01", SRC_SYNTHETIC, SYNTHETIC_LABEL)]
    out = burn_overlays(clips, bundle=None)
    assert out[0]["label_burned"] and out[0]["mp4_path"] != clips[0]["mp4_path"]
    assert paths.from_rel(out[0]["mp4_path"]).stat().st_size > 0


@needs_ffmpeg
def test_assemble_node_end_to_end(state_dir, replay):
    from dmm.assemble.mux import probe_duration
    from dmm.nodes.assemble import DMMAssemble

    bundle = _gathered("London, GB", replay)
    clips = [_make_clip(state_dir, "s01", SRC_CAMERA, "Live camera still, motion generated: Trafalgar Square, Transport for London, 07:36"),
             _make_clip(state_dir, "s02", SRC_SYNTHETIC, SYNTHETIC_LABEL, colour="0x553322")]
    result = DMMAssemble().execute(clips, _make_voice(4.5), "london_test", "minimal", "data ambient", bundle=bundle)
    rel = result["result"][0]
    final = paths.output_dir() / rel
    assert final.exists()
    v, a = probe_duration(final, "v:0"), probe_duration(final, "a:0")
    assert abs(v - a) <= 1 / 24 + 1e-3
    manifest = json.loads((final.with_suffix(".json")).read_text(encoding="utf-8"))
    from dmm.acceptance import manifest_problems

    assert manifest_problems(manifest) == []


def test_music_bed_follows_the_weather():
    from dmm import music

    rainy = music.plan({"condition": "rain", "temp_c": 5, "wind_kmh": 10, "is_day": True})
    sunny = music.plan({"condition": "clear sky", "temp_c": 28, "wind_kmh": 30, "is_day": True})
    assert rainy["minor"] and not sunny["minor"]
    assert sunny["root"] > rainy["root"] and sunny["bpm"] > rainy["bpm"]
    audio = music.render(3.0, {"condition": "clear sky"})
    assert audio.shape == (3 * music.SR, 2) and 0.2 < float(abs(audio).max()) <= 0.26
