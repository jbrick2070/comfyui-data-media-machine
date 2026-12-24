"""AI pictures: off by default, told only what the data says, checked against it, always
labelled, and never in the way of a report when a model is missing or fails."""
from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import pytest

from dmm import acceptance, contracts, distill, imagine, paths, santa
from dmm._video import ai_still, render, weights
from dmm._video.errors import ModelFilesMissing
from tests.test_santa import _at, _bundle, _everyone

np = pytest.importorskip("numpy")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SEA = {"name": "At sea", "lat": 0.0, "lon": -140.0, "country": "", "timezone": "UTC"}
STYLE = "Watercolour painting with soft ink outlines, pale washes and rough paper"
STILL = {"style": STYLE, "still": (
    "La Befana, an old woman with a kind face, rides her broomstick low between the ochre houses of Rome at night, her dark violet cape flying behind her, "
    "a sack of presents tied to the broom, lamps glow in the shutters, the cobbled street below is dark, umbrella pines on the hill")}
MOTION = {"motion": "She swoops towards the viewer on her broomstick and leans into a sharp turn, her cape flaps and the shutters glow, the camera glides slowly backwards"}


def _told(place: str = "Rome, IT", **weather) -> dict:
    return imagine.brief(_bundle(place, now=_at(2027, 1, 5, 20), **{"condition": "clear sky", "cloud_pct": 5, **weather}), None, 0.0)


def _by_day(place: str, hour: int = 10, **weather) -> dict:
    bundle = _bundle(place, now=_at(2026, 12, 24, hour), **weather)
    del bundle["santa"]
    return imagine.brief(bundle, None, bundle["created_at"])


class _Model:
    """Answers from a list, and remembers what it was asked."""

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def __call__(self, messages, **_k):
        self.asked.append(messages)
        return json.dumps(self.replies.pop(0))


# ---------------- the facts ----------------
def test_every_traveller_can_be_put_into_words():
    for country, one in _everyone():
        words = imagine.traveller_in_words(one)
        assert "{" not in words and "a old" not in words and all(ord(c) < 128 for c in words), (country, words)
        keys = imagine.KEYWORDS.get(one["team"], ("reindeer",))
        assert any(k in words.lower() for k in keys), (country, words)
        for row in imagine._must_say(one):
            asked = row[0] in ("sits in the sleigh", one["who"].removeprefix("the "))         # not in the description itself
            assert imagine.re.search(row[1], row[0] if asked else words, imagine.re.I), (country, row, words)
        if one["team"] == "bell":
            assert "nobody" in words and not imagine.re.search(imagine._HOLY, words.replace("nobody", ""))


def test_a_brief_travels_as_plain_data_and_needs_no_map():
    told = _told()
    assert json.loads(json.dumps(told)) == told and told["light"] == "night"
    facts = imagine.facts_for(told)
    assert "Rome" in facts and "clear sky" in facts and "broomstick" in facts
    assert "The still has to say: Rome, broom, La Befana, old woman, violet dress" in facts
    sea = imagine.brief({"location": SEA, "lanes": {}}, None, 1797979200.0)
    assert sea["place"] == "the open sea" and "no land" in imagine.facts_for(sea) and "0 degrees north, 140 degrees west" in imagine.facts_for(sea)
    assert "gas lamps" in imagine.facts_for(imagine.brief(_bundle("Rome, IT", mode=contracts.SANTA_OLD), None, 0.0))


@pytest.mark.parametrize("lat, month, season", [(55, 12, "winter"), (55, 4, "spring"), (55, 9, "autumn"), (-33, 12, "summer"), (-33, 7, "winter"), (1, 7, "")])
def test_the_season_is_that_of_the_place(lat, month, season):
    assert imagine._season(lat, month) == season


# ---------------- what the model may say ----------------
@pytest.mark.parametrize("field, value, why", [
    ("style", "Photorealistic picture", "style"), ("style", "Cinematic", "style"), ("style", "Oil painting like a photo, with thick paint and dark colours", "photo"), ("style", "Folk print", "outlines"),
    ("still", STILL["still"].replace("umbrella pines", "snow-covered pines and falling snow"), "snow"),
    ("still", STILL["still"].replace("Rome", "a town"), "name the place"),
    ("still", STILL["still"].replace("broom", "flying chair").replace("Broom", ""), "broom"),
    ("still", STILL["still"].replace("dark violet cape", "violet evening"), "violet dress"),
    ("still", STILL["still"].replace("La Befana, an", "An"), "La Befana"),
    ("still", "La Befana on her broom in Rome", "words"), ("still", STILL["still"].replace("is dark,", "is bright,").replace("at night", "at noon"), "night"),
    ("still", STILL["still"].replace("an old woman with a kind face", "smiling under the moon,"), "old woman"),
    ("still", STILL["still"].replace("umbrella pines", "a webcam"), "webcam"),
    ("still", STILL["still"].replace("umbrella pines", "cherry blossoms"), "winter"),
])
def test_a_still_that_leaves_the_facts_is_refused(field, value, why):
    check = imagine.still_check(_told())
    assert check(STILL) is None
    assert why in check(dict(STILL, **{field: value}))


def test_a_traveller_sits_in_the_sleigh_and_does_not_run_after_it():
    rows = imagine._must_say(santa.TRADITIONS["AU"][0])
    pattern = dict((words, pattern) for words, pattern in rows)["sits in the sleigh"]
    for good in ("Santa sits in his big red sleigh", "Santa, seated in a red sleigh", "Santa rides a sleigh", "Santa steers the sleigh"):
        assert imagine.re.search(pattern, good), good
    assert not imagine.re.search(pattern, "a bearded man flies through the night, pulled by pairs of white kangaroos carrying parcels in a red sleigh")


def test_the_weather_a_place_has_may_be_shown():
    wet = dict(STILL, still=STILL["still"] + ", puddles and soft rain")
    assert "rain" in imagine.still_check(_told())(wet)or "puddles" in imagine.still_check(_told())(wet)
    assert imagine.still_check(_told(condition="light rain"))(wet) is None


def test_nobody_is_shown_where_only_a_bell_comes():
    bell = santa._christ_child("Christkind")
    told = dict(_told(), traveller={"who": bell["who"], "words": imagine.traveller_in_words(bell), "team": "bell", "way": "gliding", "must": [["bell", "bell"]]})
    reply = {"motion": "The little golden bell rings and swings to and fro as an angel lifts it over the roofs, ribbons flutter, the camera glides slowly forward"}
    assert "angel" in imagine.motion_check(told)(reply)
    assert imagine.motion_check(told)({"motion": reply["motion"].replace("an angel lifts it", "it floats")}) is None


@pytest.mark.parametrize("spot, setting, where, no", [
    ("23.5, 11", "land", "empty land far from any town", "waves"), ("-80, 0", "land", "empty land far from any town", "waves"),
    ("42.5, 105", "land", "empty land near Dalandzadgad, Mongolia", "waves"), ("0, -160", "water", "the open sea", "house"),
    ("-17, 179", "water", "the open sea near Labasa, Fiji", "street"),
])
def test_far_from_towns_the_map_tells_land_from_sea(spot, setting, where, no):
    for told in (_told(spot), _by_day(spot)):
        assert told["setting"] == setting and told["where"] == where
        words = " ".join((imagine.facts_for(told), imagine.plain_still(told)["still"], imagine.plain_motion(told)["motion"]))
        assert no not in words.replace("no houses", "").lower(), words
    still = imagine.plain_still(told)["still"] + " A lone lantern shines in the dark far away, with a wide empty horizon and nobody around it."
    assert imagine.still_check(told)({"style": STYLE, "still": still}) is None


@pytest.mark.parametrize("place, text", [
    ("Hue, VN", "People on bicycles cross the bridge over the Perfume River in {place}, wet lotus leaves shine beside wooden boats and tiled temple roofs"),
    ("Santa Marta, CO", "A golden bell with a red ribbon rings above the white houses of {place}, parcels float behind it, palm trees bend and lamps glow in the dark night"),
])
def test_the_name_of_the_place_is_never_what_is_wrong(place, text):
    told = _by_day(place) if "VN" in place else _told(place)
    assert told["place"] not in ("Hue", "") and imagine.still_check(told)({"style": STYLE, "still": text.format(place=told["place"])}) is None
    if "CO" in place:
        assert told["traveller"]["team"] == "bell"
        assert "Santa" in imagine.still_check(told)({"style": STYLE, "still": "Santa rings a golden bell in " + text.format(place=told["place"])})
    assert "English letters" in imagine.still_check(told)({"style": STYLE, "still": text.format(place=told["place"]) + " \u043d\u043e\u0447\u044c"})


def test_no_sunshine_under_a_closed_sky():
    grey, clear = _by_day("Helsinki, FI"), _by_day("Helsinki, FI", condition="clear sky", cloud_pct=5)
    assert "low sun behind clouds" in grey["light"] and "golden" not in imagine.facts_for(grey) and "no sunshine" in imagine.facts_for(grey)
    assert clear["light"] == "low golden sun"
    sunny = {"style": STYLE, "still": "Trams roll past the green domes of Helsinki in golden sunlight, people in thick coats hurry over the wide square beside the harbour"}
    assert "sunlight" in imagine.still_check(grey)(sunny) and imagine.still_check(clear)(sunny) is None
    assert imagine.still_check(grey)(dict(sunny, still=sunny["still"].replace("golden sunlight", "grey light"))) is None
    night = _told(condition="overcast", cloud_pct=100)
    assert "no moon" in imagine.facts_for(night) and "moon" in imagine.still_check(night)(dict(STILL, still=STILL["still"] + ", a full moon above"))


# ---------------- writing ----------------
def test_the_model_writes_both_prompts_and_nothing_is_added_to_them():
    model = _Model(STILL, MOTION)
    [words] = imagine.write_prompts([_told()], generate=model)
    assert words == {"still": f"{STYLE}. {STILL['still']}. {STYLE}.", "motion": MOTION["motion"] + ".", "by": "ai"}
    assert STILL["still"] in model.asked[1][1]["content"], "the second question shows the picture that was written"


def test_a_wrong_answer_is_told_what_was_wrong():
    wrong = dict(STILL, still=STILL["still"] + ", heavy snowfall")
    model = _Model(wrong, STILL, MOTION)
    [words] = imagine.write_prompts([_told()], generate=model)
    assert words["by"] == "ai" and "snow" in model.asked[1][-1]["content"]


def test_shots_share_a_style_and_know_what_was_shown():
    model = _Model(STILL, MOTION, dict(STILL, style="Fresco with cracked plaster, earthy colours and thin dark outlines"), MOTION)
    first, second = imagine.write_prompts([_told(), _told()], generate=model)
    assert all(words["still"].startswith(STYLE) and words["still"].endswith(STYLE + ".") for words in (first, second))
    assert "Already shown: La Befana" in model.asked[2][1]["content"]


def test_without_a_usable_answer_the_facts_are_written_plainly(caplog):
    told = _told()
    bad = {"still": "no", "motion": "no"}
    tries = imagine.TRIES * 2 * 2
    model = _Model(*[bad] * tries)
    [words] = imagine.write_prompts([told], generate=model)
    assert words["by"] == "plain" and not model.replies and "Rome" in words["still"] and "broomstick" in words["still"]
    assert imagine.write_prompts([told]) == [words], "the same without any model on this computer"

    def broken(*_a, **_k):
        raise RuntimeError("out of memory")

    assert imagine.write_prompts([told], generate=broken) == [words]


# ---------------- which shots ----------------
def _choose(monkeypatch, state_dir, **options):
    from dmm import net
    from dmm.scene import choose_scenes

    def refuse(url, **_k):
        raise net.FetchError("no network in this test: " + url)

    monkeypatch.setattr(net, "fetch", refuse)
    bundle = {"run_id": "", "location": SEA, "lanes": {}, "credits": [], "created_at": 1797979200.0}
    return choose_scenes(bundle, 2, use_cameras=False, use_satellite=False, **options)


def test_only_a_drawn_shot_gets_a_brief_and_only_when_asked(monkeypatch, state_dir):
    shots, _credits, _notes = _choose(monkeypatch, state_dir)
    assert not any("ai" in s for s in shots)
    shots, _credits, notes = _choose(monkeypatch, state_dir, ai_pictures=True)
    assert all(s["ai"]["place"] == "the open sea" and s["source_kind"] == contracts.SRC_SYNTHETIC for s in shots)
    assert any("AI" in n for n in notes)
    json.dumps(shots)


def test_real_cameras_stay_real_and_santa_mode_adds_one_shot(replay_cams):
    from dmm.scene import choose_scenes

    bundle = {k: v for k, v in _bundle("Helsinki, FI", now=replay_cams).items() if k != "santa"}
    plain, _credits, _notes = choose_scenes(bundle, 2, use_satellite=False, use_map=False, ai_pictures=True)
    assert {s["source_kind"] for s in plain} == {contracts.SRC_CAMERA} and not any("ai" in s for s in plain)
    bundle["santa"] = santa.plan(bundle, contracts.SANTA_NOW, replay_cams, use_map=False)
    told, _credits, _notes = choose_scenes(bundle, 2, use_satellite=False, use_map=False, ai_pictures=True)
    assert [s["source_kind"] for s in told] == [contracts.SRC_CAMERA] * 2 + [contracts.SRC_SYNTHETIC]
    assert [("ai" in s) for s in told] == [False, False, True] and "reindeer" in told[-1]["ai"]["traveller"]["words"]


def test_the_switch_is_the_last_input_and_off():
    from dmm.nodes.locate_gather import DMMSceneSource

    optional = DMMSceneSource.INPUT_TYPES()["optional"]
    assert list(optional)[-1] == "ai_pictures" and optional["ai_pictures"][1]["default"] is False


def test_the_voice_says_that_such_pictures_are_not_real():
    drawn = {"source_kind": contracts.SRC_SYNTHETIC, "motion": contracts.MOVE_DRAW, "ai": {"place": "Rome"}}
    assert "not real" in " ".join(distill.picture_lines([drawn]))
    both = distill.picture_lines([{"source_kind": contracts.SRC_CAMERA}, drawn])
    assert "public cameras" in both[0] and both[1] == "One more picture is not real: it is made from the data, and says so."
    assert distill.picture_lines([{"source_kind": contracts.SRC_CAMERA}, drawn, drawn])[-1].startswith("Two more pictures are not real: they are")
    assert "so the street pictures are" in distill.picture_lines([drawn, drawn])[0] and "so the street picture is" in distill.picture_lines([drawn])[0]
    for setting in ("water", "land"):
        assert "street" not in " ".join(distill.picture_lines([dict(drawn, ai={"setting": setting})]))


# ---------------- the files ----------------
def _install(folder, *names):
    entries = {f.name: f for choices in weights.STILL_FILES.values() for f in choices}
    for name in names:
        d = folder / entries[name].subfolder
        d.mkdir(parents=True, exist_ok=True)
        with open(d / name, "wb") as fh:
            fh.truncate(1)


@pytest.fixture()
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "resolve", lambda e: str(p) if (p := tmp_path / e.subfolder / e.name).is_file() else None)
    monkeypatch.setattr(weights, "problem_with", lambda e: "" if weights.resolve(e) else "not found")
    return tmp_path


def test_the_smallest_file_the_card_can_run_is_used(models):
    _install(models, "z_image_turbo_nvfp4.safetensors", "z_image_turbo_bf16.safetensors", "qwen_3_4b.safetensors", "ae.safetensors")
    assert ai_still.find_files(fp4=True)["unet"] == "z_image_turbo_nvfp4.safetensors"
    assert ai_still.find_files(fp4=False)["unet"] == "z_image_turbo_bf16.safetensors"


def test_missing_files_name_the_command_and_the_ones_it_fetches(models):
    with pytest.raises(ModelFilesMissing) as info:
        ai_still.find_files(fp4=True)
    text = str(info.value)
    assert "AI pictures cannot start" in text and r"dmm_provision.py --comfy-root C:\ComfyUI --ai-pictures --no-video`" in text
    assert [m[0] for m in info.value.missing] == [f.name for f in weights.still_downloads()]


def test_every_file_is_pinned():
    for choices in weights.STILL_FILES.values():
        assert sum(f.fetch for f in choices) == 1
        for f in choices:
            assert len(f.sha256) == 64 and len(f.revision) == 40 and f.size > 0 and "fp4_mixed" not in f.name


def test_a_paper_edge_is_cut_off_and_nothing_else():
    noise = np.random.default_rng(1).integers(0, 200, (240, 416, 3), dtype=np.uint8)
    framed = np.full((240, 416, 3), 246, np.uint8)
    framed[12:228, 16:402] = noise[12:228, 16:402]
    out = ai_still.without_margin(framed)
    assert out.shape == framed.shape and max(out[:3].mean(), out[-3:].mean(), out[:, :3].mean(), out[:, -3:].mean()) < 150
    assert ai_still.without_margin(noise) is noise
    lonely = np.full((240, 416, 3), 246, np.uint8)
    lonely[100:140, 200:240] = 20
    assert ai_still.without_margin(lonely) is lonely, "a small subject on plain paper is not a frame"


# ---------------- the video step ----------------
SMALL = (208, 120)


@pytest.fixture()
def painting(state_dir, monkeypatch):
    """A drawn shot with a brief, a camera shot, and stand-ins for every model."""
    from PIL import Image

    from dmm import drawing

    calls = SimpleNamespace(tier=None, requests=[], picture=np.full((120, 208, 3), 90, np.uint8), clip=True)
    stills = paths.sub_dir("stills")
    for name in ("s01", "s02"):
        Image.new("RGB", SMALL, (40, 60, 90)).save(stills / (name + ".jpg"))
    calls.drawn = {"shot_id": "s02", "role": "wide", "source_kind": contracts.SRC_SYNTHETIC, "still_path": paths.to_rel(stills / "s02.jpg"),
                   "label": contracts.SYNTHETIC_LABEL, "camera": {}, "prompt": "", "motion": contracts.MOVE_ZOOM, "frames": 97, "ai": _told()}

    def rendered(lane, request, _prepared, _still):
        calls.requests.append(request)
        out = state_dir / "raw.mp4"
        out.write_bytes(b"clip")
        return {"out_path": str(out), "frame_count": 97} if calls.clip else None

    def lane(tier):
        calls.tier = tier
        return SimpleNamespace(render_canvas=(832, 480), target_fps=25, assert_usable=lambda *a, **k: "ok", prepare=lambda *a, **k: {}, teardown=lambda *_a: None)

    monkeypatch.setattr(ai_still, "find_files", lambda: {"unet": "u", "clip": "c", "vae": "v"})
    monkeypatch.setattr(ai_still, "make", lambda _files, jobs: [calls.picture for _job in jobs])
    monkeypatch.setattr(render, "_require_weights", lambda tier: {})
    monkeypatch.setattr(render, "_make_lane", lane)
    monkeypatch.setattr(render, "_render_faithful", rendered)
    monkeypatch.setattr(render, "evict_other_heavy_models", lambda **_k: {})
    monkeypatch.setattr(render, "_resize", lambda src, size, dst: shutil.copyfile(src, dst))
    monkeypatch.setattr(render, "_clip_without_model", lambda i, shot, still, tier, size: {
        "shot_id": shot["shot_id"], "source_kind": shot["source_kind"], "label": shot["label"], "mp4_path": "clips/x.mp4", "frames": 97, "fps": 25.0})
    monkeypatch.setattr(drawing, "helper_count", lambda _count: 0)
    return calls


@pytest.mark.parametrize("tier", contracts.TIERS)
def test_a_painted_shot_is_moved_by_the_model_and_says_what_it_is(painting, tier):
    [clip] = render.render_shots([painting.drawn], tier, 3)
    assert painting.tier == render.lane_tier(tier, contracts.MODEL_AUTO)
    assert clip["source_kind"] == contracts.SRC_GENERATED and clip["label"] == contracts.GENERATED_SANTA_LABEL
    assert clip["prompts"]["by"] == "plain" and painting.requests[0]["text_prompt"] == clip["prompts"]["motion"]
    assert painting.requests[0]["asset_refs"]["init_image"].endswith("s02_ai.jpg")
    assert clip["film"]["times"] == [painting.drawn["ai"]["at"]] and painting.requests[0]["camera"] is False
    assert acceptance.clip_problems([dict(clip, label_burned=True)]) == []
    assert acceptance.clip_problems([dict(clip, label_burned=True, label="")])


def test_an_everyday_painting_shows_the_weather_it_was_painted_from(painting):
    [clip] = render.render_shots([dict(painting.drawn, ai=_by_day("Rome, IT"))], contracts.TIER_16GB, 3)
    assert "film" not in clip and clip["prompts"]


@pytest.mark.parametrize("snow_m, condition, said, unsaid, wrong", [
    (0.19, "overcast", "19 centimetres lie on the ground and the roofs. No snow is falling", "no snow", "snowflakes drift past the window"),
    (0.19, "light snow", "19 centimetres lie on the ground", "No snow is falling", None), (0.0, "overcast", "no snow", "centimetres", "snow on the roofs"),
])
def test_snow_is_painted_only_where_it_lies_or_falls(snow_m, condition, said, unsaid, wrong):
    told = _by_day("Oslo", snow_m=snow_m, condition=condition)
    facts = imagine.facts_for(told)
    assert said in facts and unsaid not in facts
    for text, fine in (("snow on the roofs of Oslo", snow_m > 0), (wrong, False)):
        if text:
            problem = imagine._problem(told, "still", " ".join([text] + ["quiet"] * 40), imagine.STILL_WORDS)
            assert (problem is None) == fine, (text, problem)


@pytest.mark.parametrize("lost", ["picture", "clip"])
def test_when_a_picture_or_its_movement_fails_the_drawing_is_shown(painting, lost):
    setattr(painting, lost, None)
    [clip] = render.render_shots([painting.drawn], "16gb", 3)
    assert clip["source_kind"] == contracts.SRC_SYNTHETIC and clip["label"] == contracts.SYNTHETIC_LABEL and "prompts" not in clip


@pytest.mark.parametrize("step", ["_render_faithful", "_make_lane", "_require_weights"])
def test_an_error_while_a_picture_is_moved_costs_only_that_shot(painting, monkeypatch, step):
    def broken(*_a, **_k):
        raise MemoryError("CUDA out of memory")

    if step == "_require_weights":           # the files are looked for before any work, so that error stays
        monkeypatch.setattr(render, "_require_weights", broken)
        with pytest.raises(MemoryError):
            render.render_shots([painting.drawn], "16gb", 3)
        return
    monkeypatch.setattr(render, step, broken)
    clips = render.render_shots([painting.drawn, dict(painting.drawn, shot_id="s01")], "16gb", 3)
    assert [c["source_kind"] for c in clips] == [contracts.SRC_SYNTHETIC] * 2 and all("prompts" not in c for c in clips)


def test_a_camera_shot_the_model_cannot_move_still_stops_the_step(painting, monkeypatch):
    def broken(*_a, **_k):
        raise MemoryError("CUDA out of memory")

    monkeypatch.setattr(render, "_render_faithful", broken)
    camera = {k: v for k, v in painting.drawn.items() if k != "ai"}
    camera.update(shot_id="s01", source_kind=contracts.SRC_CAMERA, label=contracts.CAMERA_LABEL, motion=contracts.MOVE_MODEL, still_path=paths.to_rel(paths.sub_dir("stills") / "s01.jpg"))
    with pytest.raises(MemoryError):
        render.render_shots([camera, painting.drawn], "16gb", 3, video_model=contracts.MODEL_AUTO)


@pytest.mark.parametrize("broken", ["lease", "nodes"])
def test_a_busy_card_or_a_missing_node_gives_no_picture_but_no_error(monkeypatch, broken):
    from dmm._shared import gpu_residency
    from dmm._video import wrapper_bridge

    def refuse(*_a, **_k):
        raise RuntimeError("held by another program")

    monkeypatch.setattr(wrapper_bridge, "resolve_graph_classes", refuse if broken == "nodes" else lambda _names: {})
    monkeypatch.setattr(gpu_residency, "acquire", refuse)
    assert ai_still.make({"unet": "u", "clip": "c", "vae": "v"}, [("a", 1), ("b", 2)]) == [None, None]


def test_missing_files_stop_the_step_before_any_work(painting, monkeypatch):
    def gone():
        raise ModelFilesMissing("AI pictures", [("x", "vae", "not found")], "--ai-pictures --no-video")

    monkeypatch.setattr(ai_still, "find_files", gone)
    monkeypatch.setattr(render, "_clip_without_model", lambda *_a: pytest.fail("work before the check"))
    with pytest.raises(ModelFilesMissing):
        render.render_shots([dict(painting.drawn, shot_id="s01", ai=None), painting.drawn], "16gb", 3)


def test_the_labels_never_claim_a_live_view():
    assert all("AI" in label and "not a live view" in label for label in contracts.GENERATED_LABELS)
    told = imagine.brief(_bundle("Dublin, IE"), None, 0.0)
    known, unknown = dict(told, map=["low houses"], condition="overcast"), dict(told, map=[], condition="no weather reported", temp_c=None, wind_kmh=None)
    if not told.get("traveller"):
        assert imagine.label_for(known) == contracts.GENERATED_LABEL and imagine.label_for(unknown) == contracts.GENERATED_BARE_LABEL
    assert imagine.label_for(dict(unknown, traveller={"who": "Santa"})) == contracts.GENERATED_SANTA_LABEL
    assert "Weather: not known. Show no" in imagine.facts_for(unknown) and "calm" not in imagine.facts_for(unknown)
    others = {*contracts.CAMERA_LABELS, *contracts.MAP_LABELS, *contracts.SYNTHETIC_LABELS}
    assert not others & set(contracts.GENERATED_LABELS)
