"""The route script: Santa's stops in the order midnight reaches them, in one folder for a player."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


@pytest.fixture()
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("dmm_santa_route", SCRIPTS / "dmm_santa_route.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "dmm_santa_route", mod)
    spec.loader.exec_module(mod)
    return mod


def test_the_trip_runs_west_along_midnight(script):
    stops = script.route(script.STOPS, 2026)
    names = [stop["name"] for stop in stops]
    assert len(stops) == len(set(names)) == len(script.STOPS)
    assert names[0] == "Apia" and names[2] == "Auckland" and names[-1] == "Honolulu"
    assert [s["midnight"] for s in stops] == sorted(s["midnight"] for s in stops)
    assert names.index("Sydney") < names.index("Kyoto") < names.index("Helsinki") < names.index("Paris") < names.index("Seattle")
    assert stops[-1]["midnight"] - stops[0]["midnight"] == 23 * 3600        # nearly a whole day of nights


def test_without_time_zones_there_is_no_route(script, monkeypatch):
    """All stops would get midnight in London, and Samoa would come near the end."""
    import zoneinfo

    def missing(name):
        raise zoneinfo.ZoneInfoNotFoundError(name)
    script.route(["Paris, FR"], 2026)
    zones = [m._zone for name, m in list(sys.modules.items()) if name.endswith("dmm.sun")]
    monkeypatch.setattr(zoneinfo, "ZoneInfo", missing)
    try:
        [z.cache_clear() for z in zones]
        with pytest.raises(SystemExit, match="pip install tzdata"):
            script.route(["Paris, FR"], 2026)
    finally:
        [z.cache_clear() for z in zones]


def test_file_names_sort_like_the_trip(script):
    assert script.file_name(2, "Nuku\u2018alofa") == "02_nukualofa.mp4"
    assert script.file_name(9, "Hu\u1ebf") == "09_hue.mp4" and script.file_name(40, "Rio de Janeiro") == "40_rio_de_janeiro.mp4"
    assert script.file_name(7, "\u6771\u4eac") == "07_stop.mp4"


def _run(script, monkeypatch, tmp_path, credits=("Weather: Open-Meteo.com (CC BY 4.0)",), fail=()):
    root, out = tmp_path / "comfy", tmp_path / "route"
    (root / "output").mkdir(parents=True, exist_ok=True)
    (tmp_path / "places.txt").write_text("Honolulu, US\n\nSydney, AU\nParis, FR\n", encoding="utf-8")
    asked = []

    def run_one(port, prompt, timeout):
        place = prompt["1"]["inputs"]["place"]
        asked.append(place)
        assert prompt["3"]["inputs"]["santa_mode"] == "today"
        if place in fail:
            return {"ok": False, "error": "the voice is missing"}
        (root / "output" / "r.mp4").write_bytes(place.encode())
        (root / "output" / "r.json").write_text(json.dumps({"credits": list(credits)}), encoding="utf-8")
        (root / "output" / "r.srt").write_text("1\n", encoding="utf-8")
        return {"ok": True, "report": "r.mp4"}
    monkeypatch.setattr(script, "run_one", run_one)
    monkeypatch.setattr(script, "check_report", lambda *a: [])
    code = script.main(["--comfy-root", str(root), "--out", str(out), "--places", str(tmp_path / "places.txt")])
    return code, asked, out


def test_reports_land_in_route_order_and_gaps_are_filled_later(script, monkeypatch, tmp_path):
    code, asked, out = _run(script, monkeypatch, tmp_path, fail=("Paris, FR",))
    assert code == 1 and asked == ["Sydney, AU", "Paris, FR", "Honolulu, US"]
    assert sorted(p.name for p in out.glob("*.mp4")) == ["01_sydney.mp4", "03_honolulu.mp4"]
    code, asked, out = _run(script, monkeypatch, tmp_path)
    files = sorted(out.glob("*.mp4"))
    assert code == 0 and asked == ["Paris, FR"] and [p.name for p in files] == ["01_sydney.mp4", "02_paris.mp4", "03_honolulu.mp4"]
    assert files[1].read_bytes() == b"Paris, FR" and not list(out.glob("*.part"))
    assert [os.path.getmtime(p) for p in files] == sorted(os.path.getmtime(p) for p in files)       # a player by date plays the trip
    assert (out / "02_paris.srt").is_file()


@pytest.mark.parametrize("credit", ["Traffic cameras: Caltrans", "Powered by TfL Open Data"])
def test_pictures_with_unknown_terms_stay_out(script, monkeypatch, tmp_path, capsys, credit):
    code, _asked, out = _run(script, monkeypatch, tmp_path, credits=("Weather: Open-Meteo.com (CC BY 4.0)", credit))
    assert code == 1 and list(out.iterdir()) == [] and "left out: pictures from" in capsys.readouterr().out


def test_only_printing_the_route_makes_nothing(script, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(script, "run_one", lambda *a: pytest.fail("ComfyUI was asked"))
    assert script.main(["--comfy-root", str(tmp_path / "x"), "--out", str(tmp_path / "route"), "--plan"]) == 0
    assert not (tmp_path / "route").exists() and "54_honolulu.mp4" in capsys.readouterr().out


def test_a_run_that_takes_too_long_is_stopped_alone(script, monkeypatch):
    """ComfyUI may be busy with somebody else's run: only our own leaves the queue."""
    import dmm_soak

    asked, now = [], {"queue_running": [[0, "theirs"]], "queue_pending": [[1, "ours"]]}

    def call(port, path, body=None, timeout=60):
        asked.append((path, body))
        return now if body is None else {}
    monkeypatch.setattr(dmm_soak, "_call", call)
    dmm_soak._cancel_and_wait(8188, "ours")
    assert ("/queue", {"delete": ["ours"]}) in asked and all(path != "/interrupt" for path, _body in asked)
    asked.clear()
    now["queue_running"] = [[0, "ours"]]
    dmm_soak._cancel_and_wait(8188, "ours", wait_s=0.0)
    assert ("/interrupt", {"prompt_id": "ours"}) in asked


@pytest.mark.parametrize("manifest", [{}, {"credits": []}, {"credits": None}])
def test_a_report_that_names_no_owner_stays_out(script, manifest):
    assert script.owners_not_to_show(manifest)
    assert script.owners_not_to_show({"credits": ["Globe: Natural Earth"]}) == []


def test_captions_of_a_copy_that_was_cut_off_go(script, tmp_path):
    (tmp_path / "new.mp4").write_bytes(b"film")
    (tmp_path / "01_apia.srt").write_text("old", encoding="utf-8")
    script.put(tmp_path / "new.mp4", tmp_path / "01_apia.mp4", 1e9)
    assert (tmp_path / "01_apia.mp4").is_file() and not (tmp_path / "01_apia.srt").exists()
