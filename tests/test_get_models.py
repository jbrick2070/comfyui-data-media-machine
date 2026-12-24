"""get_models.py: the one download a registry install needs, tested without a network."""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
DATA = {"onnx/model.onnx": b"model bytes", "voices/af_heart.bin": b"voice bytes"}


@pytest.fixture
def tool(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("dmm_get_models", REPO / "get_models.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.syspath_prepend(str(REPO))
    spec.loader.exec_module(mod)
    hub = tmp_path / "hub"
    monkeypatch.setattr(mod.hf_cache, "pin_hf_home", lambda: None)
    monkeypatch.setattr(mod.hf_cache, "hub_cache_dir", lambda: hub)
    monkeypatch.setattr(mod.hf_cache, "hub_cache_dirs", lambda: [hub])
    files = tuple((n, len(b), hashlib.sha256(b).hexdigest()) for n, b in DATA.items())
    monkeypatch.setattr(mod.model_pins, "HF_PINS", {mod.VOICE: ("rev1", files), mod.QWEN: ("rev2", files[:1])})
    mod.calls = []
    mod.really_note = mod.voice_note
    monkeypatch.setattr(mod, "voice_note", lambda: "")

    def fake_download(repo, name, revision, cache_dir, force_download=False):
        mod.calls.append((repo, name, revision, force_download))
        dest = Path(cache_dir) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(mod.serve(name, force_download))
        return str(dest)

    mod.serve = lambda name, forced: DATA[name]
    hub_lib = types.ModuleType("huggingface_hub")
    hub_lib.hf_hub_download = fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_lib)
    return mod


def test_fetches_only_the_voice_and_only_once(tool, capsys):
    assert tool.main(["--check"]) == 1 and tool.calls == []
    assert tool.main([]) == 0
    assert [c[:3] for c in tool.calls] == [(tool.VOICE, n, "rev1") for n in DATA]
    assert "press Run" in capsys.readouterr().out
    tool.calls.clear()
    assert tool.main([]) == 0 and tool.main(["--check"]) == 0
    assert tool.calls == []


def test_ready_is_only_said_when_this_python_can_speak(tool, monkeypatch, capsys):
    from importlib import util

    monkeypatch.setattr(tool, "voice_note", tool.really_note)
    monkeypatch.setattr(util, "find_spec", lambda name, *_a: None)
    assert tool.main([]) == 1 and tool.calls
    said = capsys.readouterr().out
    assert "kokoro-onnx" in said and "press Run" not in said
    monkeypatch.setattr(util, "find_spec", lambda name, *_a: object())
    assert tool.main([]) == 0 and "press Run" in capsys.readouterr().out


def test_a_python_without_the_download_library_is_told_so(tool, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(SystemExit, match="pip install huggingface-hub"):
        tool.main([])


def test_qwen_is_opt_in(tool):
    tool.main(["--qwen"])
    assert {c[0] for c in tool.calls} == {tool.VOICE, tool.QWEN}


def test_a_damaged_file_is_fetched_again_and_a_wrong_one_refused(tool):
    tool.serve = lambda name, forced: DATA[name] if forced else b"damaged"
    assert tool.main([]) == 0
    assert [c[3] for c in tool.calls] == [False, True, False, True]


def test_a_file_that_never_matches_is_refused(tool):
    tool.serve = lambda name, forced: b"something else"
    with pytest.raises(SystemExit, match="SHA-256"):
        tool.main([])


def test_it_ships_and_the_requirements_bring_ffmpeg_and_time_zones():
    pathspec = pytest.importorskip("pathspec")
    ignore = pathspec.PathSpec.from_lines("gitwildmatch", (REPO / ".comfyignore").read_text().splitlines())
    assert not ignore.match_file("get_models.py")
    wanted = (REPO / "requirements.txt").read_text()
    assert "\nav\n" in wanted, "reads the size of a film where there is no ffprobe"
    assert "imageio-ffmpeg" in wanted and "tzdata" in wanted and "huggingface-hub" in wanted


def test_a_missing_time_zone_is_said_in_the_log(caplog):
    from datetime import timezone

    from dmm import sun

    sun._zone.cache_clear()
    with caplog.at_level("WARNING"):
        assert sun._zone("Nowhere/Missing") is timezone.utc
        assert sun._zone("Nowhere/Missing") is timezone.utc
    assert caplog.text.count("shown in UTC") == 1 and "tzdata" in caplog.text


@pytest.mark.parametrize(("have", "fine"), [("5.10.4", True), ("5.11", True), ("5.10.3", False), ("4.57.1", False), ("6.0.0", False), (None, False)])
def test_qwen_says_when_the_shared_library_is_too_old(tool, monkeypatch, capsys, have, fine):
    from importlib import metadata

    def version(name):
        if have is None:
            raise metadata.PackageNotFoundError(name)
        return have
    monkeypatch.setattr(metadata, "version", version)
    assert tool.main([]) == 0 and "transformers" not in capsys.readouterr().out         # the voice does not use it
    assert tool.main(["--qwen"]) == 0
    assert ('-m pip install "transformers>=5.10.4,<6.0"' in capsys.readouterr().out) is not fine


def test_installing_the_pack_leaves_a_shared_library_alone():
    assert "transformers" not in (REPO / "requirements.txt").read_text()
