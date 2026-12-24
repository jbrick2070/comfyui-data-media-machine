"""What works on the author's computer and could fail on another: names with spaces, a poorer ffmpeg."""
from __future__ import annotations

import sys

import pytest

from dmm import paths
from dmm._shared import ffmpeg, proc


@pytest.mark.parametrize(("said", "kept"), [
    ("no C:\\Users\\Jane Doe\\Documents\\ComfyUI\\models\\voice.bin", "no <path>/voice.bin"),
    ("no C:/Users/Jane Doe/x.bin and D:\\a\\b.txt", "no <path>/x.bin and <path>/b.txt"),
    ("no 'C:\\\\Users\\\\Jane Doe\\\\a.txt'", "no '<path>/a.txt'"),
    ("no /Users/Jane Doe/ComfyUI/models/voice.bin", "no <path>/voice.bin"),
    ("no \\\\storage\\Users\\Jane Doe\\hf\\hub\\voice.bin", "no <path>/voice.bin"),
    ("no '\\\\\\\\storage\\\\Users\\\\Jane Doe\\\\hf\\\\hub\\\\a.txt'", "no '<path>/a.txt'"),
    ("no \\\\storage\\jane\\voice.bin", "no <path>/voice.bin"),
    ("nothing to hide", "nothing to hide"),
])
def test_a_name_with_a_space_stays_out_of_the_messages(monkeypatch, said, kept):
    monkeypatch.setattr(paths, "_known_folders", lambda: ["C:\\Users\\Jane Doe\\Documents\\ComfyUI", "C:\\Users\\Jane Doe", "/Users/Jane Doe",
                                                         "\\\\storage\\Users\\Jane Doe\\hf\\hub"])
    assert paths.redact(said) == kept


def test_the_folder_of_the_user_is_known(monkeypatch):
    for name in ("USERPROFILE", "HOME"):
        monkeypatch.setenv(name, "/home/Jane Doe")
    assert "/home/Jane Doe" in paths._known_folders()


def test_the_folder_of_the_models_is_known(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "Jane Doe" / "hub"))
    assert {str(tmp_path / "Jane Doe"), str(tmp_path / "Jane Doe" / "hub")} <= set(paths._known_folders())


@pytest.fixture
def two_ffmpegs(monkeypatch):
    """One on PATH whose encoders a test chooses, and the one that comes with the pack."""
    said = {}
    monkeypatch.delenv("OTR_FFMPEG", raising=False)
    monkeypatch.setattr(ffmpeg, "_H264_CACHE", {})
    monkeypatch.setattr(ffmpeg, "_usable", lambda raw: {"ffmpeg": "/usr/bin/ffmpeg", "/my/ffmpeg": "/my/ffmpeg"}.get(raw))
    monkeypatch.setattr(ffmpeg, "_WINDOWS_INSTALL_CANDIDATES", ())
    monkeypatch.setattr(ffmpeg, "_MACOS_INSTALL_CANDIDATES", ())
    monkeypatch.setattr(ffmpeg, "_imageio_ffmpeg", lambda: said.get("bundled", "/wheel/ffmpeg"))
    monkeypatch.setattr(proc, "run", lambda *_a, **_k: type("Done", (), {"returncode": said.get("code", 0), "stdout": said["encoders"]})())
    return said


def test_an_ffmpeg_that_cannot_write_the_films_gives_way(two_ffmpegs, monkeypatch):
    two_ffmpegs["encoders"] = " V....D libopenh264  OpenH264\n"
    assert ffmpeg.resolve_ffmpeg() == "/wheel/ffmpeg"
    monkeypatch.setenv("OTR_FFMPEG", "/my/ffmpeg")
    assert ffmpeg.resolve_ffmpeg() == "/my/ffmpeg", "a choice of the user stays"
    monkeypatch.delenv("OTR_FFMPEG")
    two_ffmpegs["bundled"] = None
    assert ffmpeg.resolve_ffmpeg() == "/usr/bin/ffmpeg", "better than none"


def test_an_installed_ffmpeg_comes_first_when_it_can(two_ffmpegs):
    two_ffmpegs["encoders"] = " V....D libx264  H.264\n"
    assert ffmpeg.resolve_ffmpeg() == "/usr/bin/ffmpeg"


@pytest.mark.parametrize(("trouble", "taken"), [
    (None, "/wheel/ffmpeg"),                                            # it starts and stops with an error
    (OSError("not a program"), "/wheel/ffmpeg"),
    (proc.TimeoutExpired("ffmpeg", 30), "/usr/bin/ffmpeg"),             # slow, not broken
])
def test_an_ffmpeg_that_does_not_run_gives_way(two_ffmpegs, monkeypatch, trouble, taken):
    def run(*_a, **_k):
        if trouble:
            raise trouble
        return type("Done", (), {"returncode": 127, "stdout": ""})()

    monkeypatch.setattr(proc, "run", run)
    assert ffmpeg.resolve_ffmpeg() == taken


def test_the_ffmpeg_of_this_computer_can_write_the_films():
    found = ffmpeg.resolve_ffmpeg()
    if not found:
        pytest.skip("no ffmpeg here")
    assert ffmpeg._writes_h264(found) and sys.executable
