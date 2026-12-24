"""Shared fixtures: offline network replay, a frozen clock and a temp state dir."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "net"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


@pytest.fixture(autouse=True)
def no_real_model_cache(tmp_path_factory, monkeypatch):
    """Tests never see the models this computer happens to have."""
    empty = tmp_path_factory.mktemp("empty_cache")
    for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(empty))
    from dmm import hf_cache

    monkeypatch.setattr(hf_cache, "_registry_hf_home", lambda: None)
    monkeypatch.setattr(hf_cache, "_models_beside", lambda here: str(empty / "models" / "huggingface"))


@pytest.fixture
def state_dir(tmp_path):
    from dmm import paths

    paths.set_state_dir_for_tests(tmp_path / "state")
    yield tmp_path / "state"
    paths.set_state_dir_for_tests(None)


def _replay_from(folder: Path, monkeypatch):
    import socket

    from dmm import net
    from dmm.providers import base

    def _refuse(*_a, **_k):
        raise AssertionError("a test tried to open a real network connection")

    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    with open(folder / "_recorded_at.json", encoding="utf-8") as fh:
        frozen = json.load(fh)["unix"]
    net.set_replay(folder, "replay")
    base.set_clock_for_tests(lambda: frozen)
    return frozen


@pytest.fixture
def replay(monkeypatch):
    """Answer every fetch from tests/fixtures/net; refuse real sockets; freeze
    the provider clock at the recording time."""
    from dmm import net
    from dmm.providers import base

    yield _replay_from(FIXTURES, monkeypatch)
    net.set_replay(None)
    base.set_clock_for_tests(None)


@pytest.fixture
def replay_cams(monkeypatch, state_dir):
    """Camera and satellite fixtures (tests/fixtures/cams), fresh state dir."""
    from dmm import net
    from dmm.providers import base

    yield _replay_from(REPO / "tests" / "fixtures" / "cams", monkeypatch)
    net.set_replay(None)
    base.set_clock_for_tests(None)


@pytest.fixture
def replay_cams_more(monkeypatch, state_dir):
    """Reykjavik and Austin cameras (tests/fixtures/cams_more), fresh state dir."""
    from dmm import net
    from dmm.providers import base

    yield _replay_from(REPO / "tests" / "fixtures" / "cams_more", monkeypatch)
    net.set_replay(None)
    base.set_clock_for_tests(None)


@pytest.fixture
def replay_map(monkeypatch, state_dir):
    """Map and elevation tiles for Timbuktu (tests/fixtures/map), fresh state dir."""
    from dmm import net
    from dmm.providers import base

    yield _replay_from(REPO / "tests" / "fixtures" / "map", monkeypatch)
    net.set_replay(None)
    base.set_clock_for_tests(None)
