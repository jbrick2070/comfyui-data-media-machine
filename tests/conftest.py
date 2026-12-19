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


@pytest.fixture
def state_dir(tmp_path):
    from dmm import paths

    paths.set_state_dir_for_tests(tmp_path / "state")
    yield tmp_path / "state"
    paths.set_state_dir_for_tests(None)


@pytest.fixture
def replay(monkeypatch):
    """Answer every fetch from tests/fixtures/net; refuse real sockets; freeze
    the provider clock at the recording time."""
    import socket

    from dmm import net
    from dmm.providers import base

    def _refuse(*_a, **_k):
        raise AssertionError("a test tried to open a real network connection")

    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket.socket, "connect", _refuse)
    with open(FIXTURES / "_recorded_at.json", encoding="utf-8") as fh:
        frozen = json.load(fh)["unix"]
    net.set_replay(FIXTURES, "replay")
    base.set_clock_for_tests(lambda: frozen)
    yield frozen
    net.set_replay(None)
    base.set_clock_for_tests(None)
