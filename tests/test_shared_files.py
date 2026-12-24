"""Files that several threads and programs share on Windows: the graphics card lock and the kept map tiles."""
from __future__ import annotations

import json
import os
import threading
import time

import pytest

from dmm import maptiles, net, roofs
from dmm._shared import gpu_residency as lock

windows_only = pytest.mark.skipif(os.name != "nt", reason="only Windows keeps an open file from being deleted")


def test_two_reports_at_once_never_share_a_clip(state_dir):
    """Two places in one workflow, or two programs: the second overwrote the pictures of the first."""
    from dmm._video import render

    one, two, loose = ({"shot_id": "s01", "still_path": f"{home}s01.jpg"} for home in ("runs/20261224-120000-oslo/stills/", "runs/20261224-120000-rome/stills/", "stills/"))
    places = {render._clip_path(0, shot, "16gb") for shot in (one, two, loose)}
    assert len(places) == 3 and all(place.parent.is_dir() for place in places)


# ---------------- the lock ----------------
@windows_only
def test_a_release_waits_for_a_program_that_reads_the_lock(tmp_path):
    held = lock.acquire(timeout_s=0, lockdir=tmp_path / "lock")
    reader = open(tmp_path / "lock" / "owner", encoding="utf-8")       # noqa: SIM115 -- closed by the timer
    threading.Timer(0.3, reader.close).start()
    held.release()
    assert not lock.is_held(tmp_path / "lock")
    lock.acquire(timeout_s=0, lockdir=tmp_path / "lock").release()


@windows_only
def test_a_lock_that_could_not_be_deleted_is_taken_over_by_its_own_process(tmp_path, monkeypatch):
    monkeypatch.setattr(lock, "_RELEASE_TRIES_S", 0.1)
    held = lock.acquire(timeout_s=0, lockdir=tmp_path / "lock")
    with open(tmp_path / "lock" / "owner", encoding="utf-8"):
        held.release()
        assert lock.is_held(tmp_path / "lock")
        with pytest.raises(lock.LeaseTimeout):                         # still locked: a clear error, no endless loop
            lock.acquire(timeout_s=0.2, poll_s=0.02, lockdir=tmp_path / "lock")
    lock.acquire(timeout_s=0, lockdir=tmp_path / "lock").release()
    assert not lock.is_held(tmp_path / "lock") and not lock._LEFT_BEHIND


def test_a_release_never_deletes_the_lock_of_the_next_owner(tmp_path, monkeypatch):
    held, taken = lock.acquire(timeout_s=0, lockdir=tmp_path / "lock"), []
    delete = lock.shutil.rmtree

    def slow(path, **kwargs):                    # the next one is quicker than the clean-up
        taken.append(lock.acquire(timeout_s=0, lockdir=tmp_path / "lock"))
        delete(path, **kwargs)

    monkeypatch.setattr(lock.shutil, "rmtree", slow)
    held.release()
    monkeypatch.setattr(lock.shutil, "rmtree", delete)
    assert lock.read_owner(tmp_path / "lock") == (os.getpid(), taken[0].token) and len(taken) == 1
    taken[0].release()
    assert not list(tmp_path.iterdir())


def test_a_lock_in_use_is_never_taken_over(tmp_path):
    held = lock.acquire(timeout_s=0, lockdir=tmp_path / "lock")
    with pytest.raises(lock.LeaseTimeout):
        lock.acquire(timeout_s=0.1, poll_s=0.02, lockdir=tmp_path / "lock")
    assert lock.read_owner(tmp_path / "lock") == (os.getpid(), held.token)
    held.release()


# ---------------- the kept tiles ----------------
URL = "https://tiles.openfreemap.org/planet/1/2/3.pbf"


def _answers(monkeypatch, *bodies):
    """Every request takes the next body; returns the list of requests made."""
    asked, left = [], list(bodies)

    def fetch(url, **_k):
        asked.append(url)
        body = left.pop(0)
        if isinstance(body, Exception):
            raise body
        return type("Answer", (), {"body": body})()

    monkeypatch.setattr(net, "fetch", fetch)
    return asked


def test_a_tile_can_be_read_while_another_thread_saves_it(state_dir, monkeypatch):
    monkeypatch.setattr(net, "fetch", lambda *_a, **_k: type("Answer", (), {"body": b"x" * 60000})())
    stop, problems = time.monotonic() + 1.5, []

    def save():
        while time.monotonic() < stop:
            maptiles._cached(URL, maptiles.TILE_HOSTS, -1)              # never young enough, so always saved again

    def read():
        try:
            while time.monotonic() < stop:
                assert len(maptiles._cached(URL, maptiles.TILE_HOSTS, 1e9)) == 60000
        except Exception as exc:  # noqa: BLE001 -- told by the test below
            problems.append(repr(exc))

    save_one = threading.Thread(target=save)
    readers = [threading.Thread(target=read) for _ in range(2)]
    for t in (save_one, *readers):
        t.start()
    for t in (save_one, *readers):
        t.join()
    assert problems == []


def test_a_kept_tile_that_stays_locked_is_asked_for_again(state_dir, monkeypatch):
    asked = _answers(monkeypatch, b"one", b"two")
    assert maptiles._cached(URL, maptiles.TILE_HOSTS, 1e9) == b"one"
    monkeypatch.setattr(maptiles, "_kept", lambda *_a: None)
    assert maptiles._cached(URL, maptiles.TILE_HOSTS, 1e9) == b"two" and len(asked) == 2


def test_an_old_tile_is_better_than_none(state_dir, monkeypatch):
    _answers(monkeypatch, b"one", net.FetchError("offline"))
    maptiles._cached(URL, maptiles.TILE_HOSTS, 1e9)
    assert maptiles._cached(URL, maptiles.TILE_HOSTS, -1) == b"one"


# ---------------- the roofs ----------------
HOUSE = {"center": {"lat": 50.0, "lon": 5.0}, "tags": {"roof:shape": "gabled"}}
LATE = json.dumps({"elements": [], "remark": "runtime error: Query timed out in \"query\" at line 1 after 10 seconds."}).encode()
FULL = json.dumps({"elements": [HOUSE]}).encode()
EMPTY = json.dumps({"elements": []}).encode()


def test_a_roof_query_that_ran_out_of_time_is_not_kept(state_dir, monkeypatch):
    asked = _answers(monkeypatch, LATE, b"<html>busy</html>", FULL)
    assert roofs.fetch(50.0, 5.0, 300.0) == [] and len(asked) == 2       # both servers were asked
    assert roofs.fetch(50.0, 5.0, 300.0, ask=False) == []                # a helper sees the same as the main process
    assert roofs.fetch(50.0, 5.0, 300.0) == [{"lat": 50.0, "lon": 5.0, "tags": HOUSE["tags"]}] and len(asked) == 3
    assert len(roofs.fetch(50.0, 5.0, 300.0)) == 1 and len(asked) == 3   # a whole answer is kept


def test_a_place_without_known_roofs_is_asked_about_once(state_dir, monkeypatch):
    asked = _answers(monkeypatch, EMPTY)
    assert roofs.fetch(50.0, 5.0, 300.0) == roofs.fetch(50.0, 5.0, 300.0) == [] and len(asked) == 1


def test_a_bad_answer_kept_by_an_earlier_version_is_asked_for_again(state_dir, monkeypatch):
    asked = _answers(monkeypatch, LATE, FULL)
    whole, roofs._whole = roofs._whole, lambda _body: True
    try:
        assert roofs.fetch(50.0, 5.0, 300.0) == []
    finally:
        roofs._whole = whole
    assert len(roofs.fetch(50.0, 5.0, 300.0)) == 1 and len(asked) == 2
