"""Sprint 2 acceptance: cameras first, honest fallback, allowlists hold."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from dmm import camera_health, geo, net, paths
from dmm.contracts import MOVE_MODEL, MOVE_ZOOM, SATELLITE_LABEL, SRC_CAMERA, SRC_SATELLITE, SRC_SYNTHETIC, SYNTHETIC_LABEL
from dmm.providers.cameras import CAMERA_PROVIDERS, Camera


def _bundle(place: str, weather: dict | None = None) -> dict:
    loc = geo.locate(place, allow_online=False)
    lanes = {}
    if weather is not None:
        lanes["weather"] = {"lane": "weather", "status": "live", "source": "test", "fetched_at": 0,
                            "observed_at": None, "data": weather, "error": ""}
    return {"run_id": "", "location": loc, "lanes": lanes, "credits": [], "created_at": 0}


def _jpeg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _busy_image(seed: int = 1, w: int = 640, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.linspace(40, 200, w)[None, :, None].repeat(h, 0).repeat(3, 2)
    return np.clip(base + rng.normal(0, 30, (h, w, 3)), 0, 255)


# ---------------- health checks ----------------
def test_health_accepts_a_normal_frame(state_dir):
    h = camera_health.check_frame(_jpeg(_busy_image()), observed_at=1000.0, now=1060.0, camera_key="t_ok")
    assert h.ok, h.reason


def test_health_rejects_black_frame(state_dir):
    h = camera_health.check_frame(_jpeg(np.zeros((360, 640, 3))), None, 0.0)
    assert not h.ok and "dark" in h.reason


def test_health_rejects_placeholder_card(state_dir):
    card = np.full((360, 640, 3), 128.0)
    card[150:200, 200:440] = 250  # a "camera unavailable" text block
    h = camera_health.check_frame(_jpeg(card), None, 0.0)
    assert not h.ok and "placeholder" in h.reason


def test_health_rejects_old_frame(state_dir):
    h = camera_health.check_frame(_jpeg(_busy_image()), observed_at=0.0, now=3 * 3600.0)
    assert not h.ok and "minutes old" in h.reason


def test_health_rejects_frozen_camera(state_dir):
    img = _jpeg(_busy_image(7))
    assert camera_health.check_frame(img, None, 1000.0, camera_key="cam_frozen").ok
    # Same picture 20 minutes later: frozen.
    h = camera_health.check_frame(img, None, 1000.0 + 20 * 60, camera_key="cam_frozen")
    assert not h.ok and "frozen" in h.reason
    # A different picture is fine.
    assert camera_health.check_frame(_jpeg(_busy_image(8)), None, 1000.0 + 21 * 60, camera_key="cam_frozen2").ok


def test_health_rejects_garbage_bytes(state_dir):
    h = camera_health.check_frame(b"<html>not an image</html>", None, 0.0)
    assert not h.ok and "readable" in h.reason


# ---------------- allowlists ----------------
def test_every_camera_adapter_declares_safe_prefixes():
    for prov in CAMERA_PROVIDERS.values():
        assert prov.hosts and prov.image_prefixes
        for prefix in prov.image_prefixes:
            assert prefix.startswith("https://") and prefix.split("/")[2] in prov.hosts


@pytest.mark.parametrize("bad_url", [
    "https://evil.example.com/cam.jpg",
    "http://cwwp2.dot.ca.gov/data/x.jpg",
    "https://s3-eu-west-1.amazonaws.com/some-other-bucket/x.jpg",
    "https://169.254.169.254/latest/meta-data",
])
def test_camera_cannot_fetch_outside_its_allowlist(bad_url, state_dir):
    prov = CAMERA_PROVIDERS["tfl_jamcams"] if "amazonaws" in bad_url else CAMERA_PROVIDERS["caltrans"]
    cam = Camera(provider=prov.id, id="x", name="x", lat=0, lon=0, image_url=bad_url)
    with pytest.raises(net.HostNotAllowed):
        prov.fetch_frame(cam)


def test_camera_from_another_provider_is_refused(state_dir):
    from dmm.providers.cameras import CameraNotFound

    cam = Camera(provider="caltrans", id="x", name="x", lat=0, lon=0,
                 image_url="https://weathercam.digitraffic.fi/C0150301.jpg")
    with pytest.raises(CameraNotFound):
        CAMERA_PROVIDERS["digitraffic"].fetch_frame(cam)


def test_scene_node_takes_no_url_or_folder_input():
    from dmm.nodes.locate_gather import DMMGather, DMMLocate, DMMSceneSource

    for node in (DMMLocate, DMMGather, DMMSceneSource):
        for name in node.INPUT_TYPES()["required"]:
            assert not any(word in name.lower() for word in ("url", "path", "dir", "folder", "file"))


# ---------------- fallback ----------------
def test_network_blocked_every_shot_is_synthetic_and_labelled(tmp_path, state_dir, monkeypatch):
    import socket

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: (_ for _ in ()).throw(OSError("blocked")))
    net.set_replay(tmp_path / "empty", "replay")  # every fetch fails
    try:
        from dmm.scene import choose_scenes

        shots, credits, notes = choose_scenes(_bundle("London, GB", {"condition": "light rain", "is_day": True,
                                                                     "cloud_pct": 90}), n_shots=4)
    finally:
        net.set_replay(None)
    assert [s["source_kind"] for s in shots] == [SRC_SYNTHETIC] * 4
    assert all(s["label"] == SYNTHETIC_LABEL for s in shots)
    assert {s["motion"] for s in shots} == {MOVE_ZOOM}  # no map: nothing for the video model to hold on to
    assert credits == [] and notes
    for s in shots:
        img = Image.open(paths.from_rel(s["still_path"]))
        assert img.size == (1664, 960)


def test_validate_shots_refuses_unlabelled_synthetic():
    from dmm.scene import validate_shots

    shot = {"shot_id": "s01", "role": "street", "source_kind": SRC_SYNTHETIC, "still_path": "x.jpg",
            "label": "", "camera": {}, "prompt": "", "frames": 97}
    with pytest.raises(ValueError, match="not labelled"):
        validate_shots([shot])
    shot.update(source_kind=SRC_CAMERA, label="Live camera still, motion generated: x")
    with pytest.raises(ValueError, match="claims a camera"):
        validate_shots([shot])


# ---------------- recorded cameras ----------------
@pytest.mark.parametrize("place,provider", [
    ("Helsinki, FI", "digitraffic"), ("London, GB", "tfl_jamcams"),
    ("Singapore", "data_gov_sg"), ("Los Angeles, US", "caltrans"),
])
def test_nearest_live_camera_is_used(place, provider, replay_cams):
    from dmm.scene import choose_scenes

    shots, credits, _notes = choose_scenes(_bundle(place, {"condition": "overcast", "is_day": True}))
    cams = [s for s in shots if s["source_kind"] == SRC_CAMERA]
    assert cams, [s["label"] for s in shots]
    assert all(s["camera"]["provider"] == provider for s in cams)
    assert {s["motion"] for s in cams} == {MOVE_MODEL}
    assert not any("people" in s["prompt"] for s in cams)  # it drew walkers on a motorway
    oncoming = "right" if provider in ("tfl_jamcams", "data_gov_sg") else "left"
    assert all("On the %s road, cars approach" % oncoming in s["prompt"] for s in cams)
    assert all(s["label"].startswith("Live camera still, motion generated:") for s in cams)
    assert CAMERA_PROVIDERS[provider].credit in credits
    distances = [s["camera"]["distance_km"] for s in cams]
    assert distances == sorted(distances)


def test_no_camera_place_gets_satellite_wide_and_labelled_synthetic(replay_cams):
    from dmm.scene import choose_scenes

    shots, credits, notes = choose_scenes(_bundle("Nairobi, KE", {"condition": "clear sky", "is_day": True}))
    kinds = {s["role"]: s["source_kind"] for s in shots}
    assert kinds["wide"] == SRC_SATELLITE and kinds["street"] == SRC_SYNTHETIC
    wide = next(s for s in shots if s["role"] == "wide")
    assert wide["label"].startswith(SATELLITE_LABEL)
    assert wide["motion"] == MOVE_ZOOM                 # the video model must not redraw what the satellite saw
    assert any("GIBS" in c for c in credits)
    assert any("no public camera" in n for n in notes)


def test_scene_node_records_and_adds_credits(replay_cams):
    from dmm import record
    from dmm.nodes.locate_gather import DMMSceneSource

    b = _bundle("London, GB", {"condition": "overcast", "is_day": True})
    b["run_id"] = record.new_run_id("London")
    shots, out, summary = DMMSceneSource().run(b, 3, True, True, 0)
    assert "Powered by TfL Open Data" in out["credits"] and b["credits"] == []
    saved = record.read_stage(b["run_id"], "scenes")
    assert len(saved["shots"]) == 3 and "camera" in summary
