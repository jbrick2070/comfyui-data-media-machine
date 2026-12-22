"""Choose the picture for each shot: a live camera when one is healthy, a
satellite tile for the wide shot, otherwise a still drawn from the data: the
real streets and buildings from open map data where the map has them.

Honesty rules enforced here:
  * a shot is ``camera`` only if a real frame passed every health check;
  * every non-camera shot carries a label (SYNTHETIC_LABEL / SATELLITE_LABEL),
    and ``validate_shots`` refuses a shot list that breaks this;
  * synthetic stills are drawn, never photographic.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone

from . import camera_health, net, paths, place_scene, synthetic_still
from .contracts import (CAMERA_LABEL, SATELLITE_LABEL, SRC_CAMERA, SRC_SATELLITE, SRC_SYNTHETIC, SYNTHETIC_LABEL,
                        Bundle, Shot)
from .maptiles import MapUnavailable
from .providers import base
from .providers.cameras import (CAMERA_PROVIDERS, GIBS_CREDIT, GIBS_HOSTS, GIBS_LAYERS, cameras_near, gibs_day,
                                gibs_url)

ROLE_ORDER = ("street", "wide", "detail", "street", "detail", "street")
DEFAULT_FRAMES = 97
MAX_CAMERA_ATTEMPTS = 10
STILL_W, STILL_H = 1664, 960


def _local_time(loc: dict, t: float) -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.fromtimestamp(t, ZoneInfo(loc.get("timezone") or "UTC"))
    except Exception:
        return datetime.fromtimestamp(t, timezone.utc)


def _time_of_day(weather: dict, local: datetime) -> str:
    if weather.get("is_day") is False:
        return "night"
    h = local.hour
    return "early morning" if h < 9 else "midday" if h < 15 else "late afternoon" if h < 18 else "evening"


def _fit(img, w: int = STILL_W, h: int = STILL_H):
    """Centre-crop to the render aspect and resize."""
    from PIL import Image

    target = w / h
    if img.width / img.height > target:
        nw = int(img.height * target)
        x = (img.width - nw) // 2
        img = img.crop((x, 0, x + nw, img.height))
    else:
        nh = int(img.width / target)
        y = (img.height - nh) // 2
        img = img.crop((0, y, img.width, y + nh))
    return img.resize((w, h), Image.LANCZOS)


def _save_still(img, run_id: str, shot_id: str) -> str:
    folder = paths.sub_dir("runs", run_id, "stills") if run_id else paths.sub_dir("stills")
    path = folder / f"{shot_id}.jpg"
    _fit(img).save(path, "JPEG", quality=92)
    return paths.to_rel(path)


def motion_prompt(role: str, kind: str, weather: dict, tod: str, mapped: bool = False) -> str:
    cond = weather.get("condition") or "calm"
    wind = weather.get("wind_kmh") or 0
    motion = []
    if kind == SRC_CAMERA:
        frame = {"street": "A fixed public traffic camera view of a street",
                 "detail": "A fixed roadside camera view", "wide": "A fixed camera overlooking the area"}[role]
        motion.append("traffic and people move naturally")
    elif kind == SRC_SATELLITE:
        frame = "A slow, steady push-in over a satellite view of the region from high above"
        motion.append("clouds drift slowly")
    elif mapped:
        frame = "A clean vector illustration of a city seen from above, buildings and roads fixed in place"
        motion.append("clouds drift slowly while every building keeps its exact shape")
    else:
        frame = "An illustrated, painterly scene of the place drawn from weather data, not a real camera"
        motion.append("soft ambient motion")
    if any(w in cond for w in ("rain", "drizzle", "shower")):
        motion.append("rain falls steadily")
    if "snow" in cond:
        motion.append("snow drifts down")
    if "fog" in cond:
        motion.append("fog rolls slowly")
    if wind and wind > 25:
        motion.append("trees and flags sway in a strong wind")
    still = "The camera stays completely still." if kind == SRC_CAMERA else ""
    return f"{frame}, {cond}, {tod}. {', '.join(motion).capitalize()}. {still}".strip()


def _spread(cams: list, step_km: float = 3.0) -> list:
    """Nearest first, but each further view from the same pole counts as
    ``step_km`` more, so that shots show different spots when there are any."""
    seen: dict[tuple, int] = {}
    ranked = []
    for cam in cams:
        spot = (cam.provider, round(cam.lat, 4), round(cam.lon, 4))
        ranked.append((cam.distance_km + step_km * seen.get(spot, 0), cam))
        seen[spot] = seen.get(spot, 0) + 1
    return [cam for _, cam in sorted(ranked, key=lambda r: r[0])]


def _try_cameras(bundle: Bundle, wanted: int, notes: list[str]) -> list[tuple]:
    loc = bundle["location"]
    cams, errors = cameras_near(loc["lat"], loc["lon"], loc["radius_km"])
    notes.extend(errors)
    if not cams:
        notes.append("no public camera within the search radius")
        return []
    picked, tried = [], 0
    for cam in _spread(cams):
        if len(picked) >= wanted or tried >= MAX_CAMERA_ATTEMPTS:
            break
        tried += 1
        prov = CAMERA_PROVIDERS[cam.provider]
        try:
            frame = prov.fetch_frame(cam)
        except Exception as exc:
            notes.append(f"{cam.provider}/{cam.id}: {paths.redact(str(exc))}")
            continue
        health = camera_health.check_frame(frame.jpeg, frame.observed_at, base.now(), f"{cam.provider}_{cam.id}")
        if not health.ok:
            notes.append(f"{cam.provider}/{cam.id}: {health.reason}")
            continue
        picked.append((cam, frame, prov))
    return picked


def _satellite(bundle: Bundle, notes: list[str]):
    loc = bundle["location"]
    for layer in GIBS_LAYERS:
        url = gibs_url(loc["lat"], loc["lon"], gibs_day(), layer=layer)
        try:
            body = net.fetch(url, allowed_hosts=GIBS_HOSTS, timeout=20, max_bytes=6 * 1024 * 1024).body
        except net.FetchError as exc:
            notes.append(f"gibs {layer.split('_')[1]}: {exc}")
            continue
        health = camera_health.check_frame(body, None, base.now())
        if health.ok:
            return camera_health.decode(body)
        notes.append(f"gibs {layer.split('_')[1]}: {health.reason}")
    return None


def choose_scenes(bundle: Bundle, n_shots: int = 3, use_cameras: bool = True, use_satellite: bool = True,
                  seed: int = 0, use_map: bool = True) -> tuple[list[Shot], list[str], list[str]]:
    """Return (shots, credits owed, notes on what was tried)."""
    loc = bundle["location"]
    weather = (bundle["lanes"].get("weather") or {}).get("data") or {}
    marine = (bundle["lanes"].get("marine") or {}).get("data") or {}
    local = _local_time(loc, base.now())
    tod = _time_of_day(weather, local)
    roles = [ROLE_ORDER[i % len(ROLE_ORDER)] for i in range(max(1, n_shots))]
    notes: list[str] = []
    credits: list[str] = []
    satellite = _satellite(bundle, notes) if use_satellite and "wide" in roles else None
    # With no satellite picture (cloud, polar night), a camera takes the wide shot too.
    wanted = sum(1 for r in roles if r != "wide" or satellite is None)
    cams = _try_cameras(bundle, wanted, notes) if use_cameras else []
    if not use_cameras:
        notes.append("cameras switched off")
    place = None
    map_tried = not use_map
    shots: list[Shot] = []
    for i, role in enumerate(roles):
        sid = f"s{i + 1:02d}"
        img, kind, label, cam_info = None, SRC_SYNTHETIC, SYNTHETIC_LABEL, {}
        if role == "wide" and satellite is not None:
            img, kind, label = satellite, SRC_SATELLITE, f"{SATELLITE_LABEL}, {gibs_day()}"
            if GIBS_CREDIT not in credits:
                credits.append(GIBS_CREDIT)
        elif cams:
            cam, frame, prov = cams.pop(0)
            img = camera_health.decode(frame.jpeg)
            kind = SRC_CAMERA
            when = _local_time(loc, frame.observed_at).strftime("%H:%M") if frame.observed_at else "time not given"
            label = f"{CAMERA_LABEL} {cam.name}, {prov.name}, {when}"
            cam_info = {"provider": cam.provider, "id": cam.id, "name": cam.name,
                        "distance_km": cam.distance_km, "observed_at": frame.observed_at}
            credit = prov.credit_on(_local_time(loc, base.now()).strftime("%Y-%m-%d"))
            if credit and credit not in credits:
                credits.append(credit)
        if img is None and not map_tried:
            map_tried = True
            try:
                place = place_scene.load(loc["lat"], loc["lon"])
                credits += [c for c in place.credits if c not in credits]
            except MapUnavailable as exc:
                notes.append(f"map: {paths.redact(str(exc))}")
        mapped = img is None and place is not None
        if img is None:
            if mapped:
                img = place_scene.draw(place, place_scene.view_for(place, role, i), weather, base.now(), seed=seed + i)
            else:
                img = synthetic_still.render(weather, seed=seed + i, marine=marine)
            kind, label, cam_info = SRC_SYNTHETIC, SYNTHETIC_LABEL, {}
        still = _save_still(img, bundle.get("run_id", ""), sid)
        shots.append(Shot(shot_id=sid, role=role, source_kind=kind, still_path=still, label=label,
                          camera=cam_info, prompt=motion_prompt(role, kind, weather, tod, mapped), frames=DEFAULT_FRAMES))
    validate_shots(shots)
    return shots, credits, notes


def validate_shots(shots: list[Shot]) -> None:
    """Refuse any shot list where a non-camera shot lacks its label, or a
    camera shot lacks its camera record."""
    for s in shots:
        if s["source_kind"] == SRC_SYNTHETIC and s["label"] != SYNTHETIC_LABEL:
            raise ValueError(f"shot {s['shot_id']} is synthetic but not labelled as such")
        if s["source_kind"] == SRC_SATELLITE and not s["label"].startswith(SATELLITE_LABEL):
            raise ValueError(f"shot {s['shot_id']} is satellite but not labelled as such")
        if s["source_kind"] == SRC_CAMERA and not (s["camera"] and s["label"].startswith(CAMERA_LABEL)):
            raise ValueError(f"shot {s['shot_id']} claims a camera without one")


def jpeg_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()
