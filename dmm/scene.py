"""Choose the picture for each shot: a live camera when one is healthy, satellite
pictures for the wide shot, otherwise a drawing made from the data: the real
streets and buildings from open map data where the map has them.

Time passes in every shot that can show it. The wide shot is a film of real
satellite pictures, and the drawn shots share the last 24 hours between them,
hour by hour. A still with a slow zoom is the last resort, with no network.

Honesty rules enforced here:
  * a shot is ``camera`` only if a real frame passed every health check;
  * every non-camera shot carries a label (SYNTHETIC_LABELS / SATELLITE_LABEL),
    and ``validate_shots`` refuses a shot list that breaks this;
  * synthetic stills are drawn, never photographic.
"""
from __future__ import annotations

import io
from datetime import datetime
from functools import partial

from . import camera_health, day, films, geo, imagine, net, paths, place_scene, synthetic_still
from .contracts import (CAMERA_LABEL, LIVE, MOVE_DRAW, MOVE_FILM, MOVE_MODEL, MOVE_ZOOM, SATELLITE_LABEL, SRC_CAMERA,
                        SRC_SATELLITE, SRC_SYNTHETIC, SYNTHETIC_LABEL, SYNTHETIC_LABELS, Bundle, Shot)
from .maptiles import MapUnavailable
from .providers import base
from .providers.cameras import (CAMERA_PROVIDERS, GIBS_CREDIT, GIBS_HOSTS, GIBS_LAYERS, cameras_near, gibs_passes,
                                gibs_urls)
from .providers.feeds import rain_falls
from .sun import _zone

ROLE_ORDER = ("street", "wide", "detail", "street", "detail", "street")
DEFAULT_FRAMES = 97
MAX_CAMERA_ATTEMPTS = 10
STILL_W, STILL_H = 1664, 960


def _local_time(loc: dict, t: float) -> datetime:
    return datetime.fromtimestamp(t, _zone(loc.get("timezone") or "UTC"))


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


def motion_prompt(role: str, weather: dict, tod: str, drives_on_left: bool = False) -> str:
    """What the video model is told about a camera still. Naming people here made it
    put walkers and cyclists on an empty motorway. Without the two directions it sent
    cars the wrong way up one, and it followed them only when told what the lights do."""
    cond = weather.get("condition") or "calm"
    wind = weather.get("wind_kmh") or 0
    frame = {"street": "A fixed public traffic camera view of a street",
             "detail": "A fixed roadside camera view", "wide": "A fixed camera overlooking the area"}[role]
    oncoming, leaving = ("right", "left") if drives_on_left else ("left", "right")
    front, back = (" with bright white headlights", " with red tail lights") if tod == "night" else ("", "")
    motion = [f"On the {oncoming} road, cars{front} approach from the distance and come closer to the camera",
              f"On the {leaving} road, cars{back} drive away into the distance"]
    if rain_falls(cond):
        motion.append("Rain falls steadily")
    if "snow" in cond:
        motion.append("Snow drifts down")
    if "fog" in cond:
        motion.append("Fog rolls slowly")
    if wind and wind > 25:
        motion.append("Trees and flags sway in a strong wind")
    return f"{frame}, {cond}, {tod}. {'. '.join(motion)}. The camera stays completely still."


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
    [(_passed, day)] = gibs_passes(loc["lon"], 1)
    for layer in GIBS_LAYERS:
        try:
            body = films.side_by_side([net.fetch(url, allowed_hosts=GIBS_HOSTS, timeout=20, max_bytes=6 * 1024 * 1024).body
                                       for url in gibs_urls(loc["lat"], loc["lon"], day, layer=layer)])
        except net.FetchError as exc:
            notes.append(f"gibs {layer.split('_')[1]}: {exc}")
            continue
        health = camera_health.check_frame(body, None, base.now())
        if health.ok:
            return camera_health.decode(body)
        notes.append(f"gibs {layer.split('_')[1]}: {health.reason}")
    return None


def _satellite_film(bundle: Bundle, notes: list[str], trail=None) -> tuple[dict, str, object] | None:
    """The wide shot as a film: 24 hours where NASA has 10-minute pictures, else
    one picture a day."""
    run_id = bundle.get("run_id", "")
    folder = paths.sub_dir("runs", run_id, "films") if run_id else paths.sub_dir("films")
    for make in (partial(films.satellite_day, trail=trail), films.satellite_days):
        try:
            return make(bundle["location"], base.now(), (STILL_W, STILL_H), folder / "satellite.mp4")
        except films.NoFilm as exc:
            notes.append(f"satellite film: {exc}")
    return None


def _share_the_day(drawn: list[Shot], job: dict) -> None:
    """Give each drawn shot its part of the day, in order."""
    for k, shot in enumerate(drawn):
        shot["drawing"] = dict(job, role=shot["role"], index=int(shot["shot_id"][1:]) - 1,
                               part=[k / len(drawn), (k + 1) / len(drawn)])
        shot["frames"] = 2 * max(50, round(day.DAY_PICTURES / len(drawn)))
        shot["motion"], shot["label"] = MOVE_DRAW, day.LABELS[job["kind"]]
        if job.get("santa"):
            from . import visitor
            whole = dict(shot["drawing"], count=int(shot["frames"]) // 2, size=[STILL_W, STILL_H])
            if visitor.over_town(whole, day.times(whole), 25 / 2):
                shot["label"] = day.SANTA_LABELS[job["kind"]]
            else:                                # no night in this part of the day
                shot["drawing"].pop("santa")


def _figure(santa: dict) -> dict:
    """What a drawing needs to know about Santa mode's traveller."""
    return {name: santa[name] for name in ("team", "look", "way")}


def choose_scenes(bundle: Bundle, n_shots: int = 3, use_cameras: bool = True, use_satellite: bool = True,
                  seed: int = 0, use_map: bool = True, ai_pictures: bool = False) -> tuple[list[Shot], list[str], list[str]]:
    """Return (shots, credits owed, notes on what was tried). With ``ai_pictures`` a shot
    without a real picture also carries a brief (:mod:`dmm.imagine`) for the render step,
    and in Santa mode there is always at least one, so that the traveller is seen up close."""
    loc = bundle["location"]
    weather = (bundle["lanes"].get("weather") or {}).get("data") or {}
    marine = (bundle["lanes"].get("marine") or {}).get("data") or {}
    local = _local_time(loc, base.now())
    tod = _time_of_day(weather, local)
    roles = [ROLE_ORDER[i % len(ROLE_ORDER)] for i in range(max(1, n_shots))]
    notes: list[str] = []
    credits: list[str] = []
    now = base.now()
    lane = bundle["lanes"].get("hours") or {}
    hours = lane.get("data") if lane.get("status") == LIVE else None
    santa, trail = bundle.get("santa"), None
    if santa:
        from . import visitor
        trail = visitor.trail(loc, santa["comes_from"])
    film = _satellite_film(bundle, notes, trail) if use_satellite and "wide" in roles else None
    satellite = film[2] if film else _satellite(bundle, notes) if use_satellite and "wide" in roles else None
    # With no satellite picture (cloud, polar night), a camera takes the wide shot too.
    wanted = sum(1 for r in roles if r != "wide" or satellite is None)
    cams = _try_cameras(bundle, wanted, notes) if use_cameras else []
    if not use_cameras:
        notes.append("cameras switched off")
    place = None
    map_tried = not use_map
    asked = len(roles)
    shots: list[Shot] = []
    for i, role in enumerate(roles):
        sid = f"s{i + 1:02d}"
        img, kind, label, cam_info, prompt = None, SRC_SYNTHETIC, SYNTHETIC_LABEL, {}, ""
        motion, drawing = MOVE_ZOOM, {}
        if role == "wide" and satellite is not None:
            img, kind, label = satellite, SRC_SATELLITE, f"{SATELLITE_LABEL}, {gibs_passes(loc['lon'], 1)[0][1]}"
            if film:
                label, motion = film[1], MOVE_FILM
            for credit in (GIBS_CREDIT, films.GEOCOLOR_CREDIT if film and "GOES" in label else GIBS_CREDIT):
                if credit not in credits:
                    credits.append(credit)
        elif cams and i < asked:
            cam, frame, prov = cams.pop(0)
            img = camera_health.decode(frame.jpeg)
            kind = SRC_CAMERA
            when = _local_time(loc, frame.observed_at).strftime("%H:%M") if frame.observed_at else "time not given"
            label = f"{CAMERA_LABEL} {cam.name}, {prov.name}, {when}"
            cam_info = {"provider": cam.provider, "id": cam.id, "name": cam.name,
                        "distance_km": cam.distance_km, "observed_at": frame.observed_at}
            prompt, motion = motion_prompt(role, weather, tod, prov.drives_on_left), MOVE_MODEL
            drawing = {"kind": "inset", "lat": loc["lat"], "lon": loc["lon"], "weather": weather, "marine": marine,
                       "setting": geo.setting_of(loc), "now": now, "seed": seed, "index": i, "timezone": loc.get("timezone") or "UTC"}
            if santa:
                drawing["santa"] = _figure(santa)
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
                img = synthetic_still.render(weather, seed=seed + i, marine=marine, setting=geo.setting_of(loc))
            kind, label, cam_info = SRC_SYNTHETIC, SYNTHETIC_LABEL, {}
        still = _save_still(img, bundle.get("run_id", ""), sid)
        # Only a camera shot goes to the video model as it is. It invents weather and subjects
        # in the others: heavy cloud over a city under a clear sky, houses on an empty sea.
        if drawing:
            drawing["still_path"] = still
        shots.append(Shot(shot_id=sid, role=role, source_kind=kind, still_path=still, label=label,
                          camera=cam_info, prompt=prompt, frames=film[0]["frames"] if motion == MOVE_FILM else DEFAULT_FRAMES,
                          motion=motion, film=film[0] if motion == MOVE_FILM else {}, drawing=drawing))
        if ai_pictures and santa and len(shots) == asked and all(s["source_kind"] != SRC_SYNTHETIC for s in shots):
            roles.append("street")
    drawn = [s for s in shots if s["source_kind"] == SRC_SYNTHETIC]
    if drawn and day.covers(hours, now - day.DAY_S, now):
        job = {"kind": "town_day" if place is not None else "sky_day", "lat": loc["lat"], "lon": loc["lon"],
               "hours": hours, "marine": marine, "setting": geo.setting_of(loc), "start": now - day.DAY_S, "end": now, "seed": seed}
        _share_the_day(drawn, dict(job, santa=_figure(santa)) if santa else job)
    if ai_pictures:
        for shot in drawn:
            shot["ai"] = imagine.brief(bundle, place, now)
        if drawn:
            notes.append("made by AI in the render step: " + ", ".join(s["shot_id"] for s in drawn))
    validate_shots(shots)
    return shots, credits, notes


def validate_shots(shots: list[Shot]) -> None:
    """Refuse any shot list where a non-camera shot lacks its label, or a
    camera shot lacks its camera record."""
    for s in shots:
        if s["source_kind"] == SRC_SYNTHETIC and s["label"] not in SYNTHETIC_LABELS:
            raise ValueError(f"shot {s['shot_id']} is synthetic but not labelled as such")
        if s["source_kind"] == SRC_SATELLITE and not s["label"].startswith(SATELLITE_LABEL):
            raise ValueError(f"shot {s['shot_id']} is satellite but not labelled as such")
        if s["source_kind"] == SRC_CAMERA and not (s["camera"] and s["label"].startswith(CAMERA_LABEL)):
            raise ValueError(f"shot {s['shot_id']} claims a camera without one")


def jpeg_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()
