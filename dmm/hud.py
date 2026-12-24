"""On-screen overlay burned into every clip before the final mux.

Always drawn: the shot's label (live camera name, satellite, or the
synthetic-scene notice). Drawn when a Bundle is given: a top line with the
place, local time and temperature, a data strip, and the credits on the last
clip. The label is part of assembly, not an option, so a synthetic shot can
never reach the output without it.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import paths, sun
from .contracts import SRC_CAMERA, Clip

STYLES = ("minimal", "terminal")


def _font(size: int):
    """Noto Sans (bundled, SIL Open Font License): place names need its
    accented, Greek and Cyrillic letters, which Pillow's own font lacks."""
    from pathlib import Path

    from PIL import ImageFont

    try:
        return ImageFont.truetype(str(Path(__file__).with_name("data") / "NotoSans-Medium.ttf"), size)
    except (OSError, ImportError):    # Pillow built without FreeType
        pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow: fixed bitmap font
        return ImageFont.load_default()


def _units(country: str) -> tuple[str, str]:
    from .distill import _units as distill_units

    return distill_units(country)


def _lines_at(bundle: dict, t: float, clock: str) -> tuple[str, str]:
    """The top line and data strip for a moment inside a film. A picture that
    stands for a whole day gets its date only."""
    if clock == "day":
        when = datetime.fromtimestamp(t, timezone.utc)
        return f"{bundle['location']['name']}  |  {when:%a %d %b}", ""
    from . import day

    hours = ((bundle.get("lanes") or {}).get("hours") or {}).get("data")
    known = day.covers(hours, t, t)
    lanes = {"weather": {"status": "live", "data": day.weather_at(hours, t)}} if known else {}
    top, strip = data_lines({"location": bundle["location"], "lanes": lanes}, t)
    ahead = known and t > (bundle.get("created_at") or t) + 3600
    return top, "FORECAST   " + strip if ahead else strip


def data_lines(bundle: dict, now: float) -> tuple[str, str]:
    loc = bundle["location"]
    unit_t, unit_v = _units(loc.get("country", ""))
    local = datetime.fromtimestamp(now, timezone.utc).astimezone(sun._zone(loc.get("timezone", "UTC")))
    lanes = bundle.get("lanes", {})

    def data(name):
        lane = lanes.get(name) or {}
        return lane.get("data") or {} if lane.get("status") in ("live", "stale") else {}

    w, a, f = data("weather"), data("air"), data("flights")
    top = [loc["name"], local.strftime("%a %d %b %H:%M")]
    if w.get("temp_c") is not None:
        t = w["temp_c"] * 9 / 5 + 32 if unit_t == "F" else w["temp_c"]
        top.append(f"{round(t)}°{unit_t}")
    strip = []
    if w.get("condition") and w["condition"] != "no weather reported":
        strip.append(w["condition"].upper())
    if w.get("wind_kmh") is not None:
        v = w["wind_kmh"] / 1.609 if unit_v == "mph" else w["wind_kmh"]
        strip.append(f"WIND {round(v)} {'MPH' if unit_v == 'mph' else 'KM/H'}")
    if w.get("humidity_pct") is not None:
        strip.append(f"HUM {round(w['humidity_pct'])}%")
    if a.get("us_aqi") is not None:
        strip.append(f"AQI {round(a['us_aqi'])}")
    if f.get("count"):
        strip.append(f"{f['count']} AIRCRAFT")
    sd = sun.sun_day(loc["lat"], loc["lon"], loc.get("timezone", "UTC"), local)
    if sd.sunrise and sd.sunset:
        strip.append(f"SUN {sd.sunrise:%H:%M}-{sd.sunset:%H:%M}")
    return "  |  ".join(top), "   ".join(strip)


def overlay_image(size: tuple[int, int], label: str, top: str = "", strip: str = "", credits: str = "",
                  style: str = "minimal"):
    from PIL import Image, ImageDraw

    w, h = size
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    scale = h / 960.0
    big, mid, small = _font(max(12, int(34 * scale))), _font(max(10, int(26 * scale))), _font(max(9, int(18 * scale)))
    fg = (120, 255, 160, 255) if style == "terminal" else (255, 255, 255, 255)
    panel = (0, 0, 0, 150) if style == "terminal" else (10, 14, 22, 140)
    pad = int(18 * scale)
    if top:
        tw = d.textlength(top, font=big)
        d.rectangle([0, 0, tw + 2 * pad, int(60 * scale)], fill=panel)
        d.text((pad, int(12 * scale)), top, font=big, fill=fg)
    y = h - int(54 * scale)
    if strip:
        d.rectangle([0, y, w, h], fill=panel)
        d.text((pad, y + int(14 * scale)), strip, font=mid, fill=fg)
    if label:
        lw = d.textlength(label, font=mid)
        ly = y - int(52 * scale)
        d.rectangle([0, ly, lw + 2 * pad, ly + int(44 * scale)], fill=(0, 0, 0, 170))
        d.text((pad, ly + int(9 * scale)), label, font=mid, fill=(255, 220, 120, 255))
    if credits:
        # one source after another, wrapped so that no credit runs off the picture
        lines: list[str] = []
        for part in credits.split(" · "):
            joined = f"{lines[-1]} · {part}" if lines else part
            if lines and d.textlength(joined, font=small) <= w * 0.6:
                lines[-1] = joined
            else:
                lines.append(part)
        cw = max(d.textlength(t, font=small) for t in lines)
        cy, step = int(70 * scale), max(11, int(24 * scale))
        d.rectangle([w - cw - 2 * pad, cy, w, cy + step * len(lines) + int(10 * scale)], fill=(0, 0, 0, 140))
        for n, t in enumerate(lines):
            d.text((w - cw - pad, cy + int(6 * scale) + n * step), t, font=small, fill=(230, 230, 230, 255))
    return img


def burn_overlays(clips: list[Clip], bundle: dict | None = None, now: float | None = None,
                  style: str = "minimal") -> list[Clip]:
    """Return new Clip records whose MP4s carry the overlay. Every clip gets
    its label; data and credits need a Bundle. The clock shows when the data was
    gathered, not when the video was put together; in a film it runs with the
    pictures."""
    import time

    from .assemble.mux import _ffmpeg, _run, _run_fed, _video_size

    if style not in STYLES:
        style = "minimal"
    now = now or (bundle or {}).get("created_at") or time.time()
    top, strip = data_lines(bundle, now) if bundle else ("", "")
    credits = " · ".join(bundle.get("credits", [])) if bundle else ""
    ff = _ffmpeg()

    def finish(i: int, clip: Clip) -> Clip:
        if clip["source_kind"] != SRC_CAMERA and not clip.get("label"):
            raise ValueError(f"clip {clip['shot_id']} is not a camera shot and has no label")
        src = paths.from_rel(clip["mp4_path"])
        home = src.parent.name                    # each report has a folder of its own
        out_dir = paths.sub_dir("clips_hud", *([home] if home != "clips" else []))
        size = _video_size(src)
        png = out_dir / f"{Path(src).stem}_hud.png"
        last = i == len(clips) - 1
        opener = clip["shot_id"] == "opener"      # it carries its own title
        label, owed, film = clip.get("label", ""), credits if last else "", clip.get("film")
        dst = out_dir / f"{Path(src).stem}_hud.mp4"

        def burn(overlay: list) -> list:
            return [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), *overlay,
                    "-filter_complex", "[0:v][1:v]overlay=0:0:format=auto,format=yuv420p",
                    "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-movflags", "+faststart", str(dst)]

        if film and bundle:
            rate = "%.6f" % (float(clip["fps"]) / film["show"])
            # a long last clip keeps its credits for the end
            shown_from = clip["frames"] / float(clip["fps"]) - clip.get("credits_s", 1e9)
            _run_fed(burn(["-f", "rawvideo", "-pix_fmt", "rgba", "-s", "%dx%d" % tuple(size), "-r", rate, "-i", "-"]),
                     (overlay_image(size, label, *_lines_at(bundle, t, film["clock"]),
                                    owed if (k + 1) * film["show"] / float(clip["fps"]) > shown_from else "", style).tobytes()
                      for k, t in enumerate(film["times"])), "overlay")
        else:
            overlay_image(size, label, "" if opener else top, "" if opener else strip, owed, style).save(png)
            _run(burn(["-i", str(png)]), "overlay")
        new = dict(clip)
        new["mp4_path"] = paths.to_rel(dst)
        new["label_burned"] = True
        return new  # type: ignore[return-value]

    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(finish, range(len(clips)), clips))
