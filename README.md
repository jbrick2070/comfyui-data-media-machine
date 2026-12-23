# Data Media Machine 4.0

Type a place anywhere on Earth and get a short narrated local report
(usually 30 to 50 seconds): it opens on a globe that turns and zooms down to the
place, then shows the last day there: real camera pictures where a public camera
keeps them, satellite pictures from above, and the real streets drawn hour by hour.
Kokoro reads the weather, air, sea, quakes, alerts, hazards and flights overhead.
No AI video is used unless you pick it. Every data feed is free and needs no account or key.
Everything runs locally once the models are on disk.

**Status:** 4.0.0 alpha. Data, script, voice and assembly are tested offline
in CI; the AI video lane and the Qwen rewrite still need a soak run on a real GPU
(see "Checking a GPU" below). For the previous release, use v3.7 on `main`.

## Nodes

| Node | What it does |
|---|---|
| DMM Locate | Finds the place in a bundled offline table (GeoNames), or asks Open-Meteo's geocoder. Accepts `City`, `City, Country` or `lat, lon`. Turn on `random_place` for a surprise: any point on Earth, then the closest town. The node shows both; keep the same `seed` to go back. |
| DMM Gather | Fetches every data lane at once with a hard deadline. A lane that fails is marked unavailable and left out of the script; the run never stops for it. |
| DMM Scene Source | Picks shots: live cameras first (frames checked for dark, placeholder, stale and frozen), a NASA GIBS satellite wide shot, and otherwise a drawing of the real streets and buildings there, running through the last 24 hours of real sun and weather. |
| DMM Script | Turns the data into short spoken facts in local units. The optional Qwen3.5-4B rewrite is kept only if every number survives it unchanged. |
| DMM Voice (Kokoro) | Reads the script with one of 28 English Kokoro voices (ONNX, CPU or GPU). |
| DMM Render | Turns each shot into a silent clip. Tiers: `16gb`, `24gb`, `8gb_lite`. `video_model` picks what moves the camera pictures; the default uses no AI (see "Video models"). |
| DMM Assemble Report | Adds the globe opener, and a flyover of the real buildings when the narration outlasts the shots; burns in labels, place, time and credits; adds a quiet music bed made from the weather (or your own audio); muxes to one MP4 with audio and video lengths checked. |

Ready-made graphs for each tier are in `example_workflows/` (they also appear
in ComfyUI's workflow templates browser).

## Honest pictures

Each shot says what it is, on screen, and these labels cannot be switched off:

* Camera shots read "Real camera pictures, time-lapse" when they show the camera's
  own older pictures, or "Live camera still on a drawn map" when it keeps none,
  then the camera, its operator and the time. With an AI video model they read
  "Live camera still, motion generated": the picture is real, its movement is not.
  A camera shot that is only zoomed reads "Live camera still, slow zoom".
* Satellite shots read "Satellite view, NASA GIBS", then the satellite and the
  span. The city lights in the 10-minute pictures are a fixed map, and the label
  says so.
* Drawn shots read "24 hours drawn from map, sun and weather data, not a live
  view". Without the hourly weather they are a single moment and read
  "No live view nearby, scene drawn from data". Building
  outlines, roads, water and hills are mapped; a building whose height is not
  on record is drawn low with dashed edges.
* In a time-lapse the clock and weather on screen are those of the picture shown.
* The opener and flyover read "Animated map drawn from open data, not a live view".

Assembly refuses to write a report if any non-camera shot lacks its label.

## Install

1. Install the pack (ComfyUI Manager, or clone into `custom_nodes/`), then
   `pip install -r requirements.txt` in ComfyUI's Python.
2. Fetch the models once. The nodes never download anything; this script is the
   only part of DMM that does:

   ```
   python custom_nodes/comfyui-data-media-machine/scripts/dmm_provision.py --comfy-root . --no-video
   ```

   That fetches the voice and Qwen, which is all the default needs. For AI video,
   use `--tier 16gb`, `--tier 24gb` or `--tier 8gb_lite` instead. Add `--no-llm` to skip
   Qwen3.5-4B (the script then uses its template narration), and
   `--verify-only` to check what is on disk. Models you already have are found
   in `models/` and in every folder listed in ComfyUI's `extra_model_paths.yaml`,
   and are not fetched again; Kokoro and Qwen are found in any of the usual
   Hugging Face cache folders. If ComfyUI is started with
   `--extra-model-paths-config FILE` (ComfyUI Desktop does this), pass the same
   option here. Every file is pinned to a fixed
   revision, size and SHA-256 and comes from an ungated Hugging Face repo, so
   no token is needed. Video weights go into ComfyUI's `models/` folders; Kokoro
   and Qwen go into the Hugging Face cache, so run it as the same user and with
   the same `HF_HOME` as ComfyUI. `scripts/` is not in the Registry zip; take it
   from the GitHub release or a clone.

Only for AI video:

| Tier | Video model | Download | Notes |
|---|---|---|---|
| 16gb | LTX-2.5 Distilled, mix4x8 quant, 1664x960 | about 27 GB | RTX 4080/5080 class |
| 24gb | LTX-2.5 Distilled, int8, 1664x960 | about 35 GB | RTX 4090/5090 class |
| 8gb_lite | LTX-Video 0.9.8 2B distilled, 768x448 | about 16 GB | Qwen is off in the example graph; when on, ComfyUI shares it between the card and system RAM |

Kokoro adds about 340 MB and Qwen3.5-4B about 9.3 GB.

## Video models

`video_model` on DMM Render picks what moves the camera pictures. Satellite and
drawn shots never use a model.

| Choice | What it does | Files |
|---|---|---|
| `fast (no AI)` | The default. The camera's own older pictures as a time-lapse (Finland, California, Singapore), or its live still over the drawn town. 1664x960 on every tier | none |
| `auto` | LTX-2.5 on `16gb` and `24gb`, LTX-Video 2B on `8gb_lite` | the tier's own |
| `LTX-2.5` | Best picture, 1664x960; needs `16gb` or `24gb` | the tier's own |
| `LTX-Video 2B` | Smaller, 768x448; works on every tier | `--tier 8gb_lite` |

## Data sources and credits

The report's last shot carries the credits for the sources it used. Please
keep them if you publish a report.

| Lane | Source | Terms |
|---|---|---|
| Place names | GeoNames cities15000 (bundled) | CC BY 4.0 |
| Weather, air, sea | Open-Meteo (CAMS for air quality) | CC BY 4.0 |
| Weather fallback | aviationweather.gov METAR | US government, public |
| Earthquakes | USGS | US government, public |
| Alerts (US) | National Weather Service | US government, public |
| Hazards | GDACS | free use with credit |
| Flights | adsb.fi, then airplanes.live, then The OpenSky Network | **non-commercial** use |
| Cameras | Caltrans; City of Austin (public domain); Icelandic Road and Coastal Administration (CC BY 4.0); Fintraffic / digitraffic.fi (CC BY 4.0); LTA via data.gov.sg (Singapore Open Data Licence); Powered by TfL Open Data | as listed |
| Globe outlines | Natural Earth (bundled) | public domain |
| Streets, buildings, water | OpenStreetMap contributors, OpenMapTiles, via OpenFreeMap | ODbL, credit required |
| Elevation | Mapzen terrain tiles (AWS Open Data) | credit given |
| On-screen font | Noto Sans (bundled) | SIL Open Font License 1.1 |
| Satellite | NASA GIBS / Worldview; GeoColor by CIRA / NOAA | public, credit requested |

The flight feeds allow non-commercial use only. If you use DMM commercially,
turn the flight lane off or arrange access with those services.

Models: LTX-2.5 and LTX-Video (Lightricks LTX license), Kokoro-82M
(Apache-2.0), Qwen3.5-4B (Apache-2.0), T5-XXL (Apache-2.0). Check the LTX
license terms before commercial use.

## Safety

* No node takes a URL or a folder path. Each feed may reach only its own HTTPS
  hosts, with at most 3 redirects, no private or link-local addresses, and a
  size cap.
* Working files live in ComfyUI's user folder (`user/__data_media_machine`),
  not in output/. A finished report and its manifest are the only things written
  to output/, and they hold no absolute paths or user names.
* DMM starts only ffmpeg and copies of ComfyUI's own Python that draw pictures
  (`dmm/draw_worker.py`), always with an argument list and no shell.
* The Registry scanner model (`scripts/dmm_registry_scan_oracle.py`) reports 0
  findings on the shipped files, and CI checks it on every push.

## Checking a GPU

With ComfyUI running and the models fetched (add `--video-model auto` to check AI video):

```
python scripts/dmm_soak.py --comfy-root C:\ComfyUI --tier 16gb --rounds 3
```

It runs a camera city (Helsinki), a place with no camera feed (Nairobi) and
open sea (0, -140), logs time and peak VRAM per stage, and checks each finished
report. Per-stage logs are also in `user/__data_media_machine/runs/<run>/stages.json`.

## Development

```
python -m pip install pytest ruff pathspec -r requirements.txt
ruff check .
python scripts/dmm_registry_scan_oracle.py
python scripts/dmm_workflows.py --check
python -m pytest
```

Tests run offline from recorded responses (`tests/fixtures/`); refresh them
with `python scripts/dmm_probe.py --record`. `REQUIREMENTS.md` records what
v3.7 did and what 4.0 keeps, reworks or drops. `legacy_v37/` holds the v3.7
source for reference; it is not loaded and not shipped.
