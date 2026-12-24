![Data Media Machine](assets/dmm_banner.jpg)

# Data Media Machine

**Type any place on Earth, press Run, and get a narrated video report about it.**

![Five moments from finished reports](assets/dmm_preview.gif)

A globe turns and zooms down to the place. Then you see its last day: road camera
pictures played as a time-lapse where a public camera keeps them, satellite pictures
from above, and the real streets and buildings drawn hour by hour with the real sun
and weather. A voice reads the weather, air, sea, quakes, alerts, hazards and
flights overhead. Reports run for about a minute.

* **Anywhere.** A city, a village, `lat, lon` in the middle of the ocean, or turn on
  `random_place` and be surprised.
* **Free.** Public data feeds only. No account, no API key, nothing to pay.
* **Light.** The default uses no AI video and needs no graphics card. The only model
  it needs is a 340 MB voice.
* **Honest.** Every shot says on screen what it is: real, drawn, or generated.
* **Merry.** Open `DMM_santa_report` and the gift-bringer of that country flies over its
  real streets (see "Santa mode").
* **Yours.** MIT license. Take it, change it, build on it.

## Quick start

1. Install **Data Media Machine** in ComfyUI Manager and restart ComfyUI. (Or clone
   [this repo](https://github.com/jbrick2070/comfyui-data-media-machine) into
   `custom_nodes/` and run `pip install -r requirements.txt` with ComfyUI's Python.)
   ComfyUI has to run on Python 3.10 to 3.13; the voice has no version for 3.14 yet.
2. Fetch the voice once, with ComfyUI's Python. From the ComfyUI folder:

   ```
   python custom_nodes/comfyui-data-media-machine/get_models.py
   ```

   In the portable version for Windows, from the folder that holds `python_embeded`:

   ```
   python_embeded\python.exe ComfyUI\custom_nodes\comfyui-data-media-machine\get_models.py
   ```

   ComfyUI Desktop, or not sure which Python it uses? Go on to step 3 and press Run.
   ComfyUI says at once that the voice is missing, and its log has the exact command for
   your computer. On Windows, paste it into PowerShell.
3. In ComfyUI's workflow templates open `DMM_santa_report` for Christmas, or
   `DMM_report_16gb` for a normal report. Both run without a graphics card; the 16 GB only
   matter if you turn on AI video later. Type a place in DMM Locate, such as
   `Springfield, Illinois, US`, and press Run. A minute or two later the video is in
   ComfyUI's output folder, with its captions (`.srt`) next to it.

## Santa mode

![Ded Moroz in Moscow, Yule Lads in Reykjavik, Santa in an outrigger canoe in Honolulu, reindeer over Kyoto](assets/dmm_santa.jpg)

Open the `DMM_santa_report` workflow, or set `santa_mode` in DMM Scene Source to `today` or
`around 1900`. It is off by default and uses no AI by itself. The report becomes a short story
about the night the presents come:

* Each country gets the gift-bringer it knows, travelling the way they do there: La Befana
  on a broom in Italy, Sinterklaas on a white horse in the Netherlands, the Three Kings on
  camels in Spain, Joulupukki behind reindeer that stay on the ground in Finland. Some
  regions and nights have their own: Iceland's Yule Lads come one by one, and Italy has Babbo
  Natale on Christmas Eve and La Befana in January. Where DMM knows of no local custom it says
  so and sends Santa Claus on a visit. `around 1900` uses older customs in the places where DMM
  has them.
* The traveller is a small 3D figure drawn into the real material: across a camera's
  time-lapse at night, over the drawn town, and as a gold trail on the opening globe and on
  the 10-minute satellite film (the film with one picture a day has none).
* The report ends with a flight of 20 to 45 seconds through the real streets, past mapped
  buildings, with the forecast for that night. Roofs get their real shapes where
  OpenStreetMap has them; chimneys and windows are drawn in.
* A still of the last stop is saved next to the report as `<report>_postcard.jpg`.

The customs are short summaries, and families and regions differ. Corrections are welcome.

**The whole trip.** With ComfyUI running, this script (in the GitHub copy of this repo) makes
one report for each of 54 stops, west along midnight from Samoa to Hawaii, into one folder of
numbered videos that a media player or OBS can play in order:

```
python scripts/dmm_santa_route.py --comfy-root C:\ComfyUI --out C:\SantaRoute
```

Count on one and a half to two minutes per stop. Start it again to fill gaps, add `--plan` to see the route only, or
`--places my_stops.txt` for your own stops. Reports with camera pictures from London (TfL) or
California (Caltrans) stay out of the folder: check their terms before you show those in public.

## Nodes

| Node | What it does |
|---|---|
| DMM Locate | Finds the place in a bundled offline table (GeoNames), or asks Open-Meteo's geocoder. Accepts `City`, `City, Country` or `lat, lon`. Turn on `random_place` for a surprise: any point on Earth, then the closest town. The node shows both; keep the same `seed` to go back. |
| DMM Gather | Fetches every data lane at once with a hard deadline. A lane that fails is marked unavailable and left out of the script; the run never stops for it. |
| DMM Scene Source | Picks shots: live cameras first (frames checked for dark, placeholder, stale and frozen), a NASA GIBS satellite wide shot, and otherwise a drawing of the real streets and buildings there, running through the last 24 hours of real sun and weather. `santa_mode` turns the report into a story (see "Santa mode"); `ai_pictures` paints the shots that have no real picture (see "AI pictures"). |
| DMM Script | Turns the data into short spoken facts in local units. The optional Qwen3.5-4B rewrite is kept only if every number survives it unchanged. |
| DMM Voice (Kokoro) | Reads the script with one of 28 English Kokoro voices (ONNX, CPU or GPU). |
| DMM Render | Turns each shot into a silent clip. Tiers: `16gb`, `24gb`, `8gb_lite`. `video_model` picks what moves the camera pictures; the default uses no AI (see "Video models"). |
| DMM Assemble Report | Adds the globe opener. When the narration outlasts the shots, it adds a flyover of the real buildings and a slice through the ground: 80 km of hills and sea floor cut open under the place. Burns in labels, place, time and credits; adds a quiet music bed made from the weather (or your own audio); muxes to one MP4 with audio and video lengths checked. |

Ready-made graphs for each tier, and one in Santa mode, are in `example_workflows/`
(they also appear in ComfyUI's workflow templates browser).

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
* The slice reads "Slice through the ground, drawn from height data, not a live
  view", and says how many times taller the heights are drawn. Only the shape of
  the ground is data: the rock is plain, because its layers are not known. Peaks
  read up to about 5% low, so the voice says "about".

* In Santa mode every picture with the traveller in it says so: "traveller drawn in",
  "traveller added", "gold trail added" or "gold trail drawn in". The flight reads "Santa mode: a story drawn
  on the real map, not a live view".

* AI pictures read "Picture made by AI from map and weather data, not a live view", or
  "Santa mode: a story picture made by AI, not a live view".

Assembly refuses to write a report if any non-camera shot lacks its label.

## AI pictures

Turn on `ai_pictures` in DMM Scene Source and a shot that has no real picture is painted
and set in motion on your own graphics card, instead of drawn. It is off by default.

* The local Qwen3.5-4B writes the prompts, new ones for every shot: first the still, then
  what moves in it. It gets the facts DMM has (place, hour, weather, the houses on the
  map and, in Santa mode, who comes and how) and picks the art style, viewpoint and action
  itself. A reply that shows other weather, forgets the place or the traveller, or asks for
  a photo is sent back. Without Qwen the facts are written out plainly.
* Z-Image Turbo makes the still and the LTX model of your tier moves it for four seconds.
* Pictures from cameras and satellites stay real. A place where every shot is real gets no
  AI picture, except in Santa mode, where one shot is added to show the traveller up close.
* The style is always a painting, a print or another craft, never a photo, and the label
  is on screen. The prompts are in the report's manifest.
* If a picture or its movement fails, the drawing of the place is shown.

It needs an NVIDIA card, the LTX files of your tier and 12.2 GB more. The script that fetches
them is in the [GitHub copy](https://github.com/jbrick2070/comfyui-data-media-machine) of this
pack, not in the Manager install:

```
python scripts/dmm_provision.py --comfy-root C:\ComfyUI --tier 16gb --ai-pictures
```

## What has been tested

4.0 was a full rebuild, 4.1 builds on it, and both are still new to other people's
computers. So far:

* Windows 11 with an RTX 5080 Laptop (16 GB): full reports in the default mode, in Santa
  mode and with AI pictures, and AI video with LTX-2.5.
* Windows 11, a clean ComfyUI with its own Python, set to use no graphics card: the
  package installed, and two full reports took 65 and 70 seconds each.
* Windows 11 with an RTX 4060 Laptop (8 GB): AI video on the `8gb_lite` tier.
* Windows 11 with a Python 3.12 set up like the one in the portable ComfyUI: the nodes made two
  full Santa reports, but without ComfyUI around them. Not yet in the portable ComfyUI itself.
* Linux: the offline tests, on every push, with Python 3.11 to 3.13; and in a clean ComfyUI on
  Ubuntu 26.04 (WSL 2), set to use no graphics card, two full reports in the default mode, one
  of them in Santa mode, in 82 and 154 seconds. A Santa report also worked there with no
  `ffmpeg` installed, in 84 seconds. No AI video there.
* macOS on Apple Silicon (Mac mini, M6): the offline tests, and in a clean ComfyUI two full
  reports in the default mode, one of them in Santa mode, in 83 and 98 seconds. No AI video there.
* Not tested yet: AI video on AMD cards or on the `24gb` tier.

## Optional models

The default needs only the voice from the quick start. Two more are there if you
want them. The nodes never download anything; you run a script once.

**Smoother wording.** Qwen3.5-4B (about 9.3 GB) rewrites the script. It is kept only
if every number survives unchanged. Without it the script comes from a template.

```
python custom_nodes/comfyui-data-media-machine/get_models.py --qwen
```

Qwen needs version 5.10.4 or newer of the `transformers` library. If yours is older, the script
says so and gives the command to update it. Without an NVIDIA card Qwen runs on the processor:
slowly, and only when about 20 GB of memory are free; otherwise the template is used.

**AI video.** LTX models can animate the camera pictures. The script for these is in
the GitHub copy of this repo, not in the Manager install:

```
python scripts/dmm_provision.py --comfy-root C:\ComfyUI --tier 16gb
```

Pick `--tier 16gb`, `--tier 24gb` or `--tier 8gb_lite`. Add `--no-llm` to skip Qwen,
and `--verify-only` to check what is on disk. Models you already have in `models/`, or
in a folder listed in `extra_model_paths.yaml`, are not fetched again. If ComfyUI is
started with `--extra-model-paths-config FILE` (ComfyUI Desktop does this), pass the
same option here.

Both scripts take files from public Hugging Face repos, no token needed, at a fixed
revision, and check each one against its SHA-256. The voice and Qwen go into the
Hugging Face cache, so run them as the same user and with the same `HF_HOME` as
ComfyUI. Video weights go into ComfyUI's `models/` folders.

| Tier | Video model | Download | Notes |
|---|---|---|---|
| 16gb | LTX-2.5 Distilled, mix4x8 quant, 1664x960 | about 27 GB | RTX 4080/5080 class |
| 24gb | LTX-2.5 Distilled, int8, 1664x960 | about 35 GB | RTX 4090/5090 class |
| 8gb_lite | LTX-Video 0.9.8 2B distilled, 768x448 | about 16 GB | Qwen is off in the example graph; when on, ComfyUI shares it between the card and system RAM |

## Video models

`video_model` on DMM Render picks what moves the camera pictures. Satellite and
drawn shots never use a model. If you turn on `ai_pictures`, those pictures are moved by
the model of the tier, also with `fast (no AI)`.

| Choice | What it does | Files |
|---|---|---|
| `fast (no AI)` | The default. The camera's own older pictures as a time-lapse (Finland, California, Singapore), or its live still over the drawn town. 1664x960 on every tier | none (with `ai_pictures`: the tier's own) |
| `auto` | LTX-2.5 on `16gb` and `24gb`, LTX-Video 2B on `8gb_lite` | the tier's own |
| `LTX-2.5` | Best picture, 1664x960; needs `16gb` or `24gb` | the tier's own |
| `LTX-Video 2B` | Smaller, 768x448; works on every tier | `--tier 8gb_lite` |

## Data sources and credits

The report's last shot carries the credits for the sources it used. Please
keep them if you publish a report.

| Lane | Source | Terms |
|---|---|---|
| Place names | GeoNames cities15000 (bundled) | CC BY 4.0 |
| Weather, air, sea | Open-Meteo (CAMS for air quality) | data CC BY 4.0; the free service is for **non-commercial** use |
| Weather fallback | aviationweather.gov METAR | US government, public |
| Earthquakes | USGS | US government, public |
| Alerts (US) | National Weather Service | US government, public |
| Hazards | GDACS | free use with credit |
| Flights | adsb.fi, then airplanes.live, then The OpenSky Network | **non-commercial** use |
| Cameras | Caltrans; City of Austin (public domain); Icelandic Road and Coastal Administration (CC BY 4.0); Fintraffic / digitraffic.fi (CC BY 4.0); LTA via data.gov.sg (Singapore Open Data Licence); Powered by TfL Open Data | as listed |
| Globe outlines | Natural Earth (bundled) | public domain |
| Streets, buildings, water | OpenStreetMap contributors, OpenMapTiles, via OpenFreeMap | ODbL, credit required |
| Roof shapes (Santa mode only) | OpenStreetMap contributors, via the Overpass API | ODbL, credit required |
| Heights of land and sea floor | Mapzen terrain tiles (AWS Open Data), from [these sources](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) | credit required |
| On-screen font | Noto Sans (bundled) | SIL Open Font License 1.1 |
| Satellite | NASA GIBS / Worldview; GeoColor by CIRA / NOAA | public, credit requested |

Two kinds of source allow non-commercial use only: the flight feeds, and
Open-Meteo's free service, which DMM uses for weather, air, sea and looking up
places that are not in the bundled table. For commercial use, turn
`include_flights` off in DMM Gather and arrange access with
[Open-Meteo](https://open-meteo.com/en/terms); DMM has no setting for a paid
Open-Meteo plan yet.

Models: LTX-2.5 and LTX-Video (Lightricks LTX license), Kokoro-82M
(Apache-2.0), Qwen3.5-4B (Apache-2.0), T5-XXL (Apache-2.0), Z-Image Turbo
(Apache-2.0). Check the LTX
license terms before commercial use.

## Safety

* No node takes a URL or a folder path. Each feed may reach only its own HTTPS
  hosts, with at most 3 redirects, no private or link-local addresses, and a
  size cap.
* Working files live in ComfyUI's user folder (`user/__data_media_machine`),
  not in output/. A finished report, its manifest, its captions and the postcard of Santa
  mode are the only things written to output/, and they hold no absolute paths or user names.
* DMM starts only ffmpeg and copies of ComfyUI's own Python that draw pictures
  (`dmm/draw_worker.py`), always with an argument list and no shell.
* The Registry scanner model (`scripts/dmm_registry_scan_oracle.py`) reports 0
  findings on the shipped files, and CI checks it on every push.

## Checking a GPU

With ComfyUI running and the models fetched, from the GitHub copy (add `--video-model auto` to
check AI video):

```
python scripts/dmm_soak.py --comfy-root C:\ComfyUI --tier 16gb --rounds 3
```

It runs a camera city (Helsinki), a place with no camera feed (Nairobi) and
open sea (0, -140), logs time and peak VRAM per stage, and checks each finished
report. Per-stage logs are also in `user/__data_media_machine/runs/<run>/stages.json`.

## How to help

Take the code and run with it. If you would like to give something back, these would
help most:

* **Try your town** and open an issue with what looked wrong. The report's `.json`
  file, next to the video, says which sources it used.
* **Add cameras.** `dmm/providers/cameras.py` holds the camera feeds. A public feed
  with clear reuse terms and no key is what is needed; most of the world has none yet.
* **Test a computer from the "Not tested yet" list** and tell us how it went.
* **Better drawing.** Trees, bridges and night lights in the drawn towns are simple.

Small pull requests are welcome. Please run the tests first.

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
v3.7 did and what 4.0 keeps, reworks or drops. `legacy_v37/` holds the old v3.7
source for reference; it is not loaded and not in the Manager install.

Pictures at the top and in ComfyUI's template browser: finished DMM reports. Camera pictures by Fintraffic /
digitraffic.fi (CC BY 4.0), satellite pictures by NASA GIBS / Worldview and CIRA / NOAA,
maps from OpenStreetMap contributors, OpenMapTiles and OpenFreeMap.
