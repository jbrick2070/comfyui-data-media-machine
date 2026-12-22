# Data Media Machine: v3.7 requirements record

Written in Sprint 0 of the 4.0 rebuild, before any v3.7 node is removed. It
records what v3.7 does, so the 4.0 build can be broken for a while without
losing anything. The v3.7 source is kept in `legacy_v37/` (not shipped) and the
released v3.7 stays on the `main` branch.

Each requirement is tagged with what 4.0 does with it:
**KEEP** (same behaviour), **REWORK** (same goal, new design),
**DROP** (removed from the default pack, with the reason).

## 1. Configuration

| ID | v3.7 behaviour | 4.0 |
|----|----------------|-----|
| R-CFG-1 | `DMM_DataInit` takes latitude, longitude, city name, creative intensity (0.1 to 3.0), seed (0 = time-based) and a global visual style (natural, noir_cinematic, documentary_calm, cyberpunk_hud, golden_hour_beauty, dramatic_broadcast). | REWORK: `DMM_Locate` takes a place name or coordinates and resolves name, country, time zone and search radius. Intensity, seed and style move to the render nodes. |
| R-CFG-2 | DataInit is never cached (`IS_CHANGED` returns the time), so every Run fetches fresh data. | KEEP |
| R-CFG-3 | Default location is LA, Miracle Mile (34.0622, -118.3437). | KEEP as the default only. |

## 2. Data lanes (all free, no key)

| ID | v3.7 behaviour | 4.0 |
|----|----------------|-----|
| R-DATA-1 | Weather from Open-Meteo, with NWS as a source: temperature, humidity, wind, conditions. | KEEP, location-driven; METAR as fallback. |
| R-DATA-2 | Air quality from Open-Meteo: US AQI, PM2.5, UV index. | KEEP |
| R-DATA-3 | USGS earthquakes within a radius, with magnitudes. | KEEP; GDACS added for hazards outside the US. |
| R-DATA-4 | NWS and CAL FIRE alerts. | KEEP NWS for the US; CAL FIRE becomes a California-only adapter. |
| R-DATA-5 | LA Metro real-time bus positions, speed and congestion. | DROP from default: LA-only. |
| R-DATA-6 | CAISO grid demand and renewables. | DROP from default: California-only. |
| R-DATA-7 | World tour of 10 hard-coded cities with NASA GIBS satellite tiles. | REWORK: GIBS tiles serve any location as the wide shot. |
| R-DATA-8 | A failing feed does not stop the run. | KEEP and harden: every lane is marked live, stale or unavailable, never raises. |

## 3. Cameras

| ID | v3.7 behaviour | 4.0 |
|----|----------------|-----|
| R-CAM-1 | `camera_registry.json` lists Caltrans D7, YouTube and HPWREN cameras by data lane. | REWORK: provider adapters found by distance (Caltrans, Digitraffic, data.gov.sg, TfL first). |
| R-CAM-2 | `DMM_CameraRouter` picks cameras per lane (random, round-robin, fixed) with a scenic swap. | REWORK into `DMM_SceneSource` (nearest healthy camera per shot). |
| R-CAM-3 | `DMM_WebcamFetch` runs a fallback chain, detects placeholder frames (SSIM stale check) and caches the last good frame for dark cameras. | KEEP the checks; add a provider-timestamp age check. |
| R-CAM-4 | WebcamFetch accepts any URL string and any fallback folder. | DROP: server-side request and arbitrary file read risks. Cameras are picked by provider and id only. |
| R-CAM-5 | YouTube live thumbnails via yt-dlp. | DROP from default: depends on scraping. |
| R-CAM-6 | `DMM_FramePrep` crops, resizes and normalises frames for the video model. | KEEP |

## 4. Narration and audio

| ID | v3.7 behaviour | 4.0 |
|----|----------------|-----|
| R-NAR-1 | `DMM_NarrationDistiller` compresses the lanes into about 60 words of broadcast narration. | KEEP |
| R-NAR-2 | Every narration includes the full date, sunrise and sunset (NOAA solar math, no API) and the minutes to the next sun event. | KEEP, for the resolved location and its time zone. |
| R-NAR-3 | Data-driven friendly statements (UV, rain, wind, humidity, AQI, golden hour), rotated once a minute, from `custom_notes/tts_statements.json`. | KEEP |
| R-NAR-4 | `DMM_NarrationRefiner` rewrites the narration with a local LLM (Qwen2.5 in v3.7), facts preserved, VRAM freed after use; five styles. | REWORK: Qwen3.5-4B through OTR's structured-call ladder; the rewrite is discarded if any number changes. |
| R-NAR-5 | Narrator styles in DataToTTS (8) and LA Pulse (6). | REWORK into one style list on DMM_Script. |
| R-AUD-1 | Kokoro TTS via the comfyui-kokorotts pack. | REWORK: Kokoro ONNX in-pack (copied from OTR), no external pack. |
| R-AUD-2 | `DMM_AudioEnhance` spatialises TTS to 48 kHz stereo. | KEEP in the mux stage. |
| R-AUD-3 | `DMM_BackgroundMusic` MIDI synth score. | KEEP |
| R-AUD-4 | `DMM_MusicEnhancer` (MusicGen-melody). | DROP: CC BY-NC weights. |
| R-AUD-5 | `DMM_AudioMux` mixes narration and music with ducking. | REWORK: one terminal mux with a duration check, no `-shortest`. |

## 5. Video

| ID | v3.7 behaviour | 4.0 |
|----|----------------|-----|
| R-VID-1 | `DMM_BatchVideoGenerator` drives LTX-2 AV nodes for up to 5 clips. | REWORK: LTX-2.5 Distilled silent lane copied from OTR, on stock ComfyUI loaders. |
| R-VID-2 | Prompt builders (DataToPrompt, CinematicVideoPrompt V1/V2, BatchAutoPrompts) turn data and camera context into prompts, with time-of-day logic. | REWORK into DMM_Render's prompt step. |
| R-VID-3 | `DMM_ProceduralClip` draws HUD overlays in three styles (la_neon, minimal_data, retro_terminal) showing date, sun times and the statement. | KEEP the HUD; burn it in after the video stage. |
| R-VID-4 | `DMM_VideoConcat` stitches clips with crossfade. | KEEP crossfade. |
| R-VID-5 | VideoConcat upscales in three tiers (nvvfx, Real-ESRGAN, bicubic) to 1080p. | REWORK: LTX-2.5's own decode reaches 1664x960; Real-ESRGAN's run-time model download is dropped. |
| R-VID-6 | Two workflows: full and LITE. | KEEP: one workflow per VRAM tier (16 GB, 24 GB, 8 GB LITE). |

## 6. Operations

| ID | v3.7 behaviour | 4.0 |
|----|----------------|-----|
| R-OPS-1 | Safe per-node imports: one broken node does not stop the pack. | KEEP |
| R-OPS-2 | Heavy imports inside node methods only. | KEEP |
| R-OPS-3 | Stream watchdog and camera healthcheck scripts use subprocess. | DROP from the shipped pack. |
| R-OPS-4 | Several nodes tell users to pip install at run time; Phi-3 and Real-ESRGAN download on first run. | DROP: no installs or downloads from nodes; `scripts/dmm_provision.py` fetches models once. |

## 7. What Sprint 0 changed

* The v3.7 tree moved to `legacy_v37/` with git history kept; it is excluded
  from the registry zip and is not loaded.
* The root `__init__.py` is an empty 4.0 skeleton that registers no nodes yet.
* Added `pyproject.toml` (static dependencies), `requirements.txt`,
  `.comfyignore`, the registry oracle copied from OTR, ruff security rules and CI.

## 8. Where 4.0 stands (Sprints 1 to 6)

| Plan item | State | Where |
|---|---|---|
| Any place on Earth, offline lookup first | done, tested offline | `dmm/geo.py`, `dmm/data/` |
| Seven data lanes, hard deadline, no invented data | done, tested offline | `dmm/providers/feeds.py`, `dmm/gather.py` |
| Cameras with frame health checks, satellite and drawn fallback with labels | done, tested offline | `dmm/providers/cameras.py`, `dmm/camera_health.py`, `dmm/scene.py` |
| Script from data, number-guarded Qwen rewrite | done; rewrite not run on a GPU | `dmm/distill.py`, `dmm/llm/` |
| Kokoro voice | done; real synthesis checked from provisioned files on CPU | `dmm/voice/` |
| LTX-2.5 16gb / 24gb, LTX-Video 8gb_lite | ported from OTR; not run on a GPU | `dmm/_video/` |
| Labels, credits, music bed, A/V-checked mux | done, tested with ffmpeg | `dmm/hud.py`, `dmm/music.py`, `dmm/assemble/` |
| Example workflow per tier, stage VRAM log, soak script | done; soak not yet run | `example_workflows/`, `dmm/stagelog.py`, `scripts/dmm_soak.py` |
| Pinned provisioning, ungated sources only | done; Kokoro fetch verified | `scripts/dmm_provision.py`, `dmm/model_pins.py`, `dmm/_video/weights.py` |
| Registry checklist as tests | done | `tests/test_hygiene.py`, `tests/test_sprint6_release.py` |

Added after Sprint 6: globe opener and flyover (`dmm/globe.py`), real-place
drawn scenes (`dmm/place_scene.py`), map and elevation tiles (`dmm/maptiles.py`).

Camera networks checked on 2026-12-22 and left out, because no terms found
clearly allow an edited, republished picture: New York City (all rights
reserved), New Zealand NZTA (imagery excluded, automated access barred),
Calgary and DriveBC (open licence on the camera list, but the sites' own terms
restrict their images), Hong Kong (editing not addressed), Seattle (no image
licence found), NOAA buoy cameras (terms page could not be read).

Left out by design: MiniMax H3 (license needs written permission), MusicGen
(CC BY-NC weights), Z-Image Turbo stills (drawn scenes use Pillow for now).

Still owed before a 4.0.0 tag: a soak run on the RTX 5080 for each tier,
checking VRAM peaks and the Qwen load, and running the graph inside ComfyUI.
