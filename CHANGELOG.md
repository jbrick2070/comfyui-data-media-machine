# Changelog

## 4.0.0a0

A rebuild of Data Media Machine. Any place on Earth, not only Los Angeles.

* Place lookup from a bundled GeoNames table, with Open-Meteo geocoding as a
  fallback; `lat, lon` works everywhere, including at sea.
* Ten free data providers in seven lanes, fetched in parallel under a hard
  deadline; a failed lane is left out, never invented.
* Live cameras from Caltrans, Digitraffic, data.gov.sg, TfL, Iceland's road
  administration and the City of Austin, with frame
  health checks. NASA GIBS satellite wide shots and drawn scenes fill the gaps,
  always labelled on screen.
* Every report opens on the same globe, which turns and zooms down to a pin on
  the place, with the real day and night sides.
* Drawn scenes use the real streets, buildings, water and hills from open map
  data, with the real sun position and weather, almost anywhere on Earth.
* When the narration outlasts the shots, a flyover tours the real buildings and
  names the sights on the map, changing view about every nine seconds; before, the last frame froze.
* Camera labels now say the motion is generated, and shots favour different
  camera spots over several views from one pole.
* On-screen text uses Noto Sans, so names like Reykjavík are spelled right.
* On-screen credits wrap instead of running off the picture.
* Script from the data in local units; optional Qwen3.5-4B rewrite guarded by a
  number check.
* Kokoro ONNX voice (28 English voices); a numpy music bed built from the
  weather replaces the v3.7 MIDI synth.
* DMM Gather has an `include_flights` switch: the flight feeds are
  non-commercial only.
* LTX-2.5 Distilled video for 16 and 24 GB cards; LTX-Video 0.9.8 2B for 8 GB.
* ffmpeg assembly with burned-in labels and credits, an audio and video length
  check, and a manifest without absolute paths.
* `scripts/dmm_provision.py` fetches every model, pinned by revision and
  SHA-256. The nodes never download anything.
* Example workflows per tier, a per-stage timing and VRAM log, and a GPU soak
  script.

Removed from v3.7: the Los Angeles-only camera registry, the MIDI synth, the
watchdog and healthcheck scripts, and every node input that took a URL or path.
