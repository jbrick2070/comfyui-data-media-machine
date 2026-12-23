# Recorded network fixtures

Responses for the Sprint 1 fixture places, keyed by `dmm.net.replay_key(url)`.
Each `<key>.json` holds the URL, status, fetch time and an `origin`:

* `recorded`: a real response saved by `python scripts/dmm_probe.py --record tests/fixtures/net`.
* `schema`: hand-made from the provider's documented format, because the host
  refused or rate-limited the recording machine (Open-Meteo marine). Replace
  these by re-recording from a PC where the host answers.

`_recorded_at.json` stores the recording time; tests freeze the provider clock
there so staleness checks give the same answer every day.
