# Data Media Machine 4.0 (in development)

Type a place anywhere on Earth and get a 60 to 90 second local report: nearest
live cameras first, then weather, flights and hazards, voiced by Kokoro and cut
to video with LTX-2.5 Distilled on your own GPU. Every data feed is free and
needs no account or key.

**Status:** Sprint 0 of 7 (ground rules and CI). This branch registers no
nodes yet. For the working release, use v3.7 on the `main` branch.

## Development

```
python -m pip install pytest ruff pathspec -r requirements.txt
ruff check .
python scripts/dmm_registry_scan_oracle.py
python -m pytest
```

* `REQUIREMENTS.md` records what v3.7 does and what 4.0 keeps, reworks or drops.
* `legacy_v37/` holds the v3.7 source for reference while it is ported. It is
  not loaded and not shipped.
