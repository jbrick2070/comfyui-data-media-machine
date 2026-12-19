"""Gather: call every lane's providers in parallel and return a Bundle.

Each lane tries its providers in order (primary, then fallbacks) and keeps the
first live or stale answer. A lane never raises: every failure becomes an
``unavailable`` lane with a short, path-free reason. A hard overall deadline
caps the whole stage.
"""
from __future__ import annotations

import concurrent.futures as cf

from .contracts import LIVE, STALE, UNAVAILABLE, Bundle, Lane, Location
from .geo import GEONAMES_CREDIT
from .paths import redact
from .providers import base
from .providers.base import unavailable

DEFAULT_DEADLINE_S = 30.0


def _run_lane(lane: str, loc: Location) -> Lane:
    reasons = []
    stale: Lane | None = None
    for prov in base.providers_for(lane):
        if not prov.covers(loc):
            reasons.append(f"{prov.id}: not covered here")
            continue
        try:
            result = prov.fetch(loc)
        except Exception as exc:  # any adapter failure becomes a reason, never a crash
            reasons.append(f"{prov.id}: {redact(str(exc)) or type(exc).__name__}")
            continue
        if result["status"] == LIVE:
            return result
        if result["status"] == STALE and stale is None:
            stale = result
        elif result["status"] == UNAVAILABLE:
            reasons.append(f"{prov.id}: {result['error']}")
    if stale is not None:
        return stale
    return unavailable(lane, "none", "; ".join(reasons)[:300] or "no provider for this lane")


def gather(loc: Location, lanes: list[str] | None = None,
           deadline_s: float = DEFAULT_DEADLINE_S) -> Bundle:
    wanted = lanes or base.lanes()
    results: dict[str, Lane] = {}
    pool = cf.ThreadPoolExecutor(max_workers=max(1, len(wanted)), thread_name_prefix="dmm-gather")
    try:
        futures = {pool.submit(_run_lane, lane, loc): lane for lane in wanted}
        done, pending = cf.wait(futures, timeout=deadline_s)
        for fut in done:
            lane = futures[fut]
            try:
                results[lane] = fut.result()
            except Exception as exc:  # defensive: _run_lane already catches
                results[lane] = unavailable(lane, "none", redact(str(exc)))
        for fut in pending:
            lane = futures[fut]
            results[lane] = unavailable(lane, "none", f"timed out after {int(deadline_s)} s")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    credits = []
    if loc.get("source") == "geonames_bundled" or loc.get("source") == "coordinates":
        credits.append(GEONAMES_CREDIT)
    by_id = {p.id: p for p in base.all_providers()}
    for lane in wanted:
        r = results[lane]
        prov = by_id.get(r["source"])
        if r["status"] != UNAVAILABLE and prov is not None and prov.credit and prov.credit not in credits:
            credits.append(prov.credit)
    ordered = {lane: results[lane] for lane in wanted}
    return Bundle(run_id="", location=loc, lanes=ordered, credits=credits, created_at=base.now())


def summary(bundle: Bundle) -> str:
    """One line per lane, for the node's text output and logs."""
    loc = bundle["location"]
    lines = [f"{loc['name']} ({loc['lat']:.4f}, {loc['lon']:.4f}) {loc['timezone']}"]
    for lane, r in bundle["lanes"].items():
        tail = f" - {r['error']}" if r["error"] else ""
        lines.append(f"  {lane:8} {r['status']:11} {r['source']}{tail}")
    return "\n".join(lines)
