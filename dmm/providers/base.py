"""Provider registry: every data and camera source is one adapter class with a
fixed interface, registered under a lane. Adding a country's feed is one file.

A data adapter implements ``covers(loc)`` and ``fetch(loc) -> Lane``.
A camera adapter (Sprint 2) implements ``list_near(lat, lon, radius_km)`` and
``fetch_frame(camera_id)``.

Adapters only reach the hosts in their own ``hosts`` tuple; ``self.get_json``
and ``self.get_bytes`` pass that tuple to dmm.net.fetch on every call.
"""
from __future__ import annotations

import time
from typing import ClassVar

from .. import net
from ..contracts import LIVE, STALE, UNAVAILABLE, Lane, Location


_clock = time.time


def now() -> float:
    """Current time for staleness and time windows (tests can freeze it)."""
    return _clock()


def set_clock_for_tests(fn=None) -> None:
    global _clock
    _clock = fn or time.time


#: Answers that mean "ask again in a moment", and how long to wait before the one retry.
BUSY = (429, 502, 503, 504)
RETRY_AFTER_S = 1.5


class Provider:
    id: ClassVar[str] = ""
    lane: ClassVar[str] = ""
    hosts: ClassVar[tuple[str, ...]] = ()
    credit: ClassVar[str] = ""        # on-screen credit owed when used ("" = none)
    max_age_s: ClassVar[float] = 3 * 3600  # older observations are marked stale
    timeout_s: ClassVar[float] = 10.0
    extra_headers: ClassVar[dict] = {}

    def covers(self, loc: Location) -> bool:  # noqa: ARG002 -- default: everywhere
        return True

    def fetch(self, loc: Location) -> Lane:
        raise NotImplementedError

    # ---- helpers for adapters ----
    def get_json(self, url: str, **kwargs):
        headers = dict(self.extra_headers)
        headers.update(kwargs.pop("headers", {}) or {})
        kwargs.setdefault("timeout", self.timeout_s)
        try:
            return net.fetch_json(url, allowed_hosts=self.hosts, headers=headers, **kwargs)[0]
        except net.FetchError as exc:
            if exc.status not in BUSY:
                raise
        time.sleep(RETRY_AFTER_S)         # one more try, then the next provider
        return net.fetch_json(url, allowed_hosts=self.hosts, headers=headers, **kwargs)[0]

    def get_bytes(self, url: str, **kwargs) -> bytes:
        headers = dict(self.extra_headers)
        headers.update(kwargs.pop("headers", {}) or {})
        return net.fetch(url, allowed_hosts=self.hosts, timeout=kwargs.pop("timeout", self.timeout_s),
                         headers=headers, **kwargs).body

    def make_lane(self, data: dict, observed_at: float | None) -> Lane:
        t = now()
        status = LIVE
        error = ""
        if observed_at is not None and t - observed_at > self.max_age_s:
            status, error = STALE, f"observation is {int((t - observed_at) / 60)} minutes old"
        return Lane(lane=self.lane, status=status, source=self.id, fetched_at=t,
                    observed_at=observed_at, data=data, error=error)


def unavailable(lane: str, source: str, error: str) -> Lane:
    return Lane(lane=lane, status=UNAVAILABLE, source=source, fetched_at=now(),
                observed_at=None, data={}, error=error)


#: lane -> ordered providers (primary first)
_REGISTRY: dict[str, list[Provider]] = {}


def register(cls: type[Provider]) -> type[Provider]:
    if not cls.id or not cls.lane or not cls.hosts:
        raise ValueError(f"{cls.__name__} must set id, lane and hosts")
    _REGISTRY.setdefault(cls.lane, []).append(cls())
    return cls


def providers_for(lane: str) -> list[Provider]:
    _ensure_loaded()
    return list(_REGISTRY.get(lane, []))


def lanes() -> list[str]:
    _ensure_loaded()
    return list(_REGISTRY)


def all_providers() -> list[Provider]:
    _ensure_loaded()
    return [p for ps in _REGISTRY.values() for p in ps]


_loaded = False


def _ensure_loaded() -> None:
    global _loaded
    if not _loaded:
        _loaded = True
        from . import feeds  # noqa: F401 -- registers the data adapters
