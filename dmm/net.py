"""The one place DMM talks to the network.

Every adapter fetches through ``fetch``, which enforces the registry-safety
rules in one spot:

* HTTPS only, and only to hosts on the calling adapter's own allowlist.
* At most 3 redirects, each hop checked against the same allowlist.
* Hosts that resolve to private, loopback, link-local, multicast or reserved
  addresses are refused (when a system proxy resolves names for us, the
  proxy is trusted to do it).
* Responses are capped in size and returned as bytes; callers parse them in
  memory and never hand feed text to a parser as a path or URL.

Tests and the probe script can switch on a replay store: in ``replay`` mode
every response comes from recorded files and no socket is opened; in
``record`` mode live responses are saved for later replays.
"""
from __future__ import annotations

import gzip
import hashlib
import http.client
import ipaddress
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from .version import DMM_VERSION

USER_AGENT = f"DataMediaMachine/{DMM_VERSION} (ComfyUI node pack; open source)"
MAX_REDIRECTS = 3
DEFAULT_MAX_BYTES = 8 * 1024 * 1024
DEFAULT_TIMEOUT = 12.0


class FetchError(Exception):
    """A fetch that failed for a reason worth showing in a lane's error."""

    status: int = 0        # the HTTP status, when there was one


class HostNotAllowed(FetchError):
    pass


@dataclass
class Response:
    url: str
    status: int
    body: bytes
    headers: dict = field(default_factory=dict)
    fetched_at: float = 0.0

    def json(self):
        return json.loads(self.body.decode("utf-8"))

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


# --------------------------------------------------------------------------
# replay store (tests and the probe script)
# --------------------------------------------------------------------------
_replay_dir: Path | None = None
_replay_mode: str = "off"  # "off" | "replay" | "record"


def set_replay(directory: str | Path | None, mode: str = "replay") -> None:
    """Turn the replay store on (``replay`` or ``record``) or off (None)."""
    global _replay_dir, _replay_mode
    if directory is None or mode == "off":
        _replay_dir, _replay_mode = None, "off"
        return
    if mode not in ("replay", "record"):
        raise ValueError("mode must be 'replay' or 'record'")
    _replay_dir, _replay_mode = Path(directory), mode
    _replay_dir.mkdir(parents=True, exist_ok=True)


def replay_key(url: str) -> str:
    """Stable file key for a URL (query parameters sorted)."""
    parts = urllib.parse.urlsplit(url)
    query = urllib.parse.urlencode(sorted(urllib.parse.parse_qsl(parts.query, keep_blank_values=True)))
    canon = urllib.parse.urlunsplit((parts.scheme, parts.netloc.lower(), parts.path, query, ""))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:24]


def _replay_read(url: str) -> Response:
    if _replay_dir is None:
        raise FetchError("replay store is not set")
    key = replay_key(url)
    meta_path = _replay_dir / f"{key}.json"
    if not meta_path.exists():
        raise FetchError("no recorded response for this request (replay mode)")
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    with open(_replay_dir / f"{key}.bin", "rb") as fh:
        body = fh.read()
    if meta.get("status", 200) >= 400:
        raise FetchError(f"HTTP {meta['status']} (recorded)")
    return Response(url=url, status=meta.get("status", 200), body=body,
                    headers=meta.get("headers", {}), fetched_at=meta.get("fetched_at", 0.0))


def _replay_write(url: str, resp: Response, origin: str = "recorded") -> None:
    if _replay_dir is None:
        raise FetchError("replay store is not set")
    key = replay_key(url)
    with open(_replay_dir / f"{key}.bin", "wb") as fh:
        fh.write(resp.body)
    meta = {"url": url, "status": resp.status, "fetched_at": resp.fetched_at,
            "headers": {k: v for k, v in resp.headers.items() if k.lower() in ("content-type", "last-modified")},
            "origin": origin}
    with open(_replay_dir / f"{key}.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, sort_keys=True)


def save_fixture(url: str, body: bytes, status: int = 200, origin: str = "schema",
                 directory: str | Path | None = None) -> None:
    """Write a hand-made fixture for a URL (used where a host cannot be
    reached from the recording machine). ``origin`` says how it was made."""
    global _replay_dir
    saved = _replay_dir
    try:
        if directory is not None:
            _replay_dir = Path(directory)
            _replay_dir.mkdir(parents=True, exist_ok=True)
        _replay_write(url, Response(url=url, status=status, body=body, fetched_at=time.time()), origin)
    finally:
        _replay_dir = saved


# --------------------------------------------------------------------------
# address and host checks
# --------------------------------------------------------------------------
def _proxy_resolves_names() -> bool:
    return bool(urllib.request.getproxies().get("https"))


def _check_address(host: str) -> None:
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        if _proxy_resolves_names():
            return  # the configured proxy resolves names; it owns this check
        raise FetchError(f"cannot resolve {host}") from exc
    for info in infos:
        addr = ipaddress.ip_address(info[4][0])
        if (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast
                or addr.is_reserved or addr.is_unspecified):
            raise HostNotAllowed(f"{host} resolves to a non-public address")


def _check_url(url: str, allowed_hosts: tuple[str, ...]) -> str:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        raise HostNotAllowed("only https is allowed")
    host = (parts.hostname or "").lower()
    if not host or host not in allowed_hosts:
        raise HostNotAllowed(f"host {host or '?'} is not on this adapter's allowlist")
    if parts.username or parts.password:
        raise HostNotAllowed("credentials in URLs are not allowed")
    if parts.port not in (None, 443):
        raise HostNotAllowed("only the default https port is allowed")
    return host


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None  # handled by fetch(), hop by hop


_OPENER = urllib.request.build_opener(_NoRedirect())


def fetch(url: str, *, allowed_hosts: tuple[str, ...] | list[str], timeout: float = DEFAULT_TIMEOUT,
          max_bytes: int = DEFAULT_MAX_BYTES, headers: dict | None = None) -> Response:
    """GET ``url`` under the rules above. Raises FetchError on any failure."""
    allowed = tuple(h.lower() for h in allowed_hosts)
    _check_url(url, allowed)
    if _replay_mode == "replay":
        return _replay_read(url)

    current = url
    for _hop in range(MAX_REDIRECTS + 1):
        host = _check_url(current, allowed)
        _check_address(host)
        req = urllib.request.Request(current, method="GET")  # noqa: S310 -- https and host checked above
        req.add_header("User-Agent", USER_AGENT)
        req.add_header("Accept-Encoding", "gzip")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            raw = _OPENER.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                location = exc.headers.get("Location", "")
                current = urllib.parse.urljoin(current, location)
                continue
            err = FetchError(f"HTTP {exc.code} from {host}")
            err.status = exc.code
            raise err from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            reason = getattr(exc, "reason", exc)
            raise FetchError(f"{host}: {type(reason).__name__}") from exc
        try:
            with raw:
                body = raw.read(max_bytes + 1)
                status = raw.status
                hdrs = {k: v for k, v in raw.headers.items()}
        except (OSError, http.client.HTTPException) as exc:      # the line broke, or fell silent, halfway
            raise FetchError(f"{host}: {type(exc).__name__} while reading the answer") from exc
        if len(body) > max_bytes:
            raise FetchError(f"response from {host} is larger than {max_bytes} bytes")
        if hdrs.get("Content-Encoding", "").lower() == "gzip" or body[:2] == b"\x1f\x8b":
            try:
                body = gzip.decompress(body)
            except (OSError, EOFError, zlib.error) as exc:
                raise FetchError(f"bad gzip body from {host}") from exc
            if len(body) > max_bytes * 4:
                raise FetchError(f"response from {host} is too large once unpacked")
        resp = Response(url=current, status=status, body=body, headers=hdrs, fetched_at=time.time())
        if _replay_mode == "record":
            _replay_write(url, resp)
        return resp
    raise FetchError(f"more than {MAX_REDIRECTS} redirects")


def fetch_json(url: str, **kwargs):
    resp = fetch(url, **kwargs)
    try:
        return resp.json(), resp
    except (ValueError, UnicodeDecodeError) as exc:
        raise FetchError("response was not valid JSON") from exc
