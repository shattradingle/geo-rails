"""Shared input-validation, path-confinement, SSRF, redirect, and image-decode guards."""

from __future__ import annotations

import io
import ipaddress
import math
import re
import socket
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from PIL import Image

from ._street_errors import StreetApiError

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_-]+")
_BLOCKED_HOSTS = frozenset({"localhost", "localhost.localdomain", "metadata.google.internal"})
GEO_HEADERS = {"User-Agent": "geo-rails/0.15 (+https://github.com/shattradingle/geo-rails)"}
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})


def validate_geo(lat: float, lon: float, radius_m: float = 100.0) -> None:
    """Validate finite WGS84 coordinates and positive radius_m."""
    if isinstance(lat, bool) or isinstance(lon, bool) or isinstance(radius_m, bool):
        raise TypeError("lat/lon/radius_m must be numeric, not bool")
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError(f"lat/lon must be finite: {lat},{lon}")
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"lat/lon out of range: {lat},{lon}")
    if not (math.isfinite(radius_m) and radius_m > 0.0):
        raise ValueError(f"radius_m must be positive: {radius_m}")


def safe_float(value: Any) -> float | None:
    """Parse finite float from untrusted API fields; reject bool/None/NaN/inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def safe_stem(value: Any, limit: int = 32, default: str = "item") -> str:
    """Sanitize untrusted IDs/prefixes into a single safe filename stem (no traversal)."""
    cleaned = _SAFE_STEM_RE.sub("_", str(value or "")).strip("._-")[:limit]
    return cleaned or default


def safe_output_path(root: Path, filename: str) -> Path:
    """Ensure target filename resolves strictly inside ``root``."""
    base = root.resolve()
    target = (base / Path(filename).name).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError(f"unsafe output path: {filename!r}")
    return target


def _parse_legacy_ipv4(host: str) -> ipaddress.IPv4Address | None:
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except OSError:
        return None


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return _parse_legacy_ipv4(host)


def is_safe_public_url(url: str, *, allowed_hosts: Sequence[str] = ()) -> bool:
    """Allow only public http(s) URLs; block non-HTTP schemes, localhost, and private IPs."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host in _BLOCKED_HOSTS or host.endswith((".local", ".internal", ".localhost")):
        return False
    ip = _parse_ip_literal(host)
    if ip is not None and not ip.is_global:
        return False
    if allowed_hosts:
        return any(host == dom or host.endswith(f".{dom}") for dom in allowed_hosts)
    return True


def _call_get(http: Any, url: str, headers: dict[str, str], timeout: float, stream: bool) -> Any:
    if isinstance(http, requests.Session):
        return http.get(url, headers=headers, timeout=timeout, allow_redirects=False, stream=stream)
    return http.get(url, headers=headers, timeout=timeout)


def _read_bounded_bytes(resp: Any, max_bytes: int | None) -> bytes:
    headers = getattr(resp, "headers", None)
    if max_bytes is not None and isinstance(headers, Mapping):
        clen = safe_float(headers.get("Content-Length") or headers.get("content-length"))
        if clen is not None and clen > max_bytes:
            return b""
    iter_content = getattr(resp, "iter_content", None)
    if max_bytes is not None and callable(iter_content):
        chunks: list[bytes] = []
        total = 0
        for chunk in iter_content(65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                return b""
            chunks.append(chunk)
        return b"".join(chunks)
    raw = getattr(resp, "content", b"")
    if max_bytes is not None and len(raw) > max_bytes:
        return b""
    return raw


def safe_get(
    http: Any, url: str, *, headers: dict[str, str] | None = None,
    timeout: float = 15.0, allowed_hosts: Sequence[str] = (),
    max_bytes: int | None = None, max_redirects: int = 5,
) -> tuple[Any, bytes]:
    """Perform a redirect-validated, optionally size-bounded public HTTP GET."""
    current = url
    hdrs = headers or GEO_HEADERS
    for _ in range(max_redirects + 1):
        if not is_safe_public_url(current, allowed_hosts=allowed_hosts):
            raise ValueError(f"unsafe URL blocked: {current!r}")
        resp = _call_get(http, current, hdrs, timeout, stream=max_bytes is not None)
        status = int(getattr(resp, "status_code", 200))
        resp_hdrs = getattr(resp, "headers", None)
        loc = resp_hdrs.get("Location") or resp_hdrs.get("location") if isinstance(resp_hdrs, Mapping) else None
        if status in _REDIRECT_CODES and isinstance(loc, str) and loc.strip():
            close = getattr(resp, "close", None)
            if callable(close):
                close()
            current = urljoin(current, loc.strip())
            continue
        resp.raise_for_status()
        raw = _read_bounded_bytes(resp, max_bytes)
        close = getattr(resp, "close", None)
        if callable(close) and max_bytes is not None:
            close()
        return resp, raw
    raise ValueError(f"too many redirects fetching {url!r}")


def decode_image_bytes(raw: bytes) -> Image.Image:
    """Decode raw JPEG/PNG/HEIC bytes safely, catching decompression bombs."""
    if not raw:
        raise StreetApiError("empty image payload")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (OSError, Image.DecompressionBombError, ValueError) as exc:
        raise StreetApiError(f"cannot decode image bytes: {exc}") from exc
    return image.convert("RGB")
