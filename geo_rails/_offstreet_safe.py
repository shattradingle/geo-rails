"""Shared input-validation, path-confinement, SSRF, and image-decode guards."""

from __future__ import annotations

import io
import ipaddress
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image

from ._street_errors import StreetApiError

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_-]+")
_BLOCKED_HOSTS = frozenset({"localhost", "localhost.localdomain", "metadata.google.internal"})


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
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not ip.is_global:
            return False
    if allowed_hosts:
        return any(host == dom or host.endswith(f".{dom}") for dom in allowed_hosts)
    return True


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
