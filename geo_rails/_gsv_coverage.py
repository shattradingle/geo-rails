"""Street View coverage tile lookup + legacy ggpht thumbnail fallback.

The Maps web client draws coverage from ``photometa/ac/v1`` z17 tiles. Checking
one tile before a metadata lookup avoids spending lookups on parks/water. Parsing
is pure so a changed/blocked reply can never be mistaken for "no coverage".
"""

from __future__ import annotations

import json
import math
from typing import Any

import requests

TIMEOUT = 15.0
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
)
COVERAGE_URL = (
    "https://www.google.com/maps/photometa/ac/v1"
    "?pb=!1m1!1smaps_sv.tactile!6m3!1i{x}!2i{y}!3i17!8b1"
)
GGPHT_URL = (
    "https://geo0.ggpht.com/cbk?cb_client=maps_sv.tactile&output=thumbnail"
    "&ll={lat},{lon}&w={w}&h={h}&yaw={yaw}&pitch={pitch:.0f}"
)


def tile_xy(lat: float, lon: float, zoom: int = 17) -> tuple[int, int]:
    """Web-Mercator tile containing lat/lon, clamped at the poles."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError(f"non-finite coordinate: {lat},{lon}")
    n = 2**zoom
    lat = max(min(lat, 85.05112878), -85.05112878)
    rad = math.radians(lat)
    x = int((lon + 180.0) / 360.0 * n) % n
    y = int((1.0 - math.asinh(math.tan(rad)) / math.pi) / 2.0 * n)
    return x, max(0, min(n - 1, y))


def parse_coverage(text: str) -> bool | None:
    """True/False for an answer; None when the reply is unreadable."""
    body = text.strip()
    if body.startswith(")]}'"):
        body = body.partition("\n")[2] or ""
    if not body.startswith("["):
        return None
    try:
        payload: Any = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, list) or len(payload) < 2:
        return None
    tile = payload[1]
    if tile is None:
        return False
    if not isinstance(tile, list):
        return None
    rows = tile[1] if len(tile) > 1 else None
    if rows is None:
        return False
    return bool(rows) if isinstance(rows, list) else None


def coverage_available(
    session: requests.Session, lat: float, lon: float
) -> bool | None:
    """One z17 tile pre-check; None means unknown, so callers should proceed."""
    x, y = tile_xy(lat, lon)
    try:
        reply = session.get(
            COVERAGE_URL.format(x=x, y=y),
            headers={"User-Agent": UA},
            timeout=TIMEOUT,
        )
        reply.raise_for_status()
    except requests.RequestException:
        return None
    return parse_coverage(reply.text)


def ggpht_url(lat: float, lon: float, heading: float, w: int, h: int, *,
              pitch: float = 0.0) -> str:
    return GGPHT_URL.format(lat=lat, lon=lon, yaw=heading % 360.0, w=w, h=h,
                            pitch=pitch)


def ggpht_headers() -> dict[str, str]:
    return {
        "Origin": "https://www.google.com",
        "Referer": "https://www.google.com/",
        "User-Agent": UA,
    }
