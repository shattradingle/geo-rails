"""Bellingcat-style Overpass spatial intersection within an anchor annulus.

Two or three OSM features are chained with `around:` so a single query collapses
a regional search to a handful of exact coordinates. HTTP is injected for
offline failure-mode tests; filtering and bearing maths stay pure.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import requests

from . import geo_math, overpass

Fetch = Callable[[str, str, float], tuple[int, bytes, float]]

MIRRORS = (
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    overpass.OSM_FR,
    "https://overpass-api.de/api/interpreter",
)

UA = "geo-rails/0.1 (spatial intersection; contact: local operator)"


class IntersectError(RuntimeError):
    """Every mirror failed or the Overpass payload was unusable."""


@dataclass(frozen=True)
class TagPart:
    key: str
    value: str | None

    def ql(self, scope: str = "") -> str:
        # Restrict base element scans to nodes/ways so huge multipolygon relations don't time out Overpass.
        prefix = "nw" if scope else "nwr"
        if self.value is None:
            return f'{prefix}["{self.key}"]{scope}'
        return f'{prefix}["{self.key}"="{self.value}"]{scope}'


@dataclass(frozen=True)
class TagExpression:
    parts: tuple[TagPart, ...]

    def ql(self) -> str:
        return "".join(part.ql() for part in self.parts)

    def union_ql(self, scope: str) -> str:
        if len(self.parts) == 1:
            return self.parts[0].ql(scope)
        body = "".join(f"{part.ql(scope)};" for part in self.parts)
        return f"({body})"


@dataclass(frozen=True)
class SpatialHit:
    lat: float
    lon: float
    km: float
    bearing_deg: float
    tags: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        return {"lat": self.lat, "lon": self.lon, "km": self.km,
                "bearing_deg": self.bearing_deg, "tags": self.tags}


def _safe(text: str, label: str) -> str:
    if not text or '"' in text or "\\" in text:
        raise ValueError(f"unsafe {label}: {text!r}")
    return text


def parse_expression(expression: str) -> TagExpression:
    """Parse `k=v|v2|k2=v3`; bare alternatives inherit the previous key."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError(f"empty feature expression: {expression!r}")
    parts: list[TagPart] = []
    current_key: str | None = None
    for token in expression.split("|"):
        token = token.strip()
        if not token:
            raise ValueError(f"empty alternative in {expression!r}")
        if "=" in token:
            key, value = token.split("=", 1)
            key, value = _safe(key.strip(), "OSM key"), _safe(value.strip(), "value")
            current_key = key
            parts.append(TagPart(key, value))
        elif current_key is not None:
            parts.append(TagPart(current_key, _safe(token, "value")))
        else:
            current_key = _safe(token, "OSM key")
            parts.append(TagPart(current_key, None))
    return TagExpression(tuple(parts))


def _validate(
    anchor_lat: float, anchor_lon: float, features: Sequence[str], within_m: float,
    min_km: float, max_km: float, bearing_deg: float | None,
    bearing_tol_deg: float, limit: int,
) -> None:
    geo_math._validate_latlon(anchor_lat, anchor_lon)
    if not 2 <= len(features) <= 3:
        raise ValueError("features must contain 2 or 3 expressions")
    if not math.isfinite(within_m) or within_m <= 0.0:
        raise ValueError(f"within_m must be positive: {within_m}")
    if not math.isfinite(min_km) or not math.isfinite(max_km):
        raise ValueError("min_km/max_km must be finite")
    if not 0.0 <= min_km <= max_km:
        raise ValueError(f"bad annulus: {min_km}..{max_km}")
    if bearing_deg is not None and not math.isfinite(bearing_deg):
        raise ValueError("bearing_deg must be finite")
    if not math.isfinite(bearing_tol_deg) or not 0.0 <= bearing_tol_deg <= 180.0:
        raise ValueError(f"bearing_tol_deg out of range: {bearing_tol_deg}")
    if not 1 <= limit <= 200:
        raise ValueError(f"limit out of range: {limit}")


def _bbox_header(anchor_lat: float, anchor_lon: float, max_km: float) -> str:
    dlat = max_km / 110.574
    dlon = max_km / (111.320 * max(math.cos(math.radians(anchor_lat)), 0.01))
    s = max(-90.0, anchor_lat - dlat)
    n = min(90.0, anchor_lat + dlat)
    w = max(-180.0, anchor_lon - dlon)
    e = min(180.0, anchor_lon + dlon)
    return f"[bbox:{s:.4f},{w:.4f},{n:.4f},{e:.4f}]"


def build_query(
    anchor_lat: float,
    anchor_lon: float,
    features: Sequence[str],
    within_m: float,
    max_km: float,
    timeout: float,
) -> str:
    """Chain around-filters so the output is only anchors near every feature."""
    expressions = [parse_expression(item) for item in features]
    max_m = int(round(max_km * 1000.0))
    limit_s = max(1, min(60, int(math.ceil(timeout))))
    bbox = _bbox_header(anchor_lat, anchor_lon, max_km)
    lines = [f"[out:json][timeout:{limit_s}]{bbox};"]
    first = expressions[0]
    lines.append(
        f"{first.union_ql(f'(around:{max_m},{anchor_lat},{anchor_lon})')}->.a;"
    )
    names = ["b", "c"]
    for index, expression in enumerate(expressions[1:]):
        name = names[index]
        lines.append(f"{expression.union_ql(f'(around.a:{within_m:.0f})')}->.{name};")
    checks = "".join(f"(around.{name}:{within_m:.0f})" for name in names[: len(expressions) - 1])
    lines.append(f"nwr.a{checks};")
    lines.append("out center 200;")
    return "".join(lines)


def http_fetch(url: str, query: str, timeout: float) -> tuple[int, bytes, float]:
    started = time.monotonic()
    resp = requests.get(
        url, params={"data": query}, headers={"User-Agent": UA}, timeout=(5, timeout)
    )
    return resp.status_code, resp.content, time.monotonic() - started


def _fetch_candidates(
    query: str, timeout: float, fetch: Fetch, mirrors: Sequence[str],
) -> list[overpass.Candidate]:
    failures: list[str] = []
    for url in mirrors:
        try:
            status, body, _ = fetch(url, query, timeout)
        except requests.Timeout:
            failures.append(f"{url}: timeout>{timeout:.0f}s")
            continue
        except requests.RequestException as exc:
            failures.append(f"{url}: {type(exc).__name__}")
            continue
        if status != 200:
            snippet = body[:120].decode("utf-8", "replace").replace("\n", " ").strip()
            failures.append(f"{url}: HTTP {status}: {snippet}")
            continue
        try:
            return overpass.parse_candidates(body)
        except overpass.OverpassParseError as exc:
            failures.append(f"{url}: bad Overpass payload: {exc}")
            continue
    raise IntersectError("overpass mirrors failed: " + "; ".join(failures))


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * geo_math.EARTH_RADIUS_M * math.asin(math.sqrt(a))


def angle_delta_deg(a: float, b: float) -> float:
    """Smallest circular difference between two bearings, 0..180."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _filter_hits(
    anchor_lat: float,
    anchor_lon: float,
    candidates: Sequence[overpass.Candidate],
    min_km: float,
    max_km: float,
    bearing_deg: float | None,
    bearing_tol_deg: float,
) -> list[SpatialHit]:
    hits: list[SpatialHit] = []
    for cand in candidates:
        km = haversine_m(anchor_lat, anchor_lon, cand.lat, cand.lon) / 1000.0
        if not min_km <= km <= max_km:
            continue
        bearing = geo_math.bearing_between(anchor_lat, anchor_lon, cand.lat, cand.lon)
        if bearing_deg is not None and angle_delta_deg(bearing, bearing_deg) > bearing_tol_deg:
            continue
        hits.append(SpatialHit(round(cand.lat, 6), round(cand.lon, 6), round(km, 3),
                               round(bearing, 1), dict(cand.tags)))
    return hits


def _sort_key(hit: SpatialHit, bearing_deg: float | None) -> tuple[float, float]:
    if bearing_deg is None:
        return (hit.km, hit.bearing_deg)
    return (angle_delta_deg(hit.bearing_deg, bearing_deg), hit.km)


def query_spatial_intersection(
    anchor_lat: float,
    anchor_lon: float,
    features: list[str],
    within_m: float = 200.0,
    min_km: float = 0.0,
    max_km: float = 15.0,
    bearing_deg: float | None = None,
    bearing_tol_deg: float = 45.0,
    limit: int = 25,
    timeout: float = 25.0,
    *,
    fetch: Fetch | None = None,
    mirrors: Sequence[str] = MIRRORS,
) -> dict[str, object]:
    """Intersect OSM features around an anchor and filter by annulus/bearing."""
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(f"timeout must be positive: {timeout}")
    _validate(anchor_lat, anchor_lon, features, within_m, min_km, max_km,
              bearing_deg, bearing_tol_deg, limit)
    query = build_query(anchor_lat, anchor_lon, features, within_m, max_km, timeout)
    candidates = _fetch_candidates(query, timeout, fetch or http_fetch, mirrors)
    hits = _filter_hits(anchor_lat, anchor_lon, candidates, min_km, max_km,
                        bearing_deg, bearing_tol_deg)
    hits.sort(key=lambda hit: _sort_key(hit, bearing_deg))
    capped = hits[:limit]
    return {"ok": True, "count": len(capped),
            "hits": [hit.to_dict() for hit in capped], "query": query}

