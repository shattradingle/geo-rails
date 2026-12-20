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
from ._overpass_excl import MAX_EXCLUSIONS, build_exclusion_ql
from ._overpass_ql import TagExpression, TagPart, parse_expression

__all__ = ["IntersectError", "SpatialHit", "TagExpression", "TagPart", "build_query",
           "parse_expression", "query_spatial_intersection"]

Fetch = Callable[[str, str, float], tuple[int, bytes, float]]

MIRRORS = tuple(url for _, url in overpass.MIRRORS)

UA = "geo-rails/0.1 (spatial intersection; contact: local operator)"


class IntersectError(RuntimeError):
    """Every mirror failed or the Overpass payload was unusable."""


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


def _validate(
    anchor_lat: float, anchor_lon: float, features: Sequence[str], within_m: float,
    min_km: float, max_km: float, bearing_deg: float | None,
    bearing_tol_deg: float, limit: int, exclude: Sequence[str] = (),
    exclude_m: float | None = None,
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
    if len(exclude) > MAX_EXCLUSIONS:
        raise ValueError(f"at most {MAX_EXCLUSIONS} exclusions allowed: got {len(exclude)}")
    if exclude_m is not None and (not math.isfinite(exclude_m) or exclude_m <= 0.0):
        raise ValueError(f"exclude_m must be positive: {exclude_m}")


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
    *,
    exclude: Sequence[str] = (),
    exclude_m: float | None = None,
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
    if exclude:
        # Subtraction needs a named set, so the anchor set is materialised first.
        radius = within_m if exclude_m is None else exclude_m
        lines.append(f"nwr.a{checks}->.cand;")
        lines.append(build_exclusion_ql(exclude, radius))
        lines.append("nwr.cand;")
    else:
        lines.append(f"nwr.a{checks};")
    lines.append("out center 200;")
    return "".join(lines)


def http_fetch(url: str, query: str, timeout: float) -> tuple[int, bytes, float]:
    started = time.monotonic()
    resp = requests.get(
        url, params={"data": query}, headers={"User-Agent": UA},
        timeout=(min(5.0, timeout), timeout),
    )
    return resp.status_code, resp.content, time.monotonic() - started


def _fetch_candidates(
    query: str, timeout: float, fetch: Fetch, mirrors: Sequence[str],
) -> list[overpass.Candidate]:
    failures: list[str] = []
    deadline = time.monotonic() + timeout * 1.5
    for url in mirrors:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            failures.append(f"{url}: skipped (total deadline {timeout * 1.5:.0f}s exceeded)")
            continue
        attempt_timeout = min(timeout, remaining)
        try:
            status, body, _ = fetch(url, query, attempt_timeout)
        except requests.Timeout:
            failures.append(f"{url}: timeout>{attempt_timeout:.0f}s")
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
    exclude: Sequence[str] = (),
    exclude_m: float | None = None,
    *,
    fetch: Fetch | None = None,
    mirrors: Sequence[str] = MIRRORS,
) -> dict[str, object]:
    """Intersect OSM features around an anchor and filter by annulus/bearing.

    ``exclude`` subtracts contradicting features from the hit set before the
    annulus/bearing filters ever see them.
    """
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(f"timeout must be positive: {timeout}")
    _validate(anchor_lat, anchor_lon, features, within_m, min_km, max_km,
              bearing_deg, bearing_tol_deg, limit, exclude, exclude_m)
    query = build_query(anchor_lat, anchor_lon, features, within_m, max_km, timeout,
                        exclude=exclude, exclude_m=exclude_m)
    candidates = _fetch_candidates(query, timeout, fetch or http_fetch, mirrors)
    hits = _filter_hits(anchor_lat, anchor_lon, candidates, min_km, max_km,
                        bearing_deg, bearing_tol_deg)
    hits.sort(key=lambda hit: _sort_key(hit, bearing_deg))
    capped = hits[:limit]
    return {"ok": True, "count": len(capped),
            "hits": [hit.to_dict() for hit in capped], "query": query}

