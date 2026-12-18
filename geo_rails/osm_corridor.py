"""OSM polyline corridor sampling, segment intersection and road-geometry scanning.

Inspired by Oldcircle/geo-sleuth (osm.py) and Bellingcat OSM workflows:
- Uniformly sample points & bearings along OSM railways, power lines or rivers
  for DEM terrain corridor scanning
- Compute exact geometric crossings between two OSM linear feature sets even when
  they do not share an OSM node
- Scan road segments by compass bearing, bend/curve angle (left/right) and
  side-of-road feature constraints (e.g. river on left, bridge ahead)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import geo_math

__all__ = [
    "find_line_intersections",
    "sample_corridor_points",
    "scan_road_geometry",
]

_M_PER_DEG_LAT = math.radians(1.0) * geo_math.EARTH_RADIUS_M
_M_PER_DEG_LON = math.radians(1.0) * geo_math.EARTH_RADIUS_M


def _extract_coords(way: Mapping[str, Any]) -> list[tuple[float, float]]:
    geom = way.get("geometry") or way.get("coords") or ()
    pts: list[tuple[float, float]] = []
    for item in geom:
        if isinstance(item, Mapping) and "lat" in item and "lon" in item:
            lat, lon = float(item["lat"]), float(item["lon"])
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            lat, lon = float(item[0]), float(item[1])
        else:
            continue
        geo_math._validate_latlon(lat, lon)
        pts.append((lat, lon))
    return pts


def sample_corridor_points(
    ways: Sequence[Mapping[str, Any]], *, step_m: float = 400.0
) -> list[dict[str, Any]]:
    """Sample evenly spaced points along OSM polylines for DEM/skyline scans."""
    if not math.isfinite(step_m) or step_m <= 1.0:
        raise ValueError("step_m must be finite and > 1 m")
    samples: list[dict[str, Any]] = []
    for way in ways:
        pts = _extract_coords(way)
        if len(pts) < 2:
            continue
        wid = str(way.get("id") or "")
        carry = 0.0
        for p1, p2 in zip(pts, pts[1:], strict=False):
            seg_len = geo_math.distance_m(p1[0], p1[1], p2[0], p2[1])
            if seg_len < 1e-3:
                continue
            brg = geo_math.bearing_between(p1[0], p1[1], p2[0], p2[1])
            pos = carry
            while pos <= seg_len:
                frac = pos / seg_len
                lat = p1[0] + frac * (p2[0] - p1[0])
                lon = p1[1] + frac * (p2[1] - p1[1])
                samples.append(
                    {
                        "way_id": wid,
                        "lat": round(lat, 6),
                        "lon": round(lon, 6),
                        "bearing_deg": round(brg, 2),
                    }
                )
                pos += step_m
            carry = pos - seg_len
    return samples


def _seg_intersect_2d(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> tuple[float, float] | None:
    dax, day = a2[0] - a1[0], a2[1] - a1[1]
    dbx, dby = b2[0] - b1[0], b2[1] - b1[1]
    denom = dax * dby - day * dbx
    if abs(denom) < 1e-9:
        return None
    dx, dy = b1[0] - a1[0], b1[1] - a1[1]
    t = (dx * dby - dy * dbx) / denom
    u = (dx * day - dy * dax) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return a1[0] + t * dax, a1[1] + t * day
    return None


def _bbox_overlap(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    return not (
        max(a1[0], a2[0]) < min(b1[0], b2[0])
        or max(b1[0], b2[0]) < min(a1[0], a2[0])
        or max(a1[1], a2[1]) < min(b1[1], b2[1])
        or max(b1[1], b2[1]) < min(a1[1], a2[1])
    )


def _collect_segments(
    ways: Sequence[Mapping[str, Any]],
) -> list[tuple[str, tuple[float, float], tuple[float, float]]]:
    segs: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    for way in ways:
        pts = _extract_coords(way)
        wid = str(way.get("id") or "")
        for p1, p2 in zip(pts, pts[1:], strict=False):
            segs.append((wid, p1, p2))
    return segs


def _intersect_geo_pair(
    wid_a: str,
    a1: tuple[float, float],
    a2: tuple[float, float],
    wid_b: str,
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> dict[str, Any] | None:
    if not _bbox_overlap(a1, a2, b1, b2):
        return None
    lat0 = 0.25 * (a1[0] + a2[0] + b1[0] + b2[0])
    lon0 = 0.25 * (a1[1] + a2[1] + b1[1] + b2[1])
    kx = _M_PER_DEG_LON * max(math.cos(math.radians(lat0)), 1e-4)
    hit_xy = _seg_intersect_2d(
        ((a1[1] - lon0) * kx, (a1[0] - lat0) * _M_PER_DEG_LAT),
        ((a2[1] - lon0) * kx, (a2[0] - lat0) * _M_PER_DEG_LAT),
        ((b1[1] - lon0) * kx, (b1[0] - lat0) * _M_PER_DEG_LAT),
        ((b2[1] - lon0) * kx, (b2[0] - lat0) * _M_PER_DEG_LAT),
    )
    if hit_xy is None:
        return None
    hlat = lat0 + hit_xy[1] / _M_PER_DEG_LAT
    hlon = lon0 + hit_xy[0] / kx
    brg_a = geo_math.bearing_between(a1[0], a1[1], a2[0], a2[1])
    brg_b = geo_math.bearing_between(b1[0], b1[1], b2[0], b2[1])
    raw_ang = abs(brg_a - brg_b) % 180.0
    return {
        "lat": round(hlat, 7),
        "lon": round(hlon, 7),
        "way_a": wid_a,
        "way_b": wid_b,
        "crossing_angle_deg": round(min(raw_ang, 180.0 - raw_ang), 2),
    }


def find_line_intersections(
    ways_a: Sequence[Mapping[str, Any]],
    ways_b: Sequence[Mapping[str, Any]],
    *,
    max_results: int = 100,
    dedup_m: float = 15.0,
) -> list[dict[str, Any]]:
    """Find geometric crossing points between two OSM linear feature classes."""
    segs_a, segs_b = _collect_segments(ways_a), _collect_segments(ways_b)
    hits: list[dict[str, Any]] = []
    for wid_a, a1, a2 in segs_a:
        for wid_b, b1, b2 in segs_b:
            hit = _intersect_geo_pair(wid_a, a1, a2, wid_b, b1, b2)
            if hit is None:
                continue
            if any(geo_math.distance_m(hit["lat"], hit["lon"], h["lat"], h["lon"]) < dedup_m for h in hits):
                continue
            hits.append(hit)
            if len(hits) >= max_results:
                return hits
    return hits


def _bearing_matches(
    seg_brg: float, target: float, tol: float, bidirectional: bool
) -> tuple[bool, float]:
    d_fwd = abs((seg_brg - target + 180.0) % 360.0 - 180.0)
    if d_fwd <= tol:
        return True, seg_brg
    if bidirectional:
        rev = (seg_brg + 180.0) % 360.0
        d_rev = abs((rev - target + 180.0) % 360.0 - 180.0)
        if d_rev <= tol:
            return True, rev
    return False, seg_brg


def _signed_turn(b1: float, b2: float) -> float:
    return (b2 - b1 + 180.0) % 360.0 - 180.0


def _feature_side_ok(
    lat: float,
    lon: float,
    travel_brg: float,
    features: Sequence[tuple[float, float]],
    want_side: str,
    max_dist_m: float,
) -> bool:
    for flat, flon in features:
        dist = geo_math.distance_m(lat, lon, flat, flon)
        if dist > max_dist_m or dist < 1.0:
            continue
        fbrg = geo_math.bearing_between(lat, lon, flat, flon)
        rel = _signed_turn(travel_brg, fbrg)
        if want_side == "any":
            return True
        if want_side == "right" and 15.0 <= rel <= 165.0:
            return True
        if want_side == "left" and -165.0 <= rel <= -15.0:
            return True
    return False


def _bend_ok(turn_deg: float, min_bend: float, max_bend: float, direction: str) -> bool:
    mag = abs(turn_deg)
    if not (min_bend <= mag <= max_bend):
        return False
    if direction == "right":
        return turn_deg > 0.0
    if direction == "left":
        return turn_deg < 0.0
    return True


def _segment_turn(brgs: list[float], idx: int, travel_brg: float) -> float:
    seg_brg = brgs[idx]
    reversed_dir = abs((travel_brg - seg_brg + 180.0) % 360.0 - 180.0) > 90.0
    if not reversed_dir and idx + 1 < len(brgs):
        return _signed_turn(seg_brg, brgs[idx + 1])
    if reversed_dir and idx > 0:
        return _signed_turn((seg_brg + 180.0) % 360.0, (brgs[idx - 1] + 180.0) % 360.0)
    return 0.0


@dataclass(frozen=True)
class _RoadScanFilter:
    target_bearing_deg: float
    bearing_tol_deg: float
    bidirectional: bool
    min_bend_deg: float
    max_bend_deg: float
    bend_direction: str
    nearby_features: Sequence[tuple[float, float]] | None
    feature_side: str
    feature_max_dist_m: float


def _scan_one_way(way: Mapping[str, Any], flt: _RoadScanFilter) -> list[dict[str, Any]]:
    pts = _extract_coords(way)
    if len(pts) < 2:
        return []
    wid = str(way.get("id") or "")
    name = str((way.get("tags") or {}).get("name") or "")
    brgs = [geo_math.bearing_between(a[0], a[1], b[0], b[1]) for a, b in zip(pts, pts[1:], strict=False)]
    matched: list[dict[str, Any]] = []
    for i, seg_brg in enumerate(brgs):
        ok, travel_brg = _bearing_matches(
            seg_brg, flt.target_bearing_deg, flt.bearing_tol_deg, flt.bidirectional
        )
        if not ok:
            continue
        turn = _segment_turn(brgs, i, travel_brg)
        if not _bend_ok(turn, flt.min_bend_deg, flt.max_bend_deg, flt.bend_direction):
            continue
        mid_lat = 0.5 * (pts[i][0] + pts[i + 1][0])
        mid_lon = 0.5 * (pts[i][1] + pts[i + 1][1])
        if flt.nearby_features is not None and not _feature_side_ok(
            mid_lat, mid_lon, travel_brg, flt.nearby_features, flt.feature_side, flt.feature_max_dist_m
        ):
            continue
        matched.append(
            {
                "way_id": wid,
                "lat": round(mid_lat, 7),
                "lon": round(mid_lon, 7),
                "travel_bearing_deg": round(travel_brg, 2),
                "next_bend_deg": round(turn, 2),
                "name": name,
            }
        )
    return matched


def scan_road_geometry(
    ways: Sequence[Mapping[str, Any]],
    *,
    target_bearing_deg: float,
    bearing_tol_deg: float = 15.0,
    bidirectional: bool = True,
    min_bend_deg: float = 0.0,
    max_bend_deg: float = 180.0,
    bend_direction: str = "any",
    nearby_features: Sequence[tuple[float, float]] | None = None,
    feature_side: str = "any",
    feature_max_dist_m: float = 200.0,
    max_results: int = 50,
) -> list[dict[str, Any]]:
    """Find OSM road spots matching compass bearing, bend angle and side-of-road features."""
    if bend_direction not in {"any", "left", "right"}:
        raise ValueError("bend_direction must be any/left/right")
    if feature_side not in {"any", "left", "right"}:
        raise ValueError("feature_side must be any/left/right")
    flt = _RoadScanFilter(
        target_bearing_deg, bearing_tol_deg, bidirectional, min_bend_deg,
        max_bend_deg, bend_direction, nearby_features, feature_side, feature_max_dist_m,
    )
    hits: list[dict[str, Any]] = []
    for way in ways:
        hits.extend(_scan_one_way(way, flt))
        if len(hits) >= max_results:
            return hits[:max_results]
    return hits
