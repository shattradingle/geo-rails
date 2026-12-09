"""3D OSM building facade sun and dish filter (pure geometry core).

A facade can only be sunlit when its outward normal faces the sun, and only walls
whose normal looks at a geostationary slot can carry a dish.  Parsing, winding and
shading math live in :mod:`geo_rails._facade_geom`; the Overpass/OSM fetch lives in
:mod:`geo_rails._facade_osm`, so this core never touches the network.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ._facade_geom import (
    FRONT_MIN_COS,
    METERS_PER_DEG_LAT,
    METERS_PER_DEG_LON,
    MIN_AREA_M2,
    FacadeWay,
    facing_deviation_deg,
    in_targets,
    local_xy,
    occluders_m,
    outward_az,
    parse_facade_elements,
    parse_targets,
    signed_area_m2,
)

__all__ = [
    "FacadeSegment",
    "FacadeWay",
    "filter_building_facades",
    "parse_facade_elements",
]

# Alignment is bucketed so a 3-degree miss does not outrank a much wider wall.
ALIGN_BUCKET_DEG = 15.0
# Distance is bucketed too: inside 40 m of the observer beats any wall further out.
DISTANCE_BUCKET_M = 40.0


@dataclass(frozen=True)
class FacadeSegment:
    way_id: int
    name: str
    normal_deg: float
    length_m: float
    lat: float
    lon: float
    height_m: float
    facing_dev_deg: float
    dist_m: float
    occluders_m: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "way_id": self.way_id,
            "name": self.name,
            "normal_deg": round(self.normal_deg, 1),
            "facing_dev_deg": round(self.facing_dev_deg, 1),
            "length_m": round(self.length_m, 1),
            "lat": round(self.lat, 6),
            "lon": round(self.lon, 6),
            "height_m": round(self.height_m, 1),
            "dist_m": round(self.dist_m, 1),
            "occluded": bool(self.occluders_m),
            "occluders_m": [round(value, 1) for value in self.occluders_m],
        }


@dataclass(frozen=True)
class _SegmentSpec:
    """Everything one facade pass needs to know about the request."""

    targets: tuple[tuple[float, float], ...]
    sun_az_deg: float | None
    sun_el_deg: float | None
    min_edge_m: float
    centroid: tuple[float, float]
    ref_xy: tuple[float, float]
    radius_m: float | None


def _way_segments(
    way: FacadeWay, xy: Sequence[tuple[float, float]], spec: _SegmentSpec,
    polygons: Sequence[tuple[int, Sequence[tuple[float, float]], float]],
) -> list[FacadeSegment]:
    """Segments of one building that face the sun and the requested normals."""
    area = signed_area_m2(xy)
    if abs(area) < MIN_AREA_M2:
        return []
    sign = 1.0 if area > 0.0 else -1.0
    west = METERS_PER_DEG_LON * math.cos(math.radians(spec.centroid[0]))
    segments: list[FacadeSegment] = []
    for index, start in enumerate(xy):
        end = xy[(index + 1) % len(xy)]
        normal_deg, length_m = outward_az(start, end, sign)
        if length_m < spec.min_edge_m:
            continue
        if spec.targets and not in_targets(normal_deg, spec.targets):
            continue
        facing_deg = normal_deg if spec.sun_az_deg is None else spec.sun_az_deg
        if math.cos(math.radians(facing_deg - normal_deg)) <= FRONT_MIN_COS:
            continue
        midpoint = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
        dist_m = math.hypot(
            midpoint[0] - spec.ref_xy[0], midpoint[1] - spec.ref_xy[1]
        )
        if spec.radius_m is not None and dist_m > spec.radius_m:
            continue
        direction = (math.sin(math.radians(facing_deg)), math.cos(math.radians(facing_deg)))
        occluders = occluders_m(
            midpoint, direction, polygons, way.osm_id, way.height_m / 2.0,
            spec.sun_el_deg,
        )
        segments.append(FacadeSegment(
            way.osm_id, way.name, normal_deg, length_m,
            spec.centroid[0] + midpoint[1] / METERS_PER_DEG_LAT,
            spec.centroid[1] + midpoint[0] / west,
            way.height_m,
            facing_deviation_deg(normal_deg, spec.targets, spec.sun_az_deg),
            dist_m, occluders,
        ))
    return segments


def _rank_key(segment: FacadeSegment) -> tuple[bool, int, int, float, int]:
    """Unoccluded, then normal alignment, then nearness, then the widest wall."""
    return (
        bool(segment.occluders_m),
        int(segment.facing_dev_deg // ALIGN_BUCKET_DEG),
        int(segment.dist_m // DISTANCE_BUCKET_M),
        -segment.length_m,
        segment.way_id,
    )


def _check_number(name: str, value: object, low: float, high: float) -> float:
    """Reject bool/NaN/out-of-range at the boundary; geometry never sees them."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be numeric: {value!r}")
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be finite in [{low}, {high}]: {value!r}")
    return number


def _check_ref_point(ref_point: object) -> tuple[float, float] | None:
    if ref_point is None:
        return None
    if not isinstance(ref_point, (tuple, list)) or len(ref_point) != 2:
        raise TypeError(f"ref_point must be a (lat, lon) pair: {ref_point!r}")
    return (
        _check_number("ref_point lat", ref_point[0], -90.0, 90.0),
        _check_number("ref_point lon", ref_point[1], -180.0, 180.0),
    )


def _check_request(
    min_edge_m: object, max_results: object, sun_az_deg: object, sun_el_deg: object,
    radius_m: object, ref_point: object,
) -> tuple[float, int, float | None, float | None, float | None, tuple[float, float] | None]:
    if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results <= 0:
        raise ValueError(f"max_results must be a positive integer: {max_results!r}")
    edge = _check_number("min_edge_m", min_edge_m, 1e-9, 1e6)
    az = None if sun_az_deg is None else _check_number("sun_az_deg", sun_az_deg, 0.0, 360.0)
    # A sun below the horizon or a NaN elevation would silently flip the 3D shade test.
    el = None if sun_el_deg is None else _check_number("sun_el_deg", sun_el_deg, -90.0, 90.0)
    radius = None if radius_m is None else _check_number("radius_m", radius_m, 1e-9, 1e6)
    return edge, int(max_results), az, el, radius, _check_ref_point(ref_point)


def filter_building_facades(
    elements: Sequence[object],
    target_normals: Sequence[tuple[float, float]] | None = None,
    sun_az_deg: float | None = None,
    min_edge_m: float = 5.0,
    max_results: int = 25,
    *,
    sun_el_deg: float | None = None,
    ref_point: tuple[float, float] | None = None,
    radius_m: float | None = None,
    dedupe_ways: bool = True,
) -> list[dict[str, Any]]:
    """Rank facade segments by outward normal, sun facing and 3D neighbour shade.

    ``sun_el_deg`` sharpens the occlusion test: a neighbour blocks only when it is
    taller than the sampled facade height plus the sun ray rise over the gap.
    ``ref_point`` is the observer (``lat, lon``): ``dist_m`` and the ``radius_m``
    cut are measured from it, and one building yields one segment so a long
    terraced block cannot flood the answer with its own sides.
    """
    edge, limit, az, el, radius, observer = _check_request(
        min_edge_m, max_results, sun_az_deg, sun_el_deg, radius_m, ref_point
    )
    targets = parse_targets(target_normals)
    ways = parse_facade_elements(elements)
    if not ways:
        return []
    lats = [lat for way in ways for lat, _lon in way.nodes]
    lons = [lon for way in ways for _lat, lon in way.nodes]
    centroid = (sum(lats) / len(lats), sum(lons) / len(lons))
    query = observer or centroid
    ref_xy = local_xy((query,), centroid)[0]
    frames = {way.osm_id: local_xy(way.nodes, centroid) for way in ways}
    polygons = tuple((way.osm_id, frames[way.osm_id], way.height_m) for way in ways)
    spec = _SegmentSpec(targets, az, el, edge, centroid, ref_xy, radius)
    segments: list[FacadeSegment] = []
    for way in ways:
        segments.extend(_way_segments(way, frames[way.osm_id], spec, polygons))
    segments.sort(key=_rank_key)
    if dedupe_ways:
        segments = _best_per_way(segments)
    return [segment.to_dict() for segment in segments[:limit]]


def _best_per_way(segments: Sequence[FacadeSegment]) -> list[FacadeSegment]:
    """One segment per building: the first one in rank order wins."""
    best: dict[int, FacadeSegment] = {}
    for segment in segments:
        best.setdefault(segment.way_id, segment)
    return list(best.values())
