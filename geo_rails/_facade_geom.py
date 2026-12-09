"""Facade geometry primitives: OSM building parsing, winding, rays and shading.

OSM node order is arbitrary, so outward normals are signed by the shoelace area
in local metres rather than assumed.  Everything here is pure: elements in,
metres and azimuths out.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._offstreet_safe import safe_float

METERS_PER_DEG_LAT = 110_574.0
METERS_PER_DEG_LON = 111_320.0
LEVEL_HEIGHT_M = 3.2
DEFAULT_HEIGHT_M = 10.0
MIN_AREA_M2 = 4.0
FRONT_MIN_COS = 0.05
OCCLUSION_RANGE_M = 60.0
# A ray that enters a neighbour's footprint within a millimetre of the facade
# midpoint is a shared terrace corner, not shade from a building across a gap.
SELF_HIT_EPS_M = 1e-3
# Target window and sun are blended into one deviation: a wall inside the window but
# 46 degrees off the sun is worse than one 20 degrees off, so neither component is
# allowed to flatten the other to zero.
TARGET_DEV_WEIGHT = 0.5
SUN_DEV_WEIGHT = 0.5


@dataclass(frozen=True)
class FacadeWay:
    osm_id: int
    name: str
    nodes: tuple[tuple[float, float], ...]  # (lat, lon)
    height_m: float


@dataclass(frozen=True)
class FacadeQuery:
    """One facade-sun request, validated before any network fetch happens."""

    lat: float
    lon: float
    radius_m: int = 250
    target_normals: Sequence[tuple[float, float]] | None = None
    sun_az_deg: float | None = None
    sun_el_deg: float | None = None
    min_edge_m: float = 5.0
    max_results: int = 25
    timeout: float = 25.0


def way_height_m(tags: Mapping[str, Any]) -> float:
    """Height from ``height`` metres, else ``building:levels`` at 3.2 m per floor."""
    height = safe_float(tags.get("height"))
    if height is not None and height > 0.0:
        return height
    levels = safe_float(tags.get("building:levels"))
    if levels is not None and levels > 0.0:
        return levels * LEVEL_HEIGHT_M
    return DEFAULT_HEIGHT_M


def _node(point: object) -> tuple[float, float]:
    if not isinstance(point, Mapping):
        raise TypeError(f"building node is not an object: {point!r}")
    lat, lon = safe_float(point.get("lat")), safe_float(point.get("lon"))
    if lat is None or lon is None:
        raise ValueError(f"building node has no usable lat/lon: {point!r}")
    return lat, lon


def _osm_id(raw_id: object, fallback: int) -> int:
    """An int OSM id, else a unique negative sentinel so unnamed ways never collide."""
    if isinstance(raw_id, int) and not isinstance(raw_id, bool):
        return raw_id
    return -fallback


def parse_facade_elements(elements: Sequence[object]) -> tuple[FacadeWay, ...]:
    """Parse untrusted Overpass/OSM elements into typed building ways."""
    if isinstance(elements, (str, bytes)):
        raise TypeError("elements must be a sequence of objects, not text")
    ways: list[FacadeWay] = []
    for raw in elements:
        if not isinstance(raw, Mapping):
            raise TypeError(f"OSM element is not an object: {raw!r}")
        if raw.get("type") != "way":
            continue
        geometry = raw.get("geometry")
        if not isinstance(geometry, list) or len(geometry) < 2:
            continue
        tags = raw.get("tags")
        tag_map: Mapping[str, Any] = tags if isinstance(tags, Mapping) else {}
        ways.append(FacadeWay(
            _osm_id(raw.get("id"), len(ways) + 1),
            facade_name(tag_map),
            tuple(_node(point) for point in geometry),
            way_height_m(tag_map),
        ))
    return tuple(ways)


def facade_name(tags: Mapping[str, Any]) -> str:
    """OSM ``name``; unnamed buildings fall back to street plus house number."""
    name = tags.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    parts = [tags.get("addr:street"), tags.get("addr:housenumber")]
    return " ".join(part.strip() for part in parts if isinstance(part, str) and part.strip())


def local_xy(
    nodes: Sequence[tuple[float, float]], ref: tuple[float, float],
) -> list[tuple[float, float]]:
    """Project nodes into local east/north metres around the block reference."""
    west = METERS_PER_DEG_LON * math.cos(math.radians(ref[0]))
    return [((lon - ref[1]) * west, (lat - ref[0]) * METERS_PER_DEG_LAT) for lat, lon in nodes]


def signed_area_m2(xy: Sequence[tuple[float, float]]) -> float:
    """Shoelace area in metres: positive means counter-clockwise winding."""
    total = 0.0
    for index, (x1, y1) in enumerate(xy):
        x2, y2 = xy[(index + 1) % len(xy)]
        total += x1 * y2 - x2 * y1
    return total / 2.0


def outward_az(
    p: tuple[float, float], q: tuple[float, float], sign: float,
) -> tuple[float, float]:
    """Outward normal azimuth and edge length for one segment of a wound polygon."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    length = math.hypot(dx, dy)
    if length <= 0.0:
        return 0.0, 0.0
    east, north = sign * dy / length, -sign * dx / length
    return math.degrees(math.atan2(east, north)) % 360.0, length


def parse_targets(
    target_normals: Sequence[tuple[float, float]] | None,
) -> tuple[tuple[float, float], ...]:
    """Validate facing windows; ``low > high`` means the window wraps north."""
    targets: list[tuple[float, float]] = []
    for pair in target_normals or ():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise TypeError(f"target normal must be a (low, high) pair: {pair!r}")
        low, high = pair[0], pair[1]
        for value in (low, high):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"target normal must be numeric: {value!r}")
            if not math.isfinite(float(value)) or not 0.0 <= float(value) <= 360.0:
                raise ValueError(f"target normal out of range: {value!r}")
        targets.append((float(low), float(high)))
    return tuple(targets)


def in_targets(az_deg: float, targets: Sequence[tuple[float, float]]) -> bool:
    for low, high in targets:
        if low <= high and low <= az_deg <= high:
            return True
        if low > high and (az_deg >= low or az_deg <= high):
            return True
    return False


def _angle_gap_deg(first: float, second: float) -> float:
    gap = abs(first - second) % 360.0
    return min(gap, 360.0 - gap)


def facing_deviation_deg(
    normal_deg: float,
    targets: Sequence[tuple[float, float]],
    sun_az_deg: float | None,
) -> float:
    """Blended degrees off the ideal facing: inside the target window and at the sun.

    Ranking uses this so a dead-on wall is never buried behind a longer wall that
    merely points near the sun, while sun alignment still separates walls that all
    sit inside the same target window.
    """
    target_gap = 0.0
    if targets:
        target_gap = 0.0 if in_targets(normal_deg, targets) else min(
            min(_angle_gap_deg(normal_deg, low), _angle_gap_deg(normal_deg, high))
            for low, high in targets
        )
    if sun_az_deg is None:
        return target_gap
    return (
        TARGET_DEV_WEIGHT * target_gap
        + SUN_DEV_WEIGHT * _angle_gap_deg(normal_deg, sun_az_deg)
    )


def ray_polygon_t(
    origin: tuple[float, float], direction: tuple[float, float],
    polygon: Sequence[tuple[float, float]], max_t: float,
) -> float | None:
    """Nearest distance where the ray enters the polygon, or None if it misses."""
    nearest: float | None = None
    for index, a in enumerate(polygon):
        b = polygon[(index + 1) % len(polygon)]
        ex, ey = b[0] - a[0], b[1] - a[1]
        det = direction[0] * ey - direction[1] * ex
        if abs(det) < 1e-12:
            continue
        ox, oy = a[0] - origin[0], a[1] - origin[1]
        t = (ox * ey - oy * ex) / det
        u = (ox * direction[1] - oy * direction[0]) / det
        if t <= SELF_HIT_EPS_M or t > max_t or not 0.0 <= u <= 1.0:
            continue
        if nearest is None or t < nearest:
            nearest = t
    return nearest


def occluders_m(
    origin: tuple[float, float], direction: tuple[float, float],
    polygons: Sequence[tuple[int, Sequence[tuple[float, float]], float]],
    own_way_id: int, sample_height_m: float, sun_el_deg: float | None,
) -> tuple[float, ...]:
    """Neighbour footprints the sun ray crosses and that are tall enough to shade."""
    rise = math.tan(math.radians(sun_el_deg)) if sun_el_deg is not None else 0.0
    if rise < 0.0:
        # Below-horizon sun casts downward; a neighbour screen is then meaningless.
        rise = 0.0
    hits = [
        distance
        for way_id, polygon, height_m in polygons
        if way_id != own_way_id
        and (distance := ray_polygon_t(origin, direction, polygon, OCCLUSION_RANGE_M))
        is not None
        and height_m > sample_height_m + distance * rise
    ]
    return tuple(sorted(hits))
