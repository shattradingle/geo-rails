"""Two-to-three ray camera triangulation in a local ENU plane.

Absolute camera-to-landmark bearings intersect directly.  Pixel-only rays carry
relative azimuths, so a heading grid plus weighted line intersection recovers the
camera pose; a forward+ray penalty rejects the mirrored/behind solution.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_M_PER_DEG_LAT = 110_574.0
_M_PER_DEG_LON = 111_320.0
MIN_CROSSING_DEG = 12.0
_MIN_ERROR_M = 4.0


@dataclass(frozen=True)
class BearingRay:
    name: str
    px: float
    py: float
    lat: float
    lon: float
    bearing_deg: float | None = None


@dataclass(frozen=True)
class _Plane:
    lat0: float
    lon0: float
    kx: float
    points: tuple[tuple[float, float], ...]


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"ray {field} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"ray {field} must be finite")
    return number


def _ray(raw: object) -> BearingRay:
    if isinstance(raw, BearingRay):
        return raw
    if isinstance(raw, dict):
        try:
            name, px, py = raw["name"], raw["px"], raw["py"]
            lat, lon = raw["lat"], raw["lon"]
        except KeyError as exc:
            raise ValueError(f"ray missing {exc.args[0]}") from exc
        bearing = raw.get("bearing_deg")
    elif isinstance(raw, tuple | list) and len(raw) in (5, 6):
        name, px, py, lat, lon = raw[:5]
        bearing = raw[5] if len(raw) == 6 else None
    else:
        raise TypeError("ray must be a mapping or a 5/6-tuple")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("ray name must be non-blank text")
    latv, lonv = _finite(lat, "lat"), _finite(lon, "lon")
    if not -90.0 <= latv <= 90.0 or not -180.0 <= lonv <= 180.0:
        raise ValueError(f"ray {name!r} lat/lon out of range")
    bearing_deg = None if bearing is None else _finite(bearing, "bearing_deg") % 360.0
    return BearingRay(name.strip(), _finite(px, "px"), _finite(py, "py"),
                      latv, lonv, bearing_deg)


def _coerce(rays: Sequence[object]) -> list[BearingRay]:
    rows = [_ray(raw) for raw in rays]
    if not 2 <= len(rows) <= 3:
        raise ValueError("triangulation needs 2 or 3 rays")
    explicit = [row.bearing_deg is not None for row in rows]
    if any(explicit) and not all(explicit):
        raise ValueError("mix not allowed: give bearing_deg on every ray or none")
    return rows


def _plane(rows: list[BearingRay]) -> _Plane:
    lat0 = sum(row.lat for row in rows) / len(rows)
    lon0 = sum(row.lon for row in rows) / len(rows)
    kx = _M_PER_DEG_LON * math.cos(math.radians(lat0))
    points = tuple(((row.lon - lon0) * kx, (row.lat - lat0) * _M_PER_DEG_LAT)
                   for row in rows)
    return _Plane(lat0, lon0, kx, points)


def _offsets(rows: list[BearingRay], img_w: int, hfov_deg: float) -> list[float]:
    focal = (img_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return [math.degrees(math.atan2(row.px - img_w / 2.0, focal)) for row in rows]


def _crossing(bearings: Sequence[float]) -> float:
    """Largest pair crossing angle; all-parallel ray sets fall below 12 deg."""
    best = 0.0
    for i, first in enumerate(bearings):
        for second in bearings[i + 1:]:
            raw = abs(first - second) % 180.0
            best = max(best, min(raw, 180.0 - raw))
    return best


def _directions(bearings: Sequence[float]) -> list[tuple[float, float]]:
    return [(math.sin(math.radians(b)), math.cos(math.radians(b)))
            for b in bearings]


def _intersect(points: Sequence[tuple[float, float]],
               bearings: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares intersection of oriented lines through points."""
    matrix, rhs = [], []
    for (east, north), (de, dn) in zip(points, _directions(bearings), strict=True):
        matrix.append([dn, -de])
        rhs.append(dn * east - de * north)
    solution, _residuals, rank, _sv = np.linalg.lstsq(
        np.asarray(matrix, dtype=float), np.asarray(rhs, dtype=float), rcond=None)
    if rank < 2:
        raise ValueError("rays are parallel; cannot intersect")
    gaps = np.array([
        abs(dn * (solution[0] - east) - de * (solution[1] - north))
        for (east, north), (de, dn) in zip(points, _directions(bearings),
                                           strict=True)
    ])
    return solution, gaps


def _behind(points: Sequence[tuple[float, float]],
            bearings: Sequence[float], centre: np.ndarray) -> float:
    """Penalty for landmarks behind the camera; rejects mirrored resections."""
    penalty = 0.0
    for (east, north), (de, dn) in zip(points, _directions(bearings), strict=True):
        along = (east - centre[0]) * de + (north - centre[1]) * dn
        if along < 0.0:
            penalty += along * along
    return penalty


def _grid_cost(points, offsets, heading: float) -> float:
    bearings = [(heading + offset) % 360.0 for offset in offsets]
    try:
        centre, gaps = _intersect(points, bearings)
    except ValueError:
        return math.inf
    return float(np.sum(gaps * gaps) + 1e6 * _behind(points, bearings, centre))


def _pixel_heading(points, offsets) -> float:
    """Coarse-to-fine heading search; pixel rays are relative azimuths."""
    best_heading, best_cost = 0.0, math.inf
    for step in (0.25, 0.02):
        start = best_heading - 0.5 if step < 0.25 else 0.0
        stop = best_heading + 0.5 if step < 0.25 else 360.0
        count = max(1, int(round((stop - start) / step)))
        for index in range(count):
            heading = (start + index * step) % 360.0
            cost = _grid_cost(points, offsets, heading)
            if cost < best_cost:
                best_heading, best_cost = heading, cost
    return best_heading


def _circular_mean(values: Sequence[float]) -> float:
    sines = sum(math.sin(math.radians(value)) for value in values)
    cosines = sum(math.cos(math.radians(value)) for value in values)
    return math.degrees(math.atan2(sines, cosines)) % 360.0


def _finish(rows, plane, bearings, centre, heading, crossing) -> dict:
    gaps = []
    for (east, north), bearing in zip(plane.points, bearings, strict=True):
        de, dn = math.sin(math.radians(bearing)), math.cos(math.radians(bearing))
        gap = abs(dn * (centre[0] - east) - de * (centre[1] - north))
        gaps.append(gap)
    rms = float(np.sqrt(np.mean(np.square(gaps))))
    return {
        "lat": round(float(plane.lat0 + centre[1] / _M_PER_DEG_LAT), 7),
        "lon": round(float(plane.lon0 + centre[0] / plane.kx), 7),
        "heading_deg": round(float(heading % 360.0), 2),
        "error_radius_m": round(float(max(_MIN_ERROR_M, 2.0 * rms)), 2),
        "crossing_deg": round(float(crossing), 2),
        "rms_residual_m": round(float(rms), 2),
        "ray_count": len(rows),
        "landmarks": [row.name for row in rows],
        "residuals_m": {row.name: round(float(gap), 2)
                        for row, gap in zip(rows, gaps, strict=True)},
    }


def triangulate_bearings(rays: Sequence[object], img_w: int, img_h: int,
                         hfov_deg: float = 60.0) -> dict:
    """Recover camera (lat, lon, heading, radius) from 2-3 landmark rays.

    Two rays need absolute bearing_deg.  Pixel-only rays are relative azimuths,
    so three are required to pin the unknown heading.
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError("image dimensions must be positive")
    if not 5.0 <= hfov_deg <= 170.0:
        raise ValueError("hfov_deg must be in 5..170")
    rows = _coerce(rays)
    plane = _plane(rows)
    offsets = _offsets(rows, img_w, hfov_deg)
    if rows[0].bearing_deg is not None:
        bearings = [row.bearing_deg % 360.0 for row in rows]
        crossing = _crossing(bearings)
        if crossing < MIN_CROSSING_DEG:
            raise ValueError(f"rays too collinear: crossing {crossing:.1f} deg")
        centre, _gaps = _intersect(plane.points, bearings)
        heading = _circular_mean([bearing - offset
                                  for bearing, offset in zip(bearings, offsets,
                                                             strict=True)])
        return _finish(rows, plane, bearings, centre, heading, crossing)
    if len(rows) < 3:
        raise ValueError("2 pixel rays are ambiguous; give bearing_deg")
    crossing = _crossing(offsets)
    if crossing < MIN_CROSSING_DEG:
        raise ValueError(f"rays too collinear: crossing {crossing:.1f} deg")
    heading = _pixel_heading(plane.points, offsets)
    bearings = [(heading + offset) % 360.0 for offset in offsets]
    centre, _gaps = _intersect(plane.points, bearings)
    return _finish(rows, plane, bearings, centre, heading, crossing)
