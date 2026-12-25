"""Pure spherical-earth helpers shared by sweep, cluster and match code."""

from __future__ import annotations

import math
from collections.abc import Sequence

EARTH_RADIUS_M = 6_371_008.8


def _validate_latlon(lat: float, lon: float) -> None:
    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError(f"lat/lon must be finite: {lat},{lon}")
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        raise ValueError(f"lat/lon out of range: {lat},{lon}")


def bearing_between(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing from point 1 to point 2, degrees clockwise."""
    _validate_latlon(lat1, lon1)
    _validate_latlon(lat2, lon2)
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def step_along_bearing(
    lat: float, lon: float, bearing_deg: float, meters: float = 25.0
) -> tuple[float, float]:
    """Move along a bearing; negative metres walk the opposite way.

    Used to refine the top pins by +/-25 m without re-querying Overpass.
    """
    _validate_latlon(lat, lon)
    if not math.isfinite(bearing_deg) or not math.isfinite(meters):
        raise ValueError("bearing and metres must be finite")
    if abs(meters) > 100_000:
        raise ValueError(f"refinement step too large: {meters} m")
    angular = meters / EARTH_RADIUS_M
    theta = math.radians(bearing_deg)
    p1, l1 = math.radians(lat), math.radians(lon)
    p2 = math.asin(
        math.sin(p1) * math.cos(angular)
        + math.cos(p1) * math.sin(angular) * math.cos(theta)
    )
    l2 = l1 + math.atan2(
        math.sin(theta) * math.sin(angular) * math.cos(p1),
        math.cos(angular) - math.sin(p1) * math.sin(p2),
    )
    lon2 = (math.degrees(l2) + 540.0) % 360.0 - 180.0
    return math.degrees(p2), lon2


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance, including polar and date-line crossings."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dy = math.sin((p2 - p1) / 2)
    dx = math.sin(math.radians(lon2 - lon1) / 2)
    h = dy * dy + math.cos(p1) * math.cos(p2) * dx * dx
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(h, 1.0)))


def merge_angle_intervals(
    values: Sequence[float], step_deg: float,
) -> list[list[float]]:
    """Merge sampled compass angles into intervals, joining the wrap across 0 deg.

    A merged interval that straddles north has a negative lower bound (e.g.
    ``[-5.0, 12.0]``) so callers never have to unwrap two partial ranges.
    """
    if not values:
        return []
    tolerance = step_deg + 1e-9
    ordered = sorted(values)
    merged: list[list[float]] = [[ordered[0], ordered[0]]]
    for value in ordered[1:]:
        if value - merged[-1][1] <= tolerance:
            merged[-1][1] = value
        else:
            merged.append([value, value])
    if (
        len(merged) > 1
        and merged[0][0] <= tolerance
        and merged[-1][1] >= 360.0 - tolerance
    ):
        wrapped = merged.pop()
        merged[0][0] = round(wrapped[0] - 360.0, 2)
    return [[round(low, 2), round(high, 2)] for low, high in merged]
