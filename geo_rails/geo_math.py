"""Pure spherical-earth helpers shared by sweep, cluster and match code."""

from __future__ import annotations

import math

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
    """Fast local planar distance; accurate enough under a few km."""
    dx = (lon2 - lon1) * 111_320.0 * math.cos(math.radians((lat1 + lat2) / 2))
    dy = (lat2 - lat1) * 110_574.0
    return math.hypot(dx, dy)
