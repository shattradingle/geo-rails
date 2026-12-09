"""Geostationary satellite dish physics: azimuth, elevation and LNB skew.

A dish is a compass bolted to a wall: the fixed orbital slot it points at rules
out whole latitude bands and wall orientations.  Pure spherical GEO geometry --
no network, no image I/O, no duplicated solar math.

Wall convention, used by every function below: standing outside an exterior wall
whose outward normal is ``N``, the wall runs to the **right** at ``(N - 90) % 360``
and to the **left** at ``(N + 90) % 360``.  For a wall facing South (``N = 180``)
that puts right on the East and left on the West.  A satellite's wall offset is
``signed(az - N)``: positive means it sits toward the left edge of the wall.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .geo_math import merge_angle_intervals

EARTH_RADIUS_KM = 6378.137
GEO_RADIUS_KM = 42164.17
K_RATIO = EARTH_RADIUS_KM / GEO_RADIUS_KM
FRONT_MIN_COS = 0.05
PERPENDICULAR_TOL_DEG = 25.0
SIDES = ("any", "left", "right", "perpendicular")

# Curated Ku/Ka direct-to-home orbital positions per region (degrees East).
GLOBAL_DTH_SLOTS: dict[str, tuple[float, ...]] = {
    "russia_cis": (36.0, 56.0, 75.0, 80.0, 85.2, 90.0),
    "europe_uk": (28.2, 19.2, 13.0, 9.0, -0.8, -30.0),
    "mena": (-7.0, 26.0),
    "india_south_asia": (83.0, 93.5),
    "east_se_asia": (110.0, 128.0, 146.0),
    "north_america": (-99.0, -101.0, -110.0, -119.0),
    "latam": (-61.0, -70.0),
}
DTH_SLOTS: tuple[float, ...] = tuple(
    dict.fromkeys(slot for slots in GLOBAL_DTH_SLOTS.values() for slot in slots)
)


def _finite(name: str, value: object) -> float:
    """Reject bool/NaN/inf at the boundary; ``True`` is not a latitude."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be numeric: {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite: {value!r}")
    return number


def _signed_offset(az_deg: float, normal_deg: float) -> float:
    """Signed angular offset in (-180, 180]: positive means clockwise."""
    return (az_deg - normal_deg + 180.0) % 360.0 - 180.0


def sat_az_el(lat: float, lon: float, sat_lon: float) -> tuple[float, float, float]:
    """Return (azimuth, elevation, LNB skew) in degrees for a GEO satellite.

    Azimuth is 0-360 clockwise from true north.  Skew is the LNB rotation about
    the boresight, positive clockwise as seen from the satellite looking back at
    the dish (the sign convention differs between receiver menus).
    """
    lat = _finite("lat", lat)
    lon = _finite("lon", lon)
    sat_lon = _finite("sat_lon", sat_lon)
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"lat out of range: {lat}")
    if not -180.0 <= lon <= 180.0 or not -180.0 <= sat_lon <= 180.0:
        raise ValueError(f"lon/sat_lon out of range: {lon},{sat_lon}")
    delta_lon = math.radians(sat_lon - lon)
    phi = math.radians(lat)
    cos_central = math.cos(phi) * math.cos(delta_lon)
    central = math.acos(max(-1.0, min(1.0, cos_central)))
    east = math.sin(delta_lon)
    north = -math.sin(phi) * math.cos(delta_lon)
    az = math.degrees(math.atan2(east, north)) % 360.0
    elevation = (
        90.0 if central <= 1e-9
        else math.degrees(math.atan((math.cos(central) - K_RATIO) / math.sin(central)))
    )
    # At the equator tan(phi) -> 0, so skew saturates at +/-90 deg: correct GEO physics.
    skew = math.degrees(math.atan2(east, math.tan(phi)))
    return az, elevation, skew


def _slot_row(sat_lon: float, lat: float, lon: float) -> dict[str, Any]:
    az, elevation, skew = sat_az_el(lat, lon, sat_lon)
    return {
        "sat_lon": sat_lon,
        "az_deg": round(az, 2),
        "el_deg": round(elevation, 2),
        "skew_deg": round(skew, 2),
    }


def _side_matches(dish_side: str, offset_deg: float) -> bool:
    if dish_side == "any":
        return True
    if dish_side == "perpendicular":
        return abs(offset_deg) <= PERPENDICULAR_TOL_DEG
    if dish_side == "right":
        return -90.0 <= offset_deg <= 0.0
    return 0.0 <= offset_deg <= 90.0


def _reject_reason(
    row: dict[str, Any], normal: float | None, dish_side: str, min_el: float,
) -> str | None:
    elevation = float(row["el_deg"])
    if elevation < min_el:
        return f"elevation {elevation:.1f} deg below minimum {min_el:.1f} deg"
    if normal is None:
        return None
    offset = float(row["wall_offset_deg"])
    if math.cos(math.radians(offset)) <= FRONT_MIN_COS:
        return "satellite sits behind the wall"
    if not _side_matches(dish_side, offset):
        return f"satellite sits off the {dish_side} side of the wall normal"
    return None


def _slot_allowed(
    row: dict[str, Any], normal: float, dish_side: str, min_el: float,
) -> bool:
    offset = _signed_offset(float(row["az_deg"]), normal)
    probe = {**row, "wall_offset_deg": offset}
    return _reject_reason(probe, normal, dish_side, min_el) is None


def analyze_dish_on_wall(
    lat: float, lon: float, dish_side: str = "any",
    wall_normal_deg: float | None = None, min_el: float = 5.0,
    *, sat_lons: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Split orbital slots into those a dish on this wall can see and those it cannot."""
    if dish_side not in SIDES:
        raise ValueError(f"dish_side must be one of {SIDES}: {dish_side!r}")
    lat, lon = _finite("lat", lat), _finite("lon", lon)
    min_el = _finite("min_el", min_el)
    normal = (
        None if wall_normal_deg is None
        else _finite("wall_normal_deg", wall_normal_deg) % 360.0
    )
    slots = tuple(sat_lons) if sat_lons is not None else DTH_SLOTS
    if not slots:
        raise ValueError("sat_lons must not be empty")
    compatible: list[dict[str, Any]] = []
    ruled_out: list[dict[str, Any]] = []
    for sat_lon in slots:
        row = _slot_row(float(sat_lon), lat, lon)
        if normal is not None:
            row["wall_offset_deg"] = round(_signed_offset(float(row["az_deg"]), normal), 2)
        reason = _reject_reason(row, normal, dish_side, min_el)
        if reason is None:
            compatible.append(row)
        else:
            ruled_out.append({**row, "reason": reason})
    result: dict[str, Any] = {
        "lat": lat,
        "lon": lon,
        "dish_side": dish_side,
        "wall_normal_deg": normal,
        "min_el": min_el,
        "compatible_slots": compatible,
        "ruled_out_slots": ruled_out,
    }
    if compatible:
        # Without a wall normal the offset is meaningless, so the highest dish wins:
        # the highest satellite is the one a roof/balcony installation aims for.
        result["best_slot"] = (
            max(compatible, key=lambda row: float(row["el_deg"])) if normal is None
            else min(compatible, key=lambda row: abs(float(row["wall_offset_deg"])))
        )
    return result


def feasible_wall_normals_for_dish(
    lat: float, lon: float, dish_side: str = "any",
    sat_lons: Sequence[float] | None = None, step_deg: float = 1.0,
    min_el: float = 5.0,
) -> dict[str, Any]:
    """Sweep 0-360 degrees for wall normals a dish could point from at this site."""
    if dish_side not in SIDES:
        raise ValueError(f"dish_side must be one of {SIDES}: {dish_side!r}")
    lat, lon = _finite("lat", lat), _finite("lon", lon)
    min_el = _finite("min_el", min_el)
    if not math.isfinite(step_deg) or not 0.0 < step_deg <= 45.0:
        raise ValueError(f"step_deg must be in (0, 45]: {step_deg}")
    slots = tuple(sat_lons) if sat_lons is not None else DTH_SLOTS
    if not slots:
        raise ValueError("sat_lons must not be empty")
    rows = [_slot_row(float(slot), lat, lon) for slot in slots]
    count = int(round(360.0 / step_deg))
    feasible = [
        round(index * step_deg, 2)
        for index in range(count)
        if any(_slot_allowed(row, index * step_deg, dish_side, min_el) for row in rows)
    ]
    intervals = merge_angle_intervals(feasible, step_deg)
    coverage = sum(high - low for low, high in intervals)
    return {
        "lat": lat,
        "lon": lon,
        "dish_side": dish_side,
        "step_deg": step_deg,
        "min_el": min_el,
        "sat_lons": list(slots),
        "intervals": intervals,
        "coverage_deg": round(coverage, 2),
    }


def _elevation_for_central(central_deg: float) -> float:
    beta = math.radians(central_deg)
    if beta <= 1e-9:
        return 90.0
    return math.degrees(math.atan((math.cos(beta) - K_RATIO) / math.sin(beta)))


def _central_angle_for_elevation(elevation_deg: float) -> float:
    """Invert the GEO elevation formula by bisection (elevation falls with angle)."""
    if elevation_deg >= 90.0:
        return 0.0
    low, high = 0.0, 89.99
    for _ in range(60):
        mid = (low + high) / 2.0
        if _elevation_for_central(mid) > elevation_deg:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def latitude_band_from_dish_el(
    el_deg: float, tol_deg: float = 6.0,
) -> dict[str, Any]:
    """Plausible ``|lat|`` band for a dish measured at one elevation angle.

    The central angle to the sub-satellite point is the upper bound on |lat|; it
    is reached only when the site sits on the satellite's meridian, so the upper
    band edge assumes that best case and ``tol_deg`` covers the measurement error.
    """
    if isinstance(el_deg, bool) or not isinstance(el_deg, int | float):
        raise TypeError(f"el_deg must be numeric: {el_deg!r}")
    if not math.isfinite(el_deg) or not -90.0 <= el_deg <= 90.0:
        raise ValueError(f"el_deg out of range: {el_deg}")
    if isinstance(tol_deg, bool) or not math.isfinite(tol_deg) or tol_deg < 0.0:
        raise ValueError(f"tol_deg must be finite and >= 0: {tol_deg}")
    central = _central_angle_for_elevation(el_deg)
    return {
        "el_deg": el_deg,
        "tol_deg": tol_deg,
        "central_angle_deg": round(central, 2),
        "meridian_lat_deg": round(central, 2),
        "lat_abs_min_deg": round(max(0.0, central - tol_deg), 2),
        "lat_abs_max_deg": round(min(90.0, central + tol_deg), 2),
    }
