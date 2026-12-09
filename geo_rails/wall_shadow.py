"""Vertical wall-shadow solver and day/night terminator filtering.

A shadow on a vertical wall fixes the sun: ``dx_right = d * tan(az - normal)`` and
``dz_down = d * tan(el) / cos(az - normal)``, so the unknown pole distance cancels
and one measured slope pins a clock time.  Solar math comes from
:mod:`geo_rails.chronoloc`.  ``dx_right`` leans toward the wall's right edge
(``(normal - 90) % 360``) and ``dy_down`` drops down the wall.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

from ._terminator import filter_by_terminator, is_sunlit_at
from .chronoloc import solar_position
from .geo_math import merge_angle_intervals

STEP_MINUTES = 5
MINUTES_PER_DAY = 24 * 60
FRONT_MIN_COS = 0.05
DEGREES_PER_HOUR = 15.0


def _signed_offset(az_deg: float, normal_deg: float) -> float:
    """Signed angular offset in (-180, 180]: positive means clockwise."""
    return (az_deg - normal_deg + 180.0) % 360.0 - 180.0


def _parse_day(date_iso: str) -> date:
    try:
        return date.fromisoformat(date_iso)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"date_iso must be YYYY-MM-DD: {date_iso!r}") from exc


def _finite_numbers(**values: float) -> None:
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{name} must be numeric: {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite: {value!r}")


def _shadow_angle(offset_deg: float, elevation_deg: float) -> float:
    """Shadow angle from vertical: ``atan2(sin(delta), tan(el))`` with d cancelled."""
    tangent = math.tan(math.radians(elevation_deg))
    if abs(tangent) < 1e-12:
        return 0.0
    return math.degrees(math.atan2(math.sin(math.radians(offset_deg)), tangent))


def _sunlit_angle(
    moment: datetime, lat: float, lon: float, normal: float,
) -> tuple[float, float, dict[str, float]] | None:
    """Sun offset from the wall normal and elevation, or None when it cannot light it."""
    sun = solar_position(lat, lon, moment)
    elevation = float(sun["altitude_deg"])
    if elevation <= 0.0:
        return None
    offset = _signed_offset(float(sun["azimuth_deg"]), normal)
    if math.cos(math.radians(offset)) <= FRONT_MIN_COS:
        return None
    return offset, elevation, sun


def _windows(moments: Sequence[datetime]) -> list[list[str]]:
    """Collapse consecutive matching samples into start/end UTC windows."""
    gap = timedelta(minutes=STEP_MINUTES * 2)
    spans: list[list[datetime]] = []
    for moment in moments:
        if spans and moment - spans[-1][1] <= gap:
            spans[-1][1] = moment
        else:
            spans.append([moment, moment])
    return [[start.isoformat(), end.isoformat()] for start, end in spans]


def solve_wall_shadow(
    lat: float, lon: float, date_iso: str, wall_normal_deg: float,
    dx_right_ratio: float, dy_down_ratio: float, angle_tol_deg: float = 12.0,
) -> dict[str, Any]:
    """Sweep the day in 5-minute steps for times matching a measured wall shadow."""
    day = _parse_day(date_iso)
    _finite_numbers(dx=dx_right_ratio, dy=dy_down_ratio, tol=angle_tol_deg,
                    normal=wall_normal_deg, lat=lat, lon=lon)
    if dy_down_ratio <= 0.0:
        raise ValueError("dy_down_ratio must be positive (shadow drops down the wall)")
    if angle_tol_deg < 0.0:
        raise ValueError("angle_tol_deg must be >= 0")
    normal = float(wall_normal_deg) % 360.0
    observed = math.degrees(math.atan2(dx_right_ratio, dy_down_ratio))
    # Approximate civil offset from longitude: no tz database, no DST.
    offset_hours = int(round(float(lon) / DEGREES_PER_HOUR))
    midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
    matches: list[dict[str, Any]] = []
    for minutes in range(0, MINUTES_PER_DAY, STEP_MINUTES):
        moment = midnight + timedelta(minutes=minutes)
        lit = _sunlit_angle(moment, lat, lon, normal)
        if lit is None:
            continue
        offset, elevation, sun = lit
        predicted = _shadow_angle(offset, elevation)
        residual = abs(_signed_offset(predicted, observed))
        if residual <= angle_tol_deg:
            matches.append({
                "utc": moment.isoformat(),
                "local": (moment + timedelta(hours=offset_hours)).isoformat(),
                "sun_az_deg": round(float(sun["azimuth_deg"]), 2),
                "sun_el_deg": round(elevation, 2),
                "wall_offset_deg": round(offset, 2),
                "predicted_angle_deg": round(predicted, 2),
                "residual_deg": round(residual, 2),
            })
    best = min(matches, key=lambda row: float(row["residual_deg"])) if matches else None
    return {
        "date": day.isoformat(), "lat": lat, "lon": lon,
        "wall_normal_deg": round(normal, 2),
        "observed_angle_deg": round(observed, 2),
        "angle_tol_deg": angle_tol_deg, "local_utc_offset_h": offset_hours,
        "matches": matches, "best": best,
        "windows": _windows([datetime.fromisoformat(row["utc"]) for row in matches]),
    }


def feasible_wall_normals_from_shadow_slope(
    lat: float, lon: float, date_iso: str, dx_right_ratio: float,
    dy_down_ratio: float, step_deg: float = 5.0, *, angle_tol_deg: float = 8.0,
) -> dict[str, Any]:
    """Sweep unknown wall normals (0-360) for the ones the shadow slope allows."""
    _parse_day(date_iso)
    if not math.isfinite(step_deg) or not 0.0 < step_deg <= 45.0:
        raise ValueError(f"step_deg must be in (0, 45]: {step_deg}")
    count = int(round(360.0 / step_deg))
    feasible: list[float] = []
    times: dict[str, list[str]] = {}
    for index in range(count):
        normal = round(index * step_deg, 2)
        solved = solve_wall_shadow(
            lat, lon, date_iso, normal, dx_right_ratio, dy_down_ratio, angle_tol_deg
        )
        if solved["matches"]:
            feasible.append(normal)
            times[str(normal)] = [row["utc"] for row in solved["matches"][:4]]
    intervals = merge_angle_intervals(feasible, step_deg)
    observed = round(math.degrees(math.atan2(dx_right_ratio, dy_down_ratio)), 2)
    return {
        "date": date_iso, "lat": lat, "lon": lon, "step_deg": step_deg,
        "angle_tol_deg": angle_tol_deg, "observed_angle_deg": observed,
        "intervals": intervals,
        "coverage_deg": round(sum(high - low for low, high in intervals), 2),
        "times": times,
    }


__all__ = [
    "feasible_wall_normals_from_shadow_slope",
    "filter_by_terminator",
    "is_sunlit_at",
    "solve_wall_shadow",
]
