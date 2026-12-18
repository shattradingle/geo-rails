"""Global & regional ShadowFinder: locate Earth bands from shadow ratio + date/time.

Inspired by Bellingcat's ShadowFinder and ShadowFinder-Web, extended with
vectorized NumPy solar geometry (<15 ms global grid) and optional shadow-bearing
joint filtering that collapses the Earth circle to a compact candidate zone.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np

from . import chronoloc, geo_math

__all__ = [
    "filter_candidates_by_shadow",
    "find_shadow_bands",
    "solar_grid",
]


def _parse_datetime(date_iso: str, time_hhmm: str) -> datetime:
    cleaned = time_hhmm.strip()
    if len(cleaned) == 5:
        cleaned = f"{cleaned}:00"
    dt = datetime.fromisoformat(f"{date_iso.strip()}T{cleaned}")
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _resolve_target_altitude(
    object_height: float | None,
    shadow_length: float | None,
    sun_altitude_deg: float | None,
) -> float:
    if sun_altitude_deg is not None:
        if isinstance(sun_altitude_deg, bool) or not math.isfinite(sun_altitude_deg):
            raise ValueError("sun_altitude_deg must be finite")
        if not 0.1 <= sun_altitude_deg <= 89.9:
            raise ValueError("sun_altitude_deg must be in [0.1, 89.9]")
        return float(sun_altitude_deg)
    if object_height is None or shadow_length is None:
        raise ValueError("provide sun_altitude_deg or both object_height and shadow_length")
    if any(isinstance(v, bool) for v in (object_height, shadow_length)):
        raise TypeError("object_height and shadow_length must be numeric")
    h, s = float(object_height), float(shadow_length)
    if not (math.isfinite(h) and math.isfinite(s)) or h <= 0.0 or s <= 0.0:
        raise ValueError("object_height and shadow_length must be finite and positive")
    return math.degrees(math.atan2(h, s))


def _refraction_vec(elev_deg: np.ndarray) -> np.ndarray:
    rad = np.radians(np.clip(elev_deg, -1.0, 89.9))
    te = np.tan(rad)
    safe_te = np.where(np.abs(te) < 1e-6, 1e-6, te)
    high = 58.1 / safe_te - 0.07 / (safe_te**3) + 0.000086 / (safe_te**5)
    mid = 1735.0 + elev_deg * (-518.2 + elev_deg * (103.4 + elev_deg * (-12.79 + elev_deg * 0.711)))
    low = -20.772 / safe_te
    arcsec = np.where(elev_deg > 85.0, 0.0, np.where(elev_deg > 5.0, high, np.where(elev_deg > -0.575, mid, low)))
    return arcsec / 3600.0


def solar_grid(
    lats: np.ndarray,
    lons: np.ndarray,
    dt_utc: datetime,
    *,
    time_mode: str = "utc",
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized NOAA solar (azimuth_deg, altitude_deg) for 2D/1D lat/lon arrays."""
    if time_mode not in {"utc", "local_solar"}:
        raise ValueError("time_mode must be 'utc' or 'local_solar'")
    decl_deg, eqt_min = chronoloc._sun_core(dt_utc)
    minutes = dt_utc.hour * 60.0 + dt_utc.minute + dt_utc.second / 60.0
    if time_mode == "utc":
        tst = (minutes + eqt_min + 4.0 * lons) % 1440.0
    else:
        # Local clock time approximated by 15-deg longitudinal timezone offset.
        tz_offset_min = np.round(lons / 15.0) * 60.0
        tst = (minutes - tz_offset_min + eqt_min + 4.0 * lons) % 1440.0
    ha = tst / 4.0 - 180.0
    lat_r = np.radians(lats)
    decl_r = math.radians(decl_deg)
    ha_r = np.radians(ha)
    cz = np.clip(
        np.sin(lat_r) * math.sin(decl_r) + np.cos(lat_r) * math.cos(decl_r) * np.cos(ha_r),
        -1.0,
        1.0,
    )
    zen = np.degrees(np.arccos(cz))
    elev = 90.0 - zen
    denom = np.cos(lat_r) * np.sin(np.radians(zen))
    safe_denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    ca = np.clip((np.sin(lat_r) * cz - math.sin(decl_r)) / safe_denom, -1.0, 1.0)
    acos_ca = np.degrees(np.arccos(ca))
    az = np.where(
        np.abs(denom) < 1e-9,
        180.0,
        np.where(ha > 0.0, (acos_ca + 180.0) % 360.0, (540.0 - acos_ca) % 360.0),
    )
    return az, elev + _refraction_vec(elev)


def _ang_diff_vec(a: np.ndarray, b: float) -> np.ndarray:
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def _extract_matching_cells(
    lat_g: np.ndarray,
    lon_g: np.ndarray,
    alt_g: np.ndarray,
    az_g: np.ndarray,
    target_alt: float,
    target_sun_az: float | None,
    alt_tol_deg: float,
    az_tol_deg: float,
) -> list[dict[str, float]]:
    alt_err = np.abs(alt_g - target_alt)
    mask = (alt_g > 0.0) & (alt_err <= alt_tol_deg)
    if target_sun_az is not None:
        az_err = _ang_diff_vec(az_g, target_sun_az)
        mask &= az_err <= az_tol_deg
        score_err = alt_err + 0.25 * az_err
    else:
        az_err = np.zeros_like(alt_err)
        score_err = alt_err
    ys, xs = np.nonzero(mask)
    denom = max(alt_tol_deg, 1.0)
    cells = [
        {
            "lat": round(float(lat_g[y, x]), 3),
            "lon": round(float(lon_g[y, x]), 3),
            "sun_alt_deg": round(float(alt_g[y, x]), 2),
            "sun_az_deg": round(float(az_g[y, x]), 2),
            "alt_err_deg": round(float(alt_err[y, x]), 3),
            "az_err_deg": round(float(az_err[y, x]), 3),
            "score": round(float(math.exp(-score_err[y, x] / denom)), 4),
        }
        for y, x in zip(ys, xs, strict=True)
    ]
    cells.sort(key=lambda c: (c["alt_err_deg"] + 0.25 * c["az_err_deg"], abs(c["lat"])))
    return cells


def find_shadow_bands(
    date_iso: str,
    time_hhmm: str,
    *,
    object_height: float | None = None,
    shadow_length: float | None = None,
    sun_altitude_deg: float | None = None,
    shadow_bearing_deg: float | None = None,
    time_mode: str = "utc",
    lat_range: tuple[float, float] = (-65.0, 65.0),
    lon_range: tuple[float, float] = (-180.0, 180.0),
    step_deg: float = 2.0,
    alt_tol_deg: float = 3.0,
    az_tol_deg: float = 15.0,
    max_cells: int = 200,
) -> dict[str, Any]:
    """Locate Earth coordinate bands matching a measured shadow ratio & optional bearing."""
    target_alt = _resolve_target_altitude(object_height, shadow_length, sun_altitude_deg)
    if not math.isfinite(step_deg) or not 0.1 <= step_deg <= 15.0:
        raise ValueError("step_deg must be in [0.1, 15.0]")
    if not math.isfinite(alt_tol_deg) or alt_tol_deg <= 0.0 or max_cells < 1:
        raise ValueError("alt_tol_deg must be positive and max_cells >= 1")
    if shadow_bearing_deg is not None and not math.isfinite(shadow_bearing_deg):
        raise ValueError("shadow_bearing_deg must be finite")
    if lat_range[0] >= lat_range[1] or lon_range[0] >= lon_range[1]:
        raise ValueError("lat_range and lon_range must be ordered (min, max)")

    dt_utc = _parse_datetime(date_iso, time_hhmm)
    lat_vec = np.arange(lat_range[0], lat_range[1] + 1e-9, step_deg, dtype=np.float64)
    lon_vec = np.arange(lon_range[0], lon_range[1] + 1e-9, step_deg, dtype=np.float64)
    lon_g, lat_g = np.meshgrid(lon_vec, lat_vec)
    az_g, alt_g = solar_grid(lat_g, lon_g, dt_utc, time_mode=time_mode)
    target_sun_az = None if shadow_bearing_deg is None else (float(shadow_bearing_deg) + 180.0) % 360.0
    cells = _extract_matching_cells(
        lat_g, lon_g, alt_g, az_g, target_alt, target_sun_az, alt_tol_deg, az_tol_deg
    )
    half = step_deg * 0.5
    lat_band = (
        [
            round(max(lat_range[0], min(c["lat"] for c in cells) - half), 2),
            round(min(lat_range[1], max(c["lat"] for c in cells) + half), 2),
        ]
        if cells
        else None
    )
    lon_band = (
        [
            round(max(lon_range[0], min(c["lon"] for c in cells) - half), 2),
            round(min(lon_range[1], max(c["lon"] for c in cells) + half), 2),
        ]
        if cells
        else None
    )
    return {
        "date_utc": dt_utc.isoformat(),
        "time_mode": time_mode,
        "target_sun_altitude_deg": round(target_alt, 3),
        "target_sun_azimuth_deg": None if target_sun_az is None else round(target_sun_az, 2),
        "grid_points": int(lat_g.size),
        "match_count": len(cells),
        "lat_band": lat_band,
        "lon_band": lon_band,
        "top_cells": cells[:max_cells],
    }


def filter_candidates_by_shadow(
    candidates: Sequence[Mapping[str, Any]],
    date_iso: str,
    time_hhmm: str,
    *,
    object_height: float | None = None,
    shadow_length: float | None = None,
    sun_altitude_deg: float | None = None,
    shadow_bearing_deg: float | None = None,
    time_mode: str = "utc",
    alt_tol_deg: float = 4.0,
    az_tol_deg: float = 18.0,
) -> dict[str, Any]:
    """Score and partition candidate coordinates against a shadow geometry constraint."""
    target_alt = _resolve_target_altitude(object_height, shadow_length, sun_altitude_deg)
    dt_utc = _parse_datetime(date_iso, time_hhmm)
    target_sun_az = (
        None if shadow_bearing_deg is None else (float(shadow_bearing_deg) + 180.0) % 360.0
    )
    consistent: list[dict[str, Any]] = []
    eliminated: list[dict[str, Any]] = []
    for row in candidates:
        lat, lon = float(row["lat"]), float(row["lon"])
        geo_math._validate_latlon(lat, lon)
        az_arr, alt_arr = solar_grid(
            np.array([lat]), np.array([lon]), dt_utc, time_mode=time_mode
        )
        sun_az, sun_alt = float(az_arr[0]), float(alt_arr[0])
        alt_err = abs(sun_alt - target_alt)
        az_err = (
            0.0
            if target_sun_az is None
            else abs((sun_az - target_sun_az + 180.0) % 360.0 - 180.0)
        )
        ok = sun_alt > 0.0 and alt_err <= alt_tol_deg and (
            target_sun_az is None or az_err <= az_tol_deg
        )
        scored = {
            **dict(row),
            "sun_alt_deg": round(sun_alt, 2),
            "sun_az_deg": round(sun_az, 2),
            "alt_err_deg": round(alt_err, 3),
            "az_err_deg": round(az_err, 3),
            "shadow_ok": ok,
        }
        (consistent if ok else eliminated).append(scored)
    consistent.sort(key=lambda r: r["alt_err_deg"] + 0.25 * r["az_err_deg"])
    return {
        "target_sun_altitude_deg": round(target_alt, 3),
        "target_sun_azimuth_deg": None if target_sun_az is None else round(target_sun_az, 2),
        "consistent": consistent,
        "eliminated": eliminated,
    }
