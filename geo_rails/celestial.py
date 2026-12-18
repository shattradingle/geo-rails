"""Celestial & lunar chronolocation/geolocation math (Meeus / SunCalc algorithms).

Extends geo-rails' solar-only chronoloc into twilight and nighttime scenes:
- Moon position (azimuth, altitude, distance, bright-limb angle / crescent tilt)
- Moon illumination fraction & phase name
- Exact civil/nautical/astronomical twilight, sunrise, solar noon, sunset & day length
- Inverse latitude band estimation from observed day length on a given date
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from typing import Any

from . import chronoloc, geo_math

__all__ = [
    "moon_illumination",
    "moon_position",
    "solar_twilight_times",
    "solve_lat_from_day_length",
]

_RAD = math.radians
_DEG = math.degrees
_OBLIQ = _RAD(23.4397)


def _to_days_j2000(dt_utc: datetime) -> float:
    utc = dt_utc.replace(tzinfo=UTC) if dt_utc.tzinfo is None else dt_utc.astimezone(UTC)
    jd = utc.timestamp() / 86400.0 + 2440587.5
    return jd - 2451545.0


def _right_ascension(lam: float, beta: float) -> float:
    return math.atan2(
        math.sin(lam) * math.cos(_OBLIQ) - math.tan(beta) * math.sin(_OBLIQ),
        math.cos(lam),
    )


def _declination(lam: float, beta: float) -> float:
    return math.asin(
        math.sin(beta) * math.cos(_OBLIQ)
        + math.cos(beta) * math.sin(_OBLIQ) * math.sin(lam)
    )


def _sun_equatorial(d: float) -> tuple[float, float]:
    m = _RAD(357.5291 + 0.98560028 * d)
    c = _RAD(1.9148 * math.sin(m) + 0.02 * math.sin(2 * m) + 0.0003 * math.sin(3 * m))
    lam = m + c + _RAD(102.9372) + math.pi
    return _right_ascension(lam, 0.0), _declination(lam, 0.0)


def _moon_equatorial(d: float) -> tuple[float, float, float]:
    l_mean = _RAD(218.316 + 13.176396 * d)
    m_anom = _RAD(134.963 + 13.064993 * d)
    f_lat = _RAD(93.272 + 13.229350 * d)
    lam = l_mean + _RAD(6.289 * math.sin(m_anom))
    beta = _RAD(5.128 * math.sin(f_lat))
    dist_km = 385_001.0 - 20_905.0 * math.cos(m_anom)
    return _right_ascension(lam, beta), _declination(lam, beta), dist_km


def moon_position(lat: float, lon: float, dt_utc: datetime) -> dict[str, float]:
    """Compute Moon compass azimuth, refracted altitude (deg), distance & parallactic angle."""
    geo_math._validate_latlon(lat, lon)
    d = _to_days_j2000(dt_utc)
    ra, dec, dist_km = _moon_equatorial(d)
    lw = _RAD(-lon)
    phi = _RAD(lat)
    sidereal = _RAD(280.16 + 360.9856235 * d) - lw
    h = sidereal - ra

    alt = math.asin(
        max(-1.0, min(1.0, math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(h)))
    )
    # Atmospheric refraction correction for low-elevation moon sightings.
    alt_corr = alt + (0.0002967 / math.tan(max(alt, 0.0) + 0.00312536 / (max(alt, 0.0) + 0.08901179)))
    az_south = math.atan2(
        math.sin(h),
        math.cos(h) * math.sin(phi) - math.tan(dec) * math.cos(phi),
    )
    az_north = (_DEG(az_south) + 180.0) % 360.0
    parallactic = math.atan2(
        math.sin(h),
        math.tan(phi) * math.cos(dec) - math.sin(dec) * math.cos(h),
    )
    return {
        "azimuth_deg": round(az_north, 2),
        "altitude_deg": round(_DEG(alt_corr), 2),
        "distance_km": round(dist_km, 1),
        "parallactic_angle_deg": round(_DEG(parallactic), 2),
    }


def _phase_name(phase: float) -> str:
    if phase < 0.03 or phase >= 0.97:
        return "new_moon"
    if phase < 0.22:
        return "waxing_crescent"
    if phase < 0.28:
        return "first_quarter"
    if phase < 0.47:
        return "waxing_gibbous"
    if phase < 0.53:
        return "full_moon"
    if phase < 0.72:
        return "waning_gibbous"
    if phase < 0.78:
        return "last_quarter"
    return "waning_crescent"


def moon_illumination(dt_utc: datetime) -> dict[str, Any]:
    """Return Moon illumination fraction, phase [0..1], phase name and bright-limb angle."""
    d = _to_days_j2000(dt_utc)
    s_ra, s_dec = _sun_equatorial(d)
    m_ra, m_dec, m_dist = _moon_equatorial(d)
    s_dist = 149_598_000.0
    phi = math.acos(
        max(
            -1.0,
            min(
                1.0,
                math.sin(s_dec) * math.sin(m_dec)
                + math.cos(s_dec) * math.cos(m_dec) * math.cos(s_ra - m_ra),
            ),
        )
    )
    inc = math.atan2(s_dist * math.sin(phi), m_dist - s_dist * math.cos(phi))
    angle = math.atan2(
        math.cos(s_dec) * math.sin(s_ra - m_ra),
        math.sin(s_dec) * math.cos(m_dec)
        - math.cos(s_dec) * math.sin(m_dec) * math.cos(s_ra - m_ra),
    )
    fraction = (1.0 + math.cos(inc)) * 0.5
    phase = (0.5 + 0.5 * inc * (-1.0 if angle < 0 else 1.0) / math.pi) % 1.0
    return {
        "fraction": round(fraction, 4),
        "phase": round(phase, 4),
        "phase_name": _phase_name(phase),
        "bright_limb_angle_deg": round(_DEG(angle), 2),
    }


def _crossing_time(
    lat: float,
    lon: float,
    day_start: datetime,
    threshold_deg: float,
    rising: bool,
) -> datetime | None:
    """Find UTC crossing of solar altitude past threshold_deg using 6-min scan + bisection."""
    step_min = 6
    prev_t = day_start
    prev_v = chronoloc.solar_position(lat, lon, prev_t)["altitude_deg"] - threshold_deg
    for m in range(step_min, 24 * 60 + step_min, step_min):
        cur_t = day_start + timedelta(minutes=m)
        cur_v = chronoloc.solar_position(lat, lon, cur_t)["altitude_deg"] - threshold_deg
        crossed = (prev_v < 0.0 <= cur_v) if rising else (prev_v >= 0.0 > cur_v)
        if crossed:
            lo, hi = prev_t, cur_t
            for _ in range(14):
                mid = lo + (hi - lo) / 2
                mv = chronoloc.solar_position(lat, lon, mid)["altitude_deg"] - threshold_deg
                if (mv < 0.0) == rising:
                    lo = mid
                else:
                    hi = mid
            return lo + (hi - lo) / 2
        prev_t, prev_v = cur_t, cur_v
    return None


def solar_twilight_times(lat: float, lon: float, date_iso: str) -> dict[str, Any]:
    """Compute sunrise, sunset, twilight phases and day length for (lat, lon, date)."""
    geo_math._validate_latlon(lat, lon)
    day = date.fromisoformat(date_iso)
    # Center search around local solar day to handle non-zero longitudes cleanly.
    local_mid = datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(hours=lon / 15.0)
    thresholds = (
        ("astronomical_dawn", -18.0, True),
        ("nautical_dawn", -12.0, True),
        ("civil_dawn", -6.0, True),
        ("sunrise", 0.0, True),
        ("sunset", 0.0, False),
        ("civil_dusk", -6.0, False),
        ("nautical_dusk", -12.0, False),
        ("astronomical_dusk", -18.0, False),
    )
    out: dict[str, Any] = {"lat": lat, "lon": lon, "date": date_iso}
    found: dict[str, datetime | None] = {}
    for label, thresh, rising in thresholds:
        t = _crossing_time(lat, lon, local_mid, thresh, rising)
        found[label] = t
        out[label] = None if t is None else t.replace(microsecond=0).isoformat()
    sr, ss = found["sunrise"], found["sunset"]
    if sr is not None and ss is not None and ss > sr:
        out["day_length_hours"] = round((ss - sr).total_seconds() / 3600.0, 3)
        out["solar_noon"] = (sr + (ss - sr) / 2).replace(microsecond=0).isoformat()
    else:
        noon_alt = chronoloc.solar_position(lat, lon, local_mid + timedelta(hours=12))["altitude_deg"]
        out["day_length_hours"] = 24.0 if noon_alt > 0.0 else 0.0
        out["solar_noon"] = None
    return out


def solve_lat_from_day_length(
    date_iso: str, day_length_hours: float, *, tol_hours: float = 0.25
) -> dict[str, Any]:
    """Estimate compatible latitude band from an observed day length on a known date."""
    if not math.isfinite(day_length_hours) or not 0.0 <= day_length_hours <= 24.0:
        raise ValueError("day_length_hours must be in [0, 24]")
    if not math.isfinite(tol_hours) or tol_hours <= 0.0:
        raise ValueError("tol_hours must be positive")
    day = date.fromisoformat(date_iso)
    noon = datetime(day.year, day.month, day.day, 12, 0, tzinfo=UTC)
    decl_deg, _ = chronoloc._sun_core(noon)
    decl = _RAD(decl_deg)
    sun_h0 = _RAD(-0.833)  # standard sunrise/sunset solar depression
    matches: list[float] = []
    for lat_int in range(-66, 67):
        phi = _RAD(float(lat_int))
        cos_h = (math.sin(sun_h0) - math.sin(phi) * math.sin(decl)) / max(
            math.cos(phi) * math.cos(decl), 1e-9
        )
        if cos_h <= -1.0:
            hours = 24.0
        elif cos_h >= 1.0:
            hours = 0.0
        else:
            hours = (2.0 * _DEG(math.acos(cos_h))) / 15.0
        if abs(hours - day_length_hours) <= tol_hours:
            matches.append(float(lat_int))
    return {
        "date": date_iso,
        "target_day_length_hours": day_length_hours,
        "declination_deg": round(decl_deg, 2),
        "lat_band": [min(matches), max(matches)] if matches else None,
        "matched_latitudes": matches,
    }
