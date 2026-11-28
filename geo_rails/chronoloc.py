"""Solar geometry, shadow chronolocation and sun plausibility scoring.

Pure-Python NOAA/Meeus math keeps the physics dependency-free. Image cues and
Open-Meteo I/O live in ``_chronoloc_aux``, imported here as the public surface.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta

from ._chronoloc_aux import (
    ARCHIVE_URL,
    HOURLY_FIELDS,
    SKY_CONDITIONS,
    HourlyWeather,
    WeatherError,
    estimate_season_and_sun,
    fetch_hourly_weather,
    score_weather_match,
)

__all__ = [
    "ARCHIVE_URL",
    "HOURLY_FIELDS",
    "SKY_CONDITIONS",
    "HourlyWeather",
    "WeatherError",
    "estimate_season_and_sun",
    "fetch_hourly_weather",
    "score_sun_plausibility",
    "score_weather_match",
    "solar_position",
    "solve_time_from_shadow",
]

_RAD = math.radians
_DEG = math.degrees
_SEASON_MONTHS = {
    "green": [4, 5, 6, 7, 8, 9],
    "brown": [9, 10, 11, 12, 1],
    "snow": [11, 12, 1, 2, 3],
    "unknown": list(range(1, 13)),
}


def _utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _sun_core(dt_utc: datetime) -> tuple[float, float]:
    """Return (declination °, equation of time minutes) for a UTC instant."""
    jd = _utc(dt_utc).timestamp() / 86400 + 2440587.5
    t = (jd - 2451545) / 36525
    l0 = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360
    m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    c = (
        math.sin(_RAD(m)) * (1.914602 - t * (0.004817 + 0.000014 * t))
        + math.sin(_RAD(2 * m)) * (0.019993 - 0.000101 * t)
        + math.sin(_RAD(3 * m)) * 0.000289
    )
    app_long = l0 + c - 0.00569 - 0.00478 * math.sin(_RAD(125.04 - 1934.136 * t))
    obliq0 = 23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60) / 60
    obliq = obliq0 + 0.00256 * math.cos(_RAD(125.04 - 1934.136 * t))
    decl = _DEG(math.asin(math.sin(_RAD(obliq)) * math.sin(_RAD(app_long))))
    y = math.tan(_RAD(obliq / 2)) ** 2
    eqt = 4 * _DEG(
        y * math.sin(2 * _RAD(l0))
        - 2 * e * math.sin(_RAD(m))
        + 4 * e * y * math.sin(_RAD(m)) * math.cos(2 * _RAD(l0))
        - 0.5 * y * y * math.sin(4 * _RAD(l0))
        - 1.25 * e * e * math.sin(2 * _RAD(m))
    )
    return decl, eqt


def _refraction(h: float) -> float:
    if h > 85:
        return 0.0
    te = math.tan(_RAD(h))
    if h > 5:
        r = 58.1 / te - 0.07 / te**3 + 0.000086 / te**5
    elif h > -0.575:
        r = 1735 + h * (-518.2 + h * (103.4 + h * (-12.79 + h * 0.711)))
    else:
        r = -20.772 / te
    return r / 3600


def solar_position(lat: float, lon: float, dt_utc: datetime) -> dict[str, float]:
    """NOAA solar position as compass azimuth and refracted altitude, degrees."""
    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError("lat/lon must be finite")
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("lat/lon out of range")
    dt = _utc(dt_utc)
    decl, eqt = _sun_core(dt)
    minutes = dt.hour * 60 + dt.minute + dt.second / 60 + dt.microsecond / 6e7
    tst = (minutes + eqt + 4 * lon) % 1440
    ha = tst / 4 - 180
    cz = (
        math.sin(_RAD(lat)) * math.sin(_RAD(decl))
        + math.cos(_RAD(lat)) * math.cos(_RAD(decl)) * math.cos(_RAD(ha))
    )
    zen = _DEG(math.acos(max(-1.0, min(1.0, cz))))
    elev = 90 - zen
    denom = math.cos(_RAD(lat)) * math.sin(_RAD(zen))
    if abs(denom) < 1e-9:
        az = 180.0
    else:
        ca = max(
            -1.0,
            min(
                1.0,
                (math.sin(_RAD(lat)) * math.cos(_RAD(zen)) - math.sin(_RAD(decl)))
                / denom,
            ),
        )
        az = (_DEG(math.acos(ca)) + 180) % 360 if ha > 0 else (540 - _DEG(math.acos(ca))) % 360
    return {"azimuth_deg": az, "altitude_deg": elev + _refraction(elev)}


def _ang_diff(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def _target_error(
    lat: float,
    lon: float,
    when: datetime,
    bearing: float | None,
    altitude: float | None,
    tol: float,
) -> float | None:
    sun = solar_position(lat, lon, when)
    if sun["altitude_deg"] <= 0:
        return None
    errors = []
    if bearing is not None:
        diff = _ang_diff((sun["azimuth_deg"] + 180) % 360, bearing)
        if diff > tol:
            return None
        errors.append(diff)
    if altitude is not None:
        diff = abs(sun["altitude_deg"] - altitude)
        if diff > tol:
            return None
        errors.append(diff)
    return sum(errors) / len(errors)


def solve_time_from_shadow(
    lat: float,
    lon: float,
    date_iso: str,
    shadow_bearing_deg: float | None = None,
    shadow_ratio: float | None = None,
    tol_deg: float = 8.0,
) -> list[dict[str, object]]:
    """Find contiguous UTC minutes where the shadow geometry matches.

    A shadow points opposite the sun, and ``ratio = height / length = tan(alt)``.
    """
    if shadow_bearing_deg is None and shadow_ratio is None:
        raise ValueError("give shadow_bearing_deg and/or shadow_ratio")
    if not math.isfinite(tol_deg) or tol_deg <= 0:
        raise ValueError("tol_deg must be positive")
    if shadow_bearing_deg is not None and not math.isfinite(shadow_bearing_deg):
        raise ValueError("shadow_bearing_deg must be finite")
    if shadow_ratio is not None and (not math.isfinite(shadow_ratio) or shadow_ratio <= 0):
        raise ValueError("shadow_ratio must be positive")
    day = date.fromisoformat(date_iso)
    altitude = None if shadow_ratio is None else _DEG(math.atan(shadow_ratio))
    bearing = None if shadow_bearing_deg is None else shadow_bearing_deg % 360
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    hits: list[tuple[datetime, float]] = []
    for minute in range(24 * 60):
        when = start + timedelta(minutes=minute)
        err = _target_error(lat, lon, when, bearing, altitude, tol_deg)
        if err is not None:
            hits.append((when, err))
    windows: list[dict[str, object]] = []
    run: list[tuple[datetime, float]] = []
    for item in hits + [(None, 0.0)]:
        if item[0] is not None and (not run or item[0] - run[-1][0] == timedelta(minutes=1)):
            run.append(item)
            continue
        if not run:
            continue
        best = min(run, key=lambda pair: pair[1])
        sun = solar_position(lat, lon, best[0])
        windows.append(
            {
                "start_utc": run[0][0].isoformat(),
                "end_utc": run[-1][0].isoformat(),
                "peak_utc": best[0].isoformat(),
                "date": day.isoformat(),
                "sun_azimuth_deg": round(sun["azimuth_deg"], 3),
                "sun_altitude_deg": round(sun["altitude_deg"], 3),
                "shadow_bearing_deg": round((sun["azimuth_deg"] + 180) % 360, 3),
                "shadow_ratio": round(math.tan(_RAD(sun["altitude_deg"])), 4),
            }
        )
        run = [item] if item[0] is not None else []
    return windows


def _season_dates(season: str, lat: float) -> list[date]:
    months = _SEASON_MONTHS.get(season, _SEASON_MONTHS["unknown"])
    if lat < 0:
        months = [((month - 1 + 6) % 12) + 1 for month in months]
    year = datetime.now(UTC).year
    result = []
    for month in months:
        current = date(year, month, 1)
        while current.month == month:
            result.append(current)
            current += timedelta(days=6)
    return result


def _sun_events(lat: float, lon: float, day: date) -> tuple[float, float] | None:
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    sunrise = sunset = None
    previous = solar_position(lat, lon, start)["altitude_deg"]
    for minute in range(5, 24 * 60 + 1, 5):
        when = start + timedelta(minutes=minute)
        altitude = solar_position(lat, lon, when)["altitude_deg"]
        azimuth = solar_position(lat, lon, when)["azimuth_deg"]
        if previous <= 0 < altitude:
            sunrise = azimuth
        elif previous > 0 >= altitude:
            sunset = azimuth
        previous = altitude
    if sunrise is None or sunset is None:
        return None
    return sunrise, sunset


def _observed_offset(img_cues: Mapping[str, object]) -> float | None:
    offset = img_cues.get("sun_offset_deg")
    if offset is None:
        offset = img_cues.get("sun_offset")
    if offset is None:
        return None
    try:
        value = float(offset)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _candidate_headings(road_bearings: Sequence[float]) -> list[float]:
    bearings = []
    for bearing in road_bearings:
        try:
            value = float(bearing)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            bearings.append(value % 360)
    return sorted({value for b in bearings for value in (b, (b + 180) % 360)})


def _best_sun_error(
    lat: float,
    lon: float,
    season: str,
    headings: list[float],
    observed: float,
) -> float | None:
    best = None
    for day in _season_dates(season, lat):
        events = _sun_events(lat, lon, day)
        if events is None:
            continue
        for sun_az in events:
            for heading in headings:
                error = _ang_diff((sun_az - heading) % 360, observed)
                if best is None or error < best:
                    best = error
    return best


def score_sun_plausibility(
    lat: float,
    lon: float,
    road_bearings: Sequence[float],
    img_cues: Mapping[str, object],
) -> float:
    """Return 0..1 agreement between image sun cues and a candidate location."""
    observed = _observed_offset(img_cues)
    headings = _candidate_headings(road_bearings)
    if observed is None or not headings:
        return 0.0
    season = str(img_cues.get("season", "unknown"))
    best = _best_sun_error(lat, lon, season, headings, observed)
    if best is None:
        return 0.0
    score = max(0.0, 1.0 - best / 45.0)
    if not bool(img_cues.get("is_golden_hour", False)):
        score *= 0.6
    if season == "unknown":
        score *= 0.85
    return round(min(1.0, max(0.0, score)), 4)
