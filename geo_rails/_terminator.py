"""Day/night terminator filtering: is a candidate sunlit or in shadow?

Solar elevation alone decides it: a candidate on the night side of the
terminator cannot be the place a daylight photo shows.  The NOAA math is shared
from :mod:`geo_rails.chronoloc`; this module only owns the instant parsing and
the filtering boundary.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from .chronoloc import solar_position


def _parse_moment(dt_utc: datetime | str) -> datetime:
    if isinstance(dt_utc, datetime):
        moment = dt_utc
    elif isinstance(dt_utc, str):
        try:
            moment = datetime.fromisoformat(dt_utc.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"dt_utc must be ISO 8601: {dt_utc!r}") from exc
    else:
        raise TypeError(f"dt_utc must be a datetime or ISO string: {dt_utc!r}")
    # Only UTC is safe to format: an aware +03:00 instant would otherwise print a
    # wall clock the terminator maths never used.
    return moment.astimezone(UTC) if moment.tzinfo else moment.replace(tzinfo=UTC)


def _min_sun_el(value: object) -> float:
    """Reject bool/NaN at the boundary; the threshold must be a real angle."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"min_sun_el_deg must be numeric: {value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"min_sun_el_deg must be finite: {value!r}")
    return float(value)


def is_sunlit_at(
    lat: float, lon: float, dt_utc: datetime | str, min_sun_el_deg: float = -6.0,
) -> dict[str, Any]:
    """Solar elevation at one instant, with civil-twilight and daylight flags."""
    moment = _parse_moment(dt_utc)
    threshold = _min_sun_el(min_sun_el_deg)
    sun = solar_position(lat, lon, moment)
    elevation = float(sun["altitude_deg"])
    return {
        "utc": moment.isoformat(), "lat": lat, "lon": lon,
        "sun_az_deg": round(float(sun["azimuth_deg"]), 2),
        "sun_el_deg": round(elevation, 2), "min_sun_el_deg": threshold,
        "sunlit": elevation >= threshold, "daylight": elevation >= 0.0,
    }


def _coord(candidate: Mapping[str, Any], index: int, axis: str) -> float:
    """One axis of a board row, narrowed to a finite float at the boundary."""
    value = candidate.get(axis)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"candidate {index} has no numeric {axis}: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"candidate {index} has a non-finite {axis}: {value!r}")
    return float(value)


def _coords(candidate: Mapping[str, Any], index: int) -> tuple[float, float]:
    """Parse a board row's coordinates at the boundary; malformed rows fail loudly."""
    return _coord(candidate, index, "lat"), _coord(candidate, index, "lon")


def filter_by_terminator(
    candidates: Sequence[Mapping[str, Any]], dt_utc: datetime | str,
    min_sun_el_deg: float = -6.0,
) -> list[dict[str, Any]]:
    """Drop candidates on the night side of the terminator at one instant."""
    moment = _parse_moment(dt_utc)
    threshold = _min_sun_el(min_sun_el_deg)
    kept: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            raise TypeError(f"candidate {index} is not an object: {candidate!r}")
        lat, lon = _coords(candidate, index)
        sun = solar_position(lat, lon, moment)
        elevation = float(sun["altitude_deg"])
        if elevation < threshold:
            continue
        kept.append({
            **dict(candidate), "sun_el_deg": round(elevation, 2),
            "sun_az_deg": round(float(sun["azimuth_deg"]), 2),
        })
    return kept
