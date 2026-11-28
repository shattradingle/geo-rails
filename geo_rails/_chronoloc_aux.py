"""Image cues and Open-Meteo weather helpers used by :mod:`chronoloc`.

Kept separate so the solar solver stays small and readable. Every external
payload is parsed into a typed :class:`HourlyWeather` at the network boundary.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import cv2
import numpy as np
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_FIELDS = (
    "cloud_cover",
    "sunshine_duration",
    "direct_normal_irradiance",
    "precipitation",
    "snow_depth",
)
SKY_CONDITIONS = frozenset({"clear", "partly_cloudy", "overcast", "rain", "snow"})


class WeatherError(RuntimeError):
    """Open-Meteo could not be reached or returned an unusable payload."""


@dataclass(frozen=True)
class HourlyWeather:
    """Typed hourly archive; external JSON is validated once at this boundary."""

    times: tuple[datetime, ...]
    cloud_cover: tuple[float, ...]
    sunshine_duration: tuple[float, ...]
    direct_normal_irradiance: tuple[float, ...]
    precipitation: tuple[float, ...]
    snow_depth: tuple[float, ...]

    @classmethod
    def from_hourly(cls, hourly: Mapping[str, object]) -> HourlyWeather:
        raw_times = hourly.get("time")
        if not isinstance(raw_times, list) or not raw_times:
            raise ValueError("hourly data has no time array")
        try:
            times = tuple(datetime.fromisoformat(str(t)) for t in raw_times)
        except ValueError as exc:
            raise ValueError(f"bad hourly timestamp: {exc}") from exc
        if any(t.tzinfo is None for t in times):
            times = tuple(t.replace(tzinfo=UTC) for t in times)
        columns: dict[str, tuple[float, ...]] = {}
        for name in HOURLY_FIELDS:
            values = hourly.get(name)
            if not isinstance(values, list):
                raise TypeError(f"hourly data has no {name} array")
            if len(values) != len(times):
                raise ValueError(f"{name} has {len(values)} values for {len(times)} times")
            columns[name] = tuple(math.nan if v is None else float(v) for v in values)
        return cls(times=times, **columns)


def _load_rgb(image_path: str) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def estimate_season_and_sun(image_path: str) -> dict[str, object]:
    """Estimate ground season, snow/green/warm-sky fractions and sun offset."""
    rgb = _load_rgb(image_path)
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    ground = slice(int(height * 0.55), height)
    snow_frac = float(np.mean((sat[ground] < 0.15) & (val[ground] > 0.75)))
    green_frac = float(
        np.mean(
            (hue[ground] >= 70)
            & (hue[ground] <= 170)
            & (sat[ground] > 0.2)
            & (val[ground] > 0.15)
        )
    )
    sky = rgb[: int(height * 0.6)]
    warm_sky_frac = float(np.mean((sky[..., 0] - sky[..., 2]) > 0.08))
    blue_frac = float(np.mean((sky[..., 2] - sky[..., 0]) > 0.08))
    is_golden = warm_sky_frac > 0.25 and warm_sky_frac > blue_frac
    if snow_frac > 0.4:
        season = "snow"
    elif green_frac > 0.25:
        season = "green"
    elif float(np.mean(sat[ground])) > 0.12 and 15 <= float(np.mean(hue[ground])) < 70:
        season = "brown"
    else:
        season = "unknown"
    brightness = sky.mean(axis=2)
    warmth = np.clip(sky[..., 0] - sky[..., 2], 0, 1)
    score = brightness * 0.5 + warmth * 0.5
    threshold = float(np.percentile(score, 99))
    mask = score >= threshold
    offset = None
    if mask.any():
        _, xs = np.nonzero(mask)
        offset = (float(np.mean(xs)) / max(1, width - 1) - 0.5) * 65.0
    return {
        "season": season,
        "snow_frac": round(snow_frac, 4),
        "green_frac": round(green_frac, 4),
        "warm_sky_frac": round(warm_sky_frac, 4),
        "is_golden_hour": is_golden,
        "sun_offset_deg": None if offset is None else round(offset, 2),
    }


def _parse_dates(start_date: str, end_date: str) -> tuple[date, date]:
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if end < start:
        raise ValueError("end_date is before start_date")
    return start, end


def fetch_hourly_weather(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    session: requests.Session | None = None,
    timeout: float = 20.0,
) -> HourlyWeather:
    """Fetch the Open-Meteo hourly archive; all network I/O is at this boundary."""
    start, end = _parse_dates(start_date, end_date)
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(HOURLY_FIELDS),
        "timezone": "UTC",
    }
    client = session or requests.Session()
    try:
        try:
            reply = client.get(ARCHIVE_URL, params=params, timeout=timeout)
        except requests.RequestException as exc:
            raise WeatherError(f"Open-Meteo request failed: {exc}") from exc
        if reply.status_code != 200:
            raise WeatherError(f"Open-Meteo returned HTTP {reply.status_code}")
        try:
            payload = reply.json()
        except ValueError as exc:
            raise WeatherError("Open-Meteo returned non-JSON") from exc
    finally:
        if session is None:
            client.close()
    if not isinstance(payload, dict) or not isinstance(payload.get("hourly"), dict):
        raise WeatherError(f"Open-Meteo error: {payload.get('reason', 'missing hourly data')}")
    try:
        return HourlyWeather.from_hourly(payload["hourly"])
    except (TypeError, ValueError) as exc:
        raise WeatherError(f"Open-Meteo payload invalid: {exc}") from exc


def _coerce_hourly(hourly_data: HourlyWeather | Mapping[str, object]) -> HourlyWeather:
    if isinstance(hourly_data, HourlyWeather):
        return hourly_data
    hourly = hourly_data.get("hourly")
    if isinstance(hourly, Mapping):
        return HourlyWeather.from_hourly(hourly)
    return HourlyWeather.from_hourly(hourly_data)


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def _weather_score(
    cloud: float, sun: float, dni: float, rain: float, snow: float, sky: str
) -> float:
    cloud_f = _clamp(0.0 if math.isnan(cloud) else cloud / 100.0)
    sun_f = _clamp(0.0 if math.isnan(sun) else sun / 3600.0)
    dni_f = _clamp(0.0 if math.isnan(dni) else dni / 800.0)
    rain_f = _clamp(0.0 if math.isnan(rain) else rain / 3.0)
    snow_f = _clamp(0.0 if math.isnan(snow) else snow / 0.15)
    if sky == "clear":
        score = (1 - cloud_f) ** 2 * (0.35 + 0.65 * max(sun_f, dni_f))
        return score * (1 - rain_f) * (1 - snow_f)
    if sky == "partly_cloudy":
        shape = math.exp(-((cloud_f - 0.55) / 0.28) ** 2)
        return shape * (1 - rain_f) * (1 - snow_f)
    if sky == "overcast":
        return cloud_f * (1 - 0.7 * max(sun_f, dni_f)) * (1 - rain_f)
    if sky == "rain":
        return _clamp(0.6 * rain_f + 0.4 * cloud_f) * (1 - snow_f)
    snow_signal = max(snow_f, rain_f * 0.4)
    return _clamp(0.7 * snow_signal + 0.3 * cloud_f)


def score_weather_match(
    hourly_data: HourlyWeather | Mapping[str, object],
    sky_condition: str,
    hour_range: tuple[int, int] | None = None,
) -> list[dict[str, object]]:
    """Rank hourly candidates by how well they explain the observed sky."""
    if sky_condition not in SKY_CONDITIONS:
        raise ValueError(f"sky_condition must be one of {sorted(SKY_CONDITIONS)}")
    data = _coerce_hourly(hourly_data)
    if hour_range is not None:
        low, high = hour_range
        if not 0 <= low <= high <= 23:
            raise ValueError("hour_range must be (0..23, 0..23) with low <= high")
    ranked = []
    for index, when in enumerate(data.times):
        if hour_range is not None and not hour_range[0] <= when.hour <= hour_range[1]:
            continue
        values = {name: getattr(data, name)[index] for name in HOURLY_FIELDS}
        score = _weather_score(
            values["cloud_cover"],
            values["sunshine_duration"],
            values["direct_normal_irradiance"],
            values["precipitation"],
            values["snow_depth"],
            sky_condition,
        )
        ranked.append(
            {
                "date": when.date().isoformat(),
                "hour": when.hour,
                "start_utc": when.isoformat(),
                "end_utc": (when + timedelta(hours=1)).isoformat(),
                "score": round(score, 4),
                **{
                    name: round(values[name], 4) if math.isfinite(values[name]) else None
                    for name in HOURLY_FIELDS
                },
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked
