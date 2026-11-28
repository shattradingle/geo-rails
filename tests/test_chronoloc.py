import math
from datetime import UTC, datetime

import numpy as np
import pytest
from PIL import Image

from geo_rails import chronoloc

LONDON = (51.5074, -0.1278)


def _image(tmp_path, name, sky, ground, sky_h=110, ridge=None):
    width, height = 240, 200
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:sky_h] = sky
    arr[sky_h:] = ground
    if ridge is not None:
        for x in range(width):
            edge = int(np.clip(ridge(x), 10, height - 2))
            arr[edge:] = ground
            arr[:edge] = sky
    path = tmp_path / name
    Image.fromarray(arr).save(path)
    return path


def test_solar_position_matches_london_mid_november():
    noon = chronoloc.solar_position(*LONDON, datetime(2026, 11, 15, 12, tzinfo=UTC))
    afternoon = chronoloc.solar_position(
        *LONDON, datetime(2026, 11, 15, 15, tzinfo=UTC)
    )
    assert noon["azimuth_deg"] == pytest.approx(183.76, abs=0.1)
    assert noon["altitude_deg"] == pytest.approx(19.91, abs=0.1)
    assert afternoon["azimuth_deg"] == pytest.approx(226.01, abs=0.1)
    assert afternoon["altitude_deg"] == pytest.approx(8.14, abs=0.1)


def test_solar_position_is_utc_and_handles_southern_hemisphere():
    noon = chronoloc.solar_position(-33.87, 151.21, datetime(2026, 12, 21, 2, tzinfo=UTC))
    assert noon["altitude_deg"] > 70
    assert noon["azimuth_deg"] < 20 or noon["azimuth_deg"] > 340
    naive = chronoloc.solar_position(*LONDON, datetime(2026, 11, 15, 12))
    assert naive == pytest.approx(
        chronoloc.solar_position(*LONDON, datetime(2026, 11, 15, 12, tzinfo=UTC))
    )


@pytest.mark.parametrize("lat,lon", [(91, 0), (0, 181), (float("nan"), 0)])
def test_solar_position_rejects_bad_coordinates(lat, lon):
    with pytest.raises(ValueError):
        chronoloc.solar_position(lat, lon, datetime(2026, 1, 1, tzinfo=UTC))


def test_shadow_inversion_recovers_observed_afternoon():
    bearing = (226.01 + 180) % 360
    ratio = math.tan(math.radians(8.14))
    windows = chronoloc.solve_time_from_shadow(
        *LONDON, "2026-11-15", shadow_bearing_deg=bearing, shadow_ratio=ratio, tol_deg=2
    )
    assert windows
    peak = datetime.fromisoformat(windows[0]["peak_utc"])
    assert abs((peak - datetime(2026, 11, 15, 15, tzinfo=UTC)).total_seconds()) <= 20 * 60
    for window in windows:
        start = datetime.fromisoformat(window["start_utc"])
        end = datetime.fromisoformat(window["end_utc"])
        assert start <= end
        assert window["sun_altitude_deg"] > 0
        assert abs(window["shadow_bearing_deg"] - bearing) <= 2.01


def test_shadow_ratio_only_has_morning_and_afternoon_windows():
    windows = chronoloc.solve_time_from_shadow(
        *LONDON, "2026-11-15", shadow_ratio=math.tan(math.radians(10)), tol_deg=0.5
    )
    assert len(windows) == 2
    hours = sorted(datetime.fromisoformat(w["peak_utc"]).hour for w in windows)
    assert hours[0] < 12 < hours[1]
    for window in windows:
        assert window["shadow_ratio"] == pytest.approx(math.tan(math.radians(10)), abs=0.01)


def test_shadow_inversion_no_match_and_validation():
    assert chronoloc.solve_time_from_shadow(
        *LONDON, "2026-11-15", shadow_bearing_deg=0, tol_deg=0.01
    ) == []
    with pytest.raises(ValueError):
        chronoloc.solve_time_from_shadow(*LONDON, "2026-11-15")
    with pytest.raises(ValueError):
        chronoloc.solve_time_from_shadow(*LONDON, "2026-11-15", shadow_ratio=-1)
    with pytest.raises(ValueError):
        chronoloc.solve_time_from_shadow(*LONDON, "2026-11-15", shadow_bearing_deg=5, tol_deg=0)


def test_estimate_green_season_and_sun_offset(tmp_path):
    image = _image(tmp_path, "green.png", (100, 160, 235), (30, 150, 30))
    cues = chronoloc.estimate_season_and_sun(str(image))
    assert cues["season"] == "green"
    assert cues["green_frac"] > 0.9
    assert cues["snow_frac"] < 0.05
    assert cues["is_golden_hour"] is False


def test_estimate_snow_and_brown(tmp_path):
    snow = chronoloc.estimate_season_and_sun(
        str(_image(tmp_path, "snow.png", (180, 210, 245), (245, 245, 245)))
    )
    brown = chronoloc.estimate_season_and_sun(
        str(_image(tmp_path, "brown.png", (100, 160, 235), (150, 100, 50)))
    )
    assert snow["season"] == "snow" and snow["snow_frac"] > 0.9
    assert brown["season"] == "brown"


def test_estimate_golden_hour_and_sun_side(tmp_path):
    width, height = 300, 200
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = (60, 120, 220)
    arr[:70, :] = (255, 190, 90)
    arr[:70, 220:280] = (255, 210, 90)
    path = tmp_path / "golden.png"
    Image.fromarray(arr).save(path)
    cues = chronoloc.estimate_season_and_sun(str(path))
    assert cues["is_golden_hour"] is True
    assert cues["warm_sky_frac"] > 0.2
    assert cues["sun_offset_deg"] > 10


def test_estimate_rejects_missing_image(tmp_path):
    with pytest.raises(ValueError):
        chronoloc.estimate_season_and_sun(str(tmp_path / "missing.jpg"))


def test_sun_plausibility_prefers_matching_offset():
    # The cue matches the sun's side of the road; a far-off cue must score lower.
    cues = {"season": "green", "is_golden_hour": True, "sun_offset_deg": 55.0}
    high = chronoloc.score_sun_plausibility(*LONDON, [40.0], cues)
    cues["sun_offset_deg"] = -80.0
    low = chronoloc.score_sun_plausibility(*LONDON, [40.0], cues)
    assert 0.0 <= low < high <= 1.0
    assert high > 0.7
    assert chronoloc.score_sun_plausibility(*LONDON, [], cues) == 0.0
    assert chronoloc.score_sun_plausibility(*LONDON, [40.0], {"sun_offset_deg": None}) == 0.0


class _Reply:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _Session:
    def __init__(self, payload=None, status=200):
        self.payload, self.status, self.calls = payload, status, []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return _Reply(self.payload, self.status)


def _payload(hours=4):
    times = [f"2026-11-15T{h:02d}:00" for h in range(hours)]
    return {
        "hourly": {
            "time": times,
            "cloud_cover": [0, 10, 100, 60],
            "sunshine_duration": [3600, 3200, 0, 1500],
            "direct_normal_irradiance": [800, 700, 0, 200],
            "precipitation": [0, 0, 3, 0.1],
            "snow_depth": [0, 0, 0, 0],
        }
    }


def test_fetch_hourly_weather_parses_typed_payload():
    session = _Session(_payload())
    data = chronoloc.fetch_hourly_weather(
        *LONDON, "2026-11-15", "2026-11-15", session=session, timeout=3.0
    )
    assert isinstance(data, chronoloc.HourlyWeather)
    assert len(data.times) == 4
    assert data.times[0].tzinfo is UTC
    assert data.cloud_cover[2] == 100
    url, kwargs = session.calls[0]
    assert url == chronoloc.ARCHIVE_URL
    assert kwargs["timeout"] == 3.0
    assert kwargs["params"]["hourly"] == ",".join(chronoloc.HOURLY_FIELDS)
    assert kwargs["params"]["timezone"] == "UTC"


def test_fetch_hourly_weather_failure_modes():
    with pytest.raises(chronoloc.WeatherError):
        chronoloc.fetch_hourly_weather(*LONDON, "2026-11-15", "2026-11-15", session=_Session({}, 500))
    with pytest.raises(chronoloc.WeatherError):
        chronoloc.fetch_hourly_weather(*LONDON, "2026-11-15", "2026-11-15", session=_Session({"hourly": {"time": []}}))
    with pytest.raises(ValueError):
        chronoloc.fetch_hourly_weather(*LONDON, "2026-11-15", "2026-11-14", session=_Session(_payload()))


def test_weather_scores_rank_clear_rain_and_snow():
    data = chronoloc.HourlyWeather.from_hourly(_payload()["hourly"])
    clear = chronoloc.score_weather_match(data, "clear")
    assert clear[0]["hour"] == 0
    assert clear[0]["score"] > clear[1]["score"] > clear[2]["score"]
    rain = chronoloc.score_weather_match(data, "rain")
    assert rain[0]["hour"] == 2 and rain[0]["score"] > 0.5
    overcast = chronoloc.score_weather_match(data, "overcast")
    assert overcast[0]["hour"] == 3
    snow_data = dict(_payload()["hourly"])
    snow_data["snow_depth"] = [0, 0, 0.1, 0.5]
    snow = chronoloc.score_weather_match({"hourly": snow_data}, "snow")
    assert snow[0]["hour"] == 3


def test_weather_hour_range_invalid_condition_and_malformed_arrays():
    data = chronoloc.HourlyWeather.from_hourly(_payload()["hourly"])
    ranked = chronoloc.score_weather_match(data, "clear", hour_range=(1, 2))
    assert {item["hour"] for item in ranked} == {1, 2}
    with pytest.raises(ValueError):
        chronoloc.score_weather_match(data, "foggy")
    with pytest.raises(ValueError):
        chronoloc.score_weather_match(data, "clear", hour_range=(20, 2))
    bad = dict(_payload()["hourly"])
    bad["cloud_cover"] = [1, 2]
    with pytest.raises(ValueError):
        chronoloc.HourlyWeather.from_hourly(bad)
