"""Tests for global/regional ShadowFinder bands and candidate shadow filtering."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from geo_rails import chronoloc, shadow_finder


def test_shadow_finder_recovers_known_location_band():
    # Compute true solar altitude & shadow bearing in London on summer solstice noon UTC.
    lat, lon = 51.5074, -0.1278
    dt = datetime(2026, 6, 21, 12, 0, tzinfo=UTC)
    sun = chronoloc.solar_position(lat, lon, dt)
    obj_h = 2.0
    import math
    shadow_len = obj_h / math.tan(math.radians(sun["altitude_deg"]))
    shadow_brg = (sun["azimuth_deg"] + 180.0) % 360.0

    # Length-only produces a global circular band containing London.
    band = shadow_finder.find_shadow_bands(
        "2026-06-21", "12:00",
        object_height=obj_h, shadow_length=shadow_len,
        step_deg=4.0, alt_tol_deg=3.0,
    )
    assert band["match_count"] > 10
    assert band["lat_band"][0] <= lat <= band["lat_band"][1]

    # Adding shadow_bearing collapses the band right onto UK/Western Europe!
    focused = shadow_finder.find_shadow_bands(
        "2026-06-21", "12:00",
        object_height=obj_h, shadow_length=shadow_len,
        shadow_bearing_deg=shadow_brg,
        step_deg=2.0, alt_tol_deg=3.0, az_tol_deg=12.0,
    )
    assert 0 < focused["match_count"] < band["match_count"]
    top = focused["top_cells"][0]
    assert abs(top["lat"] - lat) <= 3.0
    assert abs(top["lon"] - lon) <= 3.0


def test_filter_candidates_by_shadow_eliminates_wrong_hemisphere():
    lat, lon = 48.8566, 2.3522  # Paris
    dt = datetime(2026, 7, 15, 10, 30, tzinfo=UTC)
    sun = chronoloc.solar_position(lat, lon, dt)
    shadow_brg = (sun["azimuth_deg"] + 180.0) % 360.0

    res = shadow_finder.filter_candidates_by_shadow(
        [
            {"id": "paris", "lat": 48.8566, "lon": 2.3522},
            {"id": "sydney", "lat": -33.8688, "lon": 151.2093},
            {"id": "tokyo", "lat": 35.6762, "lon": 139.6503},
        ],
        "2026-07-15", "10:30",
        sun_altitude_deg=sun["altitude_deg"],
        shadow_bearing_deg=shadow_brg,
    )
    assert [c["id"] for c in res["consistent"]] == ["paris"]
    assert {c["id"] for c in res["eliminated"]} == {"sydney", "tokyo"}


def test_shadow_finder_local_solar_mode_and_validation():
    res = shadow_finder.find_shadow_bands(
        "2026-03-21", "12:00",
        sun_altitude_deg=45.0, time_mode="local_solar",
        step_deg=5.0, alt_tol_deg=4.0,
    )
    assert res["match_count"] > 0
    with pytest.raises(ValueError):
        shadow_finder.find_shadow_bands("2026-06-21", "12:00")
    with pytest.raises(ValueError):
        shadow_finder.find_shadow_bands(
            "2026-06-21", "12:00", object_height=-1.0, shadow_length=2.0
        )
