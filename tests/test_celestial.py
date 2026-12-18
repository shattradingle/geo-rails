"""Tests for lunar position, illumination, twilight times and day-length latitude solver."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from geo_rails import celestial


def test_moon_position_and_illumination_sanity():
    dt = datetime(2026, 6, 29, 22, 0, tzinfo=UTC)
    pos = celestial.moon_position(51.5074, -0.1278, dt)
    assert 0.0 <= pos["azimuth_deg"] < 360.0
    assert -90.0 <= pos["altitude_deg"] <= 90.0
    assert 350_000.0 <= pos["distance_km"] <= 410_000.0

    illum = celestial.moon_illumination(dt)
    assert 0.0 <= illum["fraction"] <= 1.0
    assert 0.0 <= illum["phase"] < 1.0
    assert illum["phase_name"] in {
        "new_moon", "waxing_crescent", "first_quarter", "waxing_gibbous",
        "full_moon", "waning_gibbous", "last_quarter", "waning_crescent",
    }


def test_solar_twilight_times_and_day_length_latitude_solver():
    # London on June 21 has ~16.6 hours of daylight; Quito (~0 deg lat) has ~12.1 hours.
    lon_solstice = celestial.solar_twilight_times(51.5074, -0.1278, "2026-06-21")
    assert 16.2 <= lon_solstice["day_length_hours"] <= 17.0
    assert lon_solstice["civil_dawn"] < lon_solstice["sunrise"] < lon_solstice["sunset"] < lon_solstice["civil_dusk"]

    eq_solstice = celestial.solar_twilight_times(-0.18, -78.47, "2026-06-21")
    assert 11.8 <= eq_solstice["day_length_hours"] <= 12.4

    # Invert London's 16.6h summer solstice day length -> narrows tightly around 51-52 deg N!
    solved = celestial.solve_lat_from_day_length("2026-06-21", lon_solstice["day_length_hours"], tol_hours=0.25)
    assert solved["lat_band"] is not None
    assert solved["lat_band"][0] <= 51.5 <= solved["lat_band"][1]
    assert solved["lat_band"][1] - solved["lat_band"][0] <= 6.0

    with pytest.raises(ValueError):
        celestial.solve_lat_from_day_length("2026-06-21", 26.0)
