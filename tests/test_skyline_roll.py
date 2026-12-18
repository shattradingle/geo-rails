"""Tests for roll-aware skyline matching, DEM corridor scan and overlay rendering."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from geo_rails import skyline


def _synthetic_horizon() -> np.ndarray:
    az = np.arange(360.0)
    horizon = np.full(360, 1.5, dtype=np.float64)
    for centre, width, height in (
        (25.0, 9.0, 4.5),
        (95.0, 14.0, 8.0),
        (165.0, 7.0, 3.8),
        (230.0, 16.0, 6.5),
        (305.0, 11.0, 5.2),
    ):
        diff = ((az - centre + 180.0) % 360.0) - 180.0
        horizon += height * np.exp(-0.5 * (diff / width) ** 2)
    return horizon


def _project_tilted_ridge(
    horizon: np.ndarray,
    heading: float,
    fov: float,
    roll_deg: float,
    pitch_deg: float = 0.0,
    aspect: float = 4.0 / 3.0,
    n_samples: int = 120,
) -> np.ndarray:
    f_norm = 0.5 / math.tan(math.radians(fov * 0.5))
    u = np.linspace(-0.5, 0.5, n_samples)
    x_deg = np.degrees(np.arctan2(u, f_norm))
    xc = x_deg - float(np.mean(x_deg))
    bearings = (heading + x_deg) % 360.0
    dem_el = np.interp(bearings, np.arange(360.0), horizon, period=360.0)
    apparent_deg = dem_el - pitch_deg + math.tan(math.radians(roll_deg)) * xc
    return np.clip(0.5 + aspect * f_norm * np.tan(np.radians(apparent_deg)), 0.0, 1.0)


def test_match_skyline_roll_recovers_tilted_camera_where_level_fails():
    horizon = _synthetic_horizon()
    tilted = _project_tilted_ridge(horizon, heading=112.0, fov=60.0, roll_deg=1.6, pitch_deg=1.2)
    solved = skyline.match_skyline_roll(
        tilted, horizon, fov_candidates=(45.0, 60.0, 75.0), roll_max_deg=2.5
    )
    level_only = skyline.match_skyline_roll(
        tilted, horizon, fov_candidates=(45.0, 60.0, 75.0), roll_max_deg=0.0
    )
    assert solved["best_heading_deg"] == pytest.approx(112.0, abs=1.5)
    assert solved["best_fov_deg"] == 60.0
    assert solved["roll_deg"] == pytest.approx(1.6, abs=0.2)
    assert solved["rms_deg"] < 0.15
    assert solved["rms_deg"] < level_only["rms_deg"]
    assert solved["zero_roll_rms_deg"] > solved["rms_deg"] * 3.0
    assert solved["score"] > level_only["score"]


def test_match_skyline_roll_validation():
    horizon = _synthetic_horizon()
    with pytest.raises(ValueError):
        skyline.match_skyline_roll(np.array([0.1, 0.2, 0.3]), horizon)
    with pytest.raises(ValueError):
        skyline.match_skyline_roll(np.array([0.1, np.nan, 0.3, 0.4]), horizon)
    with pytest.raises(ValueError):
        skyline.match_skyline_roll(np.linspace(0.2, 0.6, 40), horizon, roll_max_deg=25.0)


def test_scan_terrain_corridor_and_rank_sites():
    # Build a synthetic DEM mosaic with a prominent ridge north of (46.0, 7.0).
    zoom = 11
    tile_x0, tile_y0 = 1063, 728
    size = 512
    elev = np.full((size, size), 500.0, dtype=np.float32)
    # Place a steep mountain block on the upper half of the grid.
    elev[40:140, 200:340] = 2400.0
    grid = skyline.DEMGrid(elev, zoom=zoom, tile_x0=tile_x0, tile_y0=tile_y0)

    # Convert pixel centers back to lat/lon for test sites.
    world = 256 * (2**zoom)
    def px_to_ll(px: float, py: float) -> tuple[float, float]:
        lon = (tile_x0 * 256 + px) / world * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (tile_y0 * 256 + py) / world))))
        return lat, lon

    true_site = px_to_ll(260.0, 220.0)
    near_site = px_to_ll(262.0, 222.0)
    flat_site = px_to_ll(60.0, 440.0)

    clusters = skyline.scan_terrain_corridor(
        grid, [true_site, near_site, flat_site],
        max_dist_km=6.0, min_relief_deg=2.0, cluster_km=2.0, n_az=90,
    )
    assert clusters
    assert clusters[0].hit_count >= 2
    assert clusters[0].extent_m >= 0.0

    true_horizon = skyline.raycast_horizon(grid, *true_site, max_dist_km=6.0, n_az=360)
    photo_ridge = _project_tilted_ridge(true_horizon, heading=5.0, fov=60.0, roll_deg=-1.1)
    ranked = skyline.rank_skyline_sites(
        photo_ridge, [flat_site, true_site], grid,
        max_dist_km=6.0, roll_max_deg=2.0, top_k=2,
    )
    assert len(ranked) == 2
    assert ranked[0]["lat"] == pytest.approx(true_site[0], abs=1e-5)
    assert ranked[0]["score"] > ranked[1]["score"]


def test_render_skyline_overlay_writes_png(tmp_path):
    horizon = _synthetic_horizon()
    photo = _project_tilted_ridge(horizon, heading=95.0, fov=60.0, roll_deg=1.0)
    fit = skyline.match_skyline_roll(photo, horizon, roll_max_deg=2.0)
    img_path = tmp_path / "scene.jpg"
    Image.new("RGB", (320, 240), (90, 140, 210)).save(img_path)
    out = skyline.render_skyline_overlay(
        img_path, photo, horizon, fit, tmp_path / "overlay.png"
    )
    assert out.is_file()
    with Image.open(out) as rendered:
        assert rendered.size == (320, 240)
