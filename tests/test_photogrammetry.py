"""Tests for China datum conversion, pinhole photogrammetry, occlusion and pier spacing."""

from __future__ import annotations

import math

import pytest

from geo_rails import geo_math
from geo_rails import photogrammetry as pg


def test_china_datum_roundtrips_and_outside_china_noop():
    # Beijing Tiananmen Square: GCJ-02 shifts by ~300-600 m from WGS84.
    lat, lon = 39.908722, 116.397499
    glat, glon = pg.wgs84_to_gcj02(lat, lon)
    offset_m = geo_math.distance_m(lat, lon, glat, glon)
    assert 200.0 < offset_m < 800.0

    rlat, rlon = pg.gcj02_to_wgs84(glat, glon)
    assert geo_math.distance_m(lat, lon, rlat, rlon) < 0.05

    blat, blon = pg.wgs84_to_bd09(lat, lon)
    assert geo_math.distance_m(glat, glon, blat, blon) > 400.0
    wlat, wlon = pg.bd09_to_wgs84(blat, blon)
    assert geo_math.distance_m(lat, lon, wlat, wlon) < 2.0

    assert pg.convert_datum(lat, lon, "wgs84", "gcj02") == (glat, glon)
    # London is outside China -> unchanged under GCJ-02.
    assert pg.wgs84_to_gcj02(51.5074, -0.1278) == (51.5074, -0.1278)
    with pytest.raises(ValueError):
        pg.convert_datum(lat, lon, "wgs84", "nad83")


def test_pinhole_photogrammetry_and_distance_ring():
    hfov, vfov = pg.fov_from_equiv_focal(26.0, (4.0, 3.0))
    assert 65.0 < hfov < 75.0
    assert 50.0 < vfov < 60.0

    # 10 m utility pole occupying 200 px in a 2000 px wide 60 deg HFOV frame.
    f = pg.focal_px(2000.0, 60.0)
    expected_dist = 10.0 * f / 200.0
    est = pg.distance_from_size(10.0, 200.0, 2000.0, 60.0, size_tol_frac=0.1)
    assert est["distance_m"] == pytest.approx(expected_dist, rel=1e-3)
    assert est["min_distance_m"] < est["distance_m"] < est["max_distance_m"]
    assert pg.size_from_distance(200.0, est["distance_m"], 2000.0, 60.0) == pytest.approx(10.0, rel=1e-2)

    ring = pg.distance_ring_points(51.5, -0.1, 250.0, n_points=36)
    assert len(ring) == 36
    assert all(geo_math.distance_m(51.5, -0.1, r[0], r[1]) == pytest.approx(250.0, abs=3.0) for r in ring)


def test_frame_prediction_and_occlusion():
    cam_lat, cam_lon = 51.5000, -0.1000
    near_pt = geo_math.step_along_bearing(cam_lat, cam_lon, 90.0, 200.0)
    far_pt = geo_math.step_along_bearing(cam_lat, cam_lon, 90.2, 600.0)
    side_pt = geo_math.step_along_bearing(cam_lat, cam_lon, 105.0, 300.0)

    preds = pg.predict_landmarks_in_frame(
        cam_lat, cam_lon, 10.0, heading_deg=90.0, hfov_deg=60.0,
        width_px=1000, height_px=750,
        landmarks=[
            {"name": "near_tower", "lat": near_pt[0], "lon": near_pt[1], "elev_m": 60.0},
            {"name": "far_hill", "lat": far_pt[0], "lon": far_pt[1], "elev_m": 100.0},
            {"name": "side_building", "lat": side_pt[0], "lon": side_pt[1], "elev_m": 25.0},
        ],
    )
    by_name = {p.name: p for p in preds}
    assert by_name["near_tower"].in_frame is True
    assert by_name["near_tower"].px == pytest.approx(500.0, abs=2.0)
    assert by_name["near_tower"].occluded_by is None
    assert by_name["far_hill"].occluded_by == "near_tower"
    assert by_name["side_building"].in_frame is True
    assert by_name["side_building"].px > 700.0


def test_solve_camera_from_pier_spacing_recovers_exact_camera():
    # Straight railway viaduct running East-West at lat=35.0, lon=135.0 (length 800 m).
    lat0, lon0 = 35.0, 135.0
    p_start = geo_math.step_along_bearing(lat0, lon0, 270.0, 400.0)
    p_end = geo_math.step_along_bearing(lat0, lon0, 90.0, 400.0)

    # True camera 180 m south of the viaduct, offset 90 m west, facing 38 deg NE, hfov=60 deg.
    mid_west = geo_math.step_along_bearing(lat0, lon0, 270.0, 90.0)
    cam_true = geo_math.step_along_bearing(mid_west[0], mid_west[1], 180.0, 180.0)
    heading_true = 38.0
    hfov_true = 60.0
    width_px = 1600
    f = pg.focal_px(width_px, hfov_true)

    # 10 evenly spaced viaduct piers every 32 m along the line.
    piers = [
        geo_math.step_along_bearing(lat0, lon0, 90.0, -40.0 + k * 32.0)
        for k in range(10)
    ]
    pier_cols: list[float] = []
    for pier in piers:
        brg = geo_math.bearing_between(cam_true[0], cam_true[1], pier[0], pier[1])
        d_az = (brg - heading_true + 180.0) % 360.0 - 180.0
        col = width_px * 0.5 + f * math.tan(math.radians(d_az))
        pier_cols.append(col)

    # Without an anchor pier, perp distance + spacing are solved cleanly (along-line flagged ambiguous).
    unanchored = pg.solve_camera_from_spacing(
        [p_start, p_end],
        pier_cols,
        width_px,
        hfov_candidates=(50.0, 60.0, 70.0),
        spacing_m=32.0,
        perp_range_m=(-280.0, -20.0),
        coarse_step_m=20.0,
        refine_step_m=2.0,
    )
    assert unanchored["along_line_ambiguous"] is True
    assert unanchored["perp_distance_m"] == pytest.approx(180.0, abs=6.0)
    assert unanchored["estimated_spacing_m"] == pytest.approx(32.0, abs=1.0)

    # With pier 0 anchored and calibrated HFOV (e.g. from EXIF/skyline), pins exact 2D camera < 2 m!
    solved = pg.solve_camera_from_spacing(
        [p_start, p_end],
        pier_cols,
        width_px,
        hfov_candidates=(60.0,),
        spacing_m=32.0,
        anchor_latlon=piers[0],
        anchor_index=0,
        along_range_m=(-240.0, 240.0),
        perp_range_m=(-280.0, -20.0),
        coarse_step_m=40.0,
        refine_step_m=4.0,
    )
    err_m = geo_math.distance_m(cam_true[0], cam_true[1], solved["lat"], solved["lon"])
    assert solved["along_line_ambiguous"] is False
    assert err_m < 1.5
    assert solved["heading_deg"] == pytest.approx(heading_true, abs=0.5)
    assert solved["hfov_deg"] == 60.0
    assert solved["estimated_spacing_m"] == pytest.approx(32.0, abs=0.1)
    assert solved["spacing_cv"] < 0.002
