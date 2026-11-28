import math

import pytest

from geo_rails import pose
from geo_rails.geo_math import distance_m

CAM_LAT, CAM_LON = 51.5046, -0.0197
CAM_HEADING, CAM_PITCH, CAM_HFOV = 105.0, -8.0, 80.0
IMG_W, IMG_H = 1600, 900
SITES = {
    "HSBC": (51.50420, -0.01810, 200.0),
    "Barclays": (51.50555, -0.01275, 156.0),
    "O2": (51.50300, 0.00320, 55.0),
    "UpperBank": (51.50255, -0.01680, 150.0),
    "JPMorgan": (51.50270, -0.01480, 110.0),
    "5Canada": (51.50520, -0.01550, 120.0),
}


def _project_exact(lat, lon, elev):
    """Independent pinhole projection of one ENU site from the One Canada Square camera."""
    kx = 111320.0 * math.cos(math.radians(CAM_LAT))
    x = (lon - CAM_LON) * kx
    y = (lat - CAM_LAT) * 110574.0
    z = elev - 150.0
    yaw, pitch, roll = map(math.radians, (CAM_HEADING, CAM_PITCH, 0.0))
    fwd = [math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)]
    r0 = [math.cos(yaw), -math.sin(yaw), 0.0]
    u0 = [
        r0[1] * fwd[2] - r0[2] * fwd[1],
        r0[2] * fwd[0] - r0[0] * fwd[2],
        r0[0] * fwd[1] - r0[1] * fwd[0],
    ]
    right = [r0[i] * math.cos(roll) + u0[i] * math.sin(roll) for i in range(3)]
    up = [-r0[i] * math.sin(roll) + u0[i] * math.cos(roll) for i in range(3)]
    v = [x, y, z]
    depth = sum(v[i] * fwd[i] for i in range(3))
    assert depth > 0
    focal = (IMG_W / 2) / math.tan(math.radians(CAM_HFOV) / 2)
    px = IMG_W / 2 + focal * sum(v[i] * right[i] for i in range(3)) / depth
    py = IMG_H / 2 - focal * sum(v[i] * up[i] for i in range(3)) / depth
    return px, py


def _landmarks():
    rows = []
    for name, (lat, lon, elev) in SITES.items():
        px, py = _project_exact(lat, lon, elev)
        rows.append(pose.Landmark(name, px, py, lat, lon, elev))
    return rows


def test_resection_recovers_canary_wharf_camera_within_tolerances():
    result = pose.solve_pose(_landmarks(), IMG_W, IMG_H, mc_trials=30)
    assert distance_m(CAM_LAT, CAM_LON, result["lat"], result["lon"]) < 5.0
    assert abs(result["height_m"] - 150.0) < 5.0
    heading_error = abs((result["heading_deg"] - CAM_HEADING + 180) % 360 - 180)
    assert heading_error < 1.0
    assert abs(result["pitch_deg"] - CAM_PITCH) < 1.0
    assert result["reproj_rms_px"] < 1.0
    assert 0.0 < result["error_radius_m"] < 15.0
    assert result["loo_suspect"] == []


def test_leave_one_out_flags_a_corrupted_landmark():
    rows = _landmarks()
    corrupted = [
        pose.Landmark(r.name, r.px + 180.0, r.py - 90.0, r.lat, r.lon, r.elev_m)
        if r.name == "O2"
        else r
        for r in rows
    ]
    result = pose.solve_pose(corrupted, IMG_W, IMG_H, mc_trials=10)
    assert "O2" in result["loo_suspect"]
    assert result["leave_one_out"]["O2"]["rest_rms_px"] < 1.0


def test_rejects_too_few_and_malformed_landmarks():
    rows = _landmarks()[:3]
    with pytest.raises(ValueError):
        pose.solve_pose(rows, IMG_W, IMG_H)
    bad = [pose.Landmark("x", math.nan, 0.0, CAM_LAT, CAM_LON, 10.0), *_landmarks()[1:]]
    with pytest.raises(ValueError):
        pose.solve_pose(bad, IMG_W, IMG_H)
    with pytest.raises(ValueError):
        pose.solve_pose(_landmarks(), 0, IMG_H)
