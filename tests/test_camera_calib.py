"""Tests for Manhattan-world vanishing-point single-image camera calibration."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from geo_rails import camera_calib


def test_calibrate_from_orthogonal_vps_recovers_exact_focal_roll_and_pitch():
    w, h = 1600, 1200
    cx, cy = w * 0.5, h * 0.5
    f_true = 1200.0
    roll_deg = 2.5
    pitch_deg = 4.0

    # Construct 2 orthogonal horizontal 3D directions rotated by yaw=35 deg, pitch, roll.
    yaw = math.radians(35.0)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    def project_dir(dx: float, dy: float, dz: float) -> tuple[float, float]:
        # World X=east, Y=up, Z=forward. Apply yaw -> pitch -> roll.
        x1 = dx * math.cos(yaw) + dz * math.sin(yaw)
        y1 = dy
        z1 = -dx * math.sin(yaw) + dz * math.cos(yaw)
        x2 = x1
        y2 = y1 * math.cos(pitch) - z1 * math.sin(pitch)
        z2 = y1 * math.sin(pitch) + z1 * math.cos(pitch)
        x3 = x2 * math.cos(roll) - y2 * math.sin(roll)
        y3 = x2 * math.sin(roll) + y2 * math.cos(roll)
        z3 = z2
        return cx + f_true * (x3 / z3), cy - f_true * (y3 / z3)

    vp1 = project_dir(1.0, 0.0, 0.0)
    vp2 = project_dir(0.0, 0.0, 1.0)
    res = camera_calib.calibrate_from_vps(vp1, vp2, w, h)
    assert res["focal_px"] == pytest.approx(f_true, abs=2.0)
    assert abs(res["roll_deg"]) == pytest.approx(roll_deg, abs=0.2)
    assert abs(res["pitch_deg"]) == pytest.approx(pitch_deg, abs=0.2)


def test_calibrate_from_synthetic_manhattan_image(tmp_path):
    w, h = 800, 600
    vp_left = (-450.0, 300.0)
    vp_right = (1350.0, 300.0)
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    # Draw strong dark lines converging to vp_left and vp_right.
    for t in np.linspace(80, 520, 8):
        p_mid = (400, int(t))
        p_l = (int(vp_left[0] + 0.58 * (p_mid[0] - vp_left[0])), int(vp_left[1] + 0.58 * (p_mid[1] - vp_left[1])))
        p_r = (int(vp_right[0] + 0.58 * (p_mid[0] - vp_right[0])), int(vp_right[1] + 0.58 * (p_mid[1] - vp_right[1])))
        cv2.line(img, p_l, p_mid, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.line(img, p_mid, p_r, (20, 20, 20), 2, cv2.LINE_AA)
    path = tmp_path / "building.png"
    cv2.imwrite(str(path), img)
    out = camera_calib.calibrate_from_image(path)
    assert out["ok"] is True
    expected_f = math.sqrt((400.0 - vp_left[0]) * (vp_right[0] - 400.0))
    assert out["focal_px"] == pytest.approx(expected_f, rel=0.06)
    assert abs(out["roll_deg"]) < 1.0

    # Segment intersection helper sanity + parallel rejection.
    vx, vy = camera_calib.intersect_segments((0, 0, 10, 10), (0, 10, 10, 0))
    assert (vx, vy) == pytest.approx((5.0, 5.0))
    with pytest.raises(ValueError):
        camera_calib.intersect_segments((0, 0, 10, 0), (0, 5, 10, 5))
