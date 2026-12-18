"""Tests for TracePoint-style 2-point alignment ray intersection & error ellipses."""

from __future__ import annotations

import pytest

from geo_rails import geo_math, ray_intersect


def _alignment_from_cam(
    name: str, cam: tuple[float, float], bearing: float, near_m: float, far_m: float
) -> ray_intersect.AlignmentRay:
    near = geo_math.step_along_bearing(cam[0], cam[1], bearing, near_m)
    far = geo_math.step_along_bearing(cam[0], cam[1], bearing, far_m)
    return ray_intersect.AlignmentRay(name, near[0], near[1], far[0], far[1])


def test_two_and_four_alignment_rays_pin_camera_with_error_ellipse():
    cam = (52.3988, 13.0585)  # Potsdam
    r1 = _alignment_from_cam("spire_line", cam, 25.0, 120.0, 480.0)
    r2 = _alignment_from_cam("bridge_line", cam, 110.0, 90.0, 350.0)
    r3 = _alignment_from_cam("tower_line", cam, 195.0, 150.0, 520.0)
    r4 = _alignment_from_cam("chimney_line", cam, 290.0, 110.0, 410.0)

    two = ray_intersect.intersect_alignment_rays([r1, r2])
    assert geo_math.distance_m(cam[0], cam[1], two["lat"], two["lon"]) < 2.0
    assert two["behind_rays"] == []
    assert two["error_ellipse"]["semi_major_95_m"] > two["error_ellipse"]["semi_major_80_m"]

    four = ray_intersect.intersect_alignment_rays([r1, r2, r3, r4])
    assert geo_math.distance_m(cam[0], cam[1], four["lat"], four["lon"]) < 2.0
    assert four["rms_residual_m"] < 1.5
    assert len(four["leave_one_out"]) == 4

    poly = ray_intersect.ellipse_polygon(
        four["lat"],
        four["lon"],
        four["error_ellipse"]["semi_major_80_m"],
        four["error_ellipse"]["semi_minor_80_m"],
        four["error_ellipse"]["major_axis_bearing_deg"],
        n_points=32,
    )
    assert len(poly) == 32


def test_leave_one_out_identifies_bad_landmark_ray():
    cam = (51.5000, -0.1200)
    r1 = _alignment_from_cam("good1", cam, 15.0, 100.0, 400.0)
    r2 = _alignment_from_cam("good2", cam, 100.0, 100.0, 400.0)
    r3 = _alignment_from_cam("good3", cam, 210.0, 100.0, 400.0)
    # Shift r4's near point sideways by 40 m so it's a corrupted outlier.
    bad_near = geo_math.step_along_bearing(cam[0], cam[1], 300.0, 100.0)
    bad_near = geo_math.step_along_bearing(bad_near[0], bad_near[1], 30.0, 40.0)
    bad_far = geo_math.step_along_bearing(cam[0], cam[1], 300.0, 400.0)
    r4 = ray_intersect.AlignmentRay("bad_outlier", bad_near[0], bad_near[1], bad_far[0], bad_far[1])

    res = ray_intersect.intersect_alignment_rays([r1, r2, r3, r4])
    assert res["leave_one_out"][0]["dropped"] == "bad_outlier"
    assert res["leave_one_out"][0]["rms_without_m"] < 1.5


def test_alignment_rays_validation_and_collinear_rejection():
    cam = (48.0, 2.0)
    r1 = _alignment_from_cam("a", cam, 40.0, 100.0, 300.0)
    r2 = _alignment_from_cam("b", cam, 40.2, 120.0, 350.0)
    with pytest.raises(ValueError, match="collinear"):
        ray_intersect.intersect_alignment_rays([r1, r2])
    with pytest.raises(ValueError):
        ray_intersect.intersect_alignment_rays([r1])
