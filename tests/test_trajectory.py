"""Tests for kinematic Viterbi multi-photo / video trajectory solver."""

from __future__ import annotations

import pytest

from geo_rails import geo_math, trajectory


def test_viterbi_disambiguates_moving_video_sequence():
    # True walk: 3 consecutive frames spaced 150 m apart every 100 seconds in London.
    # Each frame also has a higher-scoring look-alike decoy in Paris or Berlin!
    p0 = (51.5000, -0.1200)
    p1 = geo_math.step_along_bearing(*p0, 90.0, 150.0)
    p2 = geo_math.step_along_bearing(*p1, 90.0, 150.0)

    frames = [
        {
            "frame_id": "f0",
            "timestamp_s": 0.0,
            "candidates": [
                {"id": "paris_decoy", "lat": 48.8566, "lon": 2.3522, "score": 0.88},
                {"id": "lon_0", "lat": p0[0], "lon": p0[1], "score": 0.72},
            ],
        },
        {
            "frame_id": "f1",
            "timestamp_s": 100.0,
            "candidates": [
                {"id": "berlin_decoy", "lat": 52.5200, "lon": 13.4050, "score": 0.90},
                {"id": "lon_1", "lat": p1[0], "lon": p1[1], "score": 0.70},
            ],
        },
        {
            "frame_id": "f2",
            "timestamp_s": 200.0,
            "candidates": [
                {"id": "madrid_decoy", "lat": 40.4168, "lon": -3.7038, "score": 0.89},
                {"id": "lon_2", "lat": p2[0], "lon": p2[1], "score": 0.75},
            ],
        },
    ]

    res = trajectory.solve_trajectory(frames, max_speed_mps=2.5)
    assert res["feasible"] is True
    assert res["infeasible_hops"] == 0
    assert [step["candidate_id"] for step in res["path"]] == ["lon_0", "lon_1", "lon_2"]
    assert res["total_distance_m"] == pytest.approx(300.0, abs=10.0)


def test_trajectory_flags_impossible_teleport():
    frames = [
        {"frame_id": "f0", "timestamp_s": 0.0, "candidates": [{"id": "a", "lat": 51.5, "lon": -0.1, "score": 0.9}]},
        {"frame_id": "f1", "timestamp_s": 10.0, "candidates": [{"id": "b", "lat": 35.68, "lon": 139.65, "score": 0.9}]},
    ]
    res = trajectory.solve_trajectory(frames, max_speed_mps=30.0)
    assert res["feasible"] is False
    assert res["infeasible_hops"] == 1

    with pytest.raises(ValueError):
        trajectory.solve_trajectory([frames[0]])
