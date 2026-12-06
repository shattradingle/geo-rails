"""TDD tests for geo_rails.multi_frame (story-chain cross-frame spatial intersection)."""

from __future__ import annotations

import pytest

from geo_rails import multi_frame


def test_intersect_frame_candidates_collapses_ambiguous_singles_to_shared_block() -> None:
    # Frame A has 3 London red-brick guesses; Frame B (taken 120s later) has 3 guesses;
    # only Covent Garden overlaps within walking distance (~200m).
    f1 = multi_frame.FrameHypotheses(
        frame_id="story_1",
        timestamp_s=1000.0,
        candidates=(
            {"label": "Covent Garden brick", "lat": 51.5129, "lon": -0.1280, "score": 0.6},
            {"label": "Chelsea brick", "lat": 51.4875, "lon": -0.1687, "score": 0.8},
            {"label": "Islington brick", "lat": 51.5362, "lon": -0.1033, "score": 0.7},
        ),
    )
    f2 = multi_frame.FrameHypotheses(
        frame_id="story_2",
        timestamp_s=1120.0,
        candidates=(
            {"label": "West Street alley", "lat": 51.5135, "lon": -0.1275, "score": 0.65},
            {"label": "Shoreditch lane", "lat": 51.5245, "lon": -0.0780, "score": 0.9},
        ),
    )
    res = multi_frame.intersect_frame_candidates([f1, f2], max_speed_mps=1.8, buffer_m=80.0)
    assert res["count"] == 1
    top = res["clusters"][0]
    assert top["frame_count"] == 2
    assert abs(top["lat"] - 51.5132) < 0.002
    assert abs(top["lon"] + 0.12775) < 0.002
    assert top["spread_m"] < 150.0


def test_intersect_contradictory_far_frames_returns_empty_not_fake_merge() -> None:
    f1 = multi_frame.FrameHypotheses("a", 0.0, ({"label": "London", "lat": 51.51, "lon": -0.12, "score": 0.9},))
    f2 = multi_frame.FrameHypotheses("b", 60.0, ({"label": "Paris", "lat": 48.85, "lon": 2.35, "score": 0.9},))
    res = multi_frame.intersect_frame_candidates([f1, f2])
    assert res["count"] == 0
    assert res["clusters"] == []


def test_intersect_missing_timestamps_uses_default_radius_and_rejects_bad_input() -> None:
    f1 = multi_frame.FrameHypotheses("a", None, ({"label": "P1", "lat": 51.5100, "lon": -0.1277, "score": 0.5},))
    f2 = multi_frame.FrameHypotheses("b", None, ({"label": "P2", "lat": 51.5110, "lon": -0.1275, "score": 0.5},))
    res = multi_frame.intersect_frame_candidates([f1, f2], default_radius_m=300.0)
    assert res["count"] == 1
    with pytest.raises(ValueError):
        multi_frame.intersect_frame_candidates([f1])
