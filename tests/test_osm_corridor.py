"""Tests for OSM corridor sampling, segment intersection and road-geometry scanning."""

from __future__ import annotations

import pytest

from geo_rails import geo_math, osm_corridor


def test_sample_corridor_points_uniform_spacing():
    p0 = (46.0, 7.0)
    p1 = geo_math.step_along_bearing(p0[0], p0[1], 90.0, 1000.0)
    pts = osm_corridor.sample_corridor_points(
        [{"id": "w1", "geometry": [{"lat": p0[0], "lon": p0[1]}, {"lat": p1[0], "lon": p1[1]}]}],
        step_m=250.0,
    )
    assert len(pts) in (4, 5)
    assert pts[0]["bearing_deg"] == pytest.approx(90.0, abs=1.0)


def test_find_line_intersections_without_shared_osm_node():
    center = (51.5, -0.1)
    # North-South railway crossing an East-West river at (51.5, -0.1) with no shared vertex.
    rail = {
        "id": "rail1",
        "geometry": [
            geo_math.step_along_bearing(*center, 180.0, 300.0),
            geo_math.step_along_bearing(*center, 0.0, 300.0),
        ],
    }
    river = {
        "id": "riv1",
        "geometry": [
            geo_math.step_along_bearing(*center, 270.0, 300.0),
            geo_math.step_along_bearing(*center, 90.0, 300.0),
        ],
    }
    hits = osm_corridor.find_line_intersections([rail], [river])
    assert len(hits) == 1
    assert geo_math.distance_m(center[0], center[1], hits[0]["lat"], hits[0]["lon"]) < 2.0
    assert hits[0]["crossing_angle_deg"] == pytest.approx(90.0, abs=1.0)


def test_scan_road_geometry_matches_bearing_bend_and_feature_side():
    p0 = (48.85, 2.35)
    p1 = geo_math.step_along_bearing(*p0, 0.0, 150.0)     # North
    p2 = geo_math.step_along_bearing(*p1, 45.0, 150.0)    # 45-deg right bend NE
    road = {"id": "r1", "tags": {"name": "Rue Test"}, "geometry": [p0, p1, p2]}

    # Place a river feature 80 m to the LEFT (west) of the first northbound segment.
    mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
    river_left = geo_math.step_along_bearing(*mid, 270.0, 80.0)

    matched = osm_corridor.scan_road_geometry(
        [road],
        target_bearing_deg=5.0,
        bearing_tol_deg=15.0,
        min_bend_deg=30.0,
        bend_direction="right",
        nearby_features=[river_left],
        feature_side="left",
        feature_max_dist_m=150.0,
    )
    assert len(matched) == 1
    assert matched[0]["name"] == "Rue Test"
    assert matched[0]["next_bend_deg"] == pytest.approx(45.0, abs=2.0)

    # Requiring the feature on the RIGHT must reject this segment.
    wrong_side = osm_corridor.scan_road_geometry(
        [road],
        target_bearing_deg=5.0,
        bearing_tol_deg=15.0,
        min_bend_deg=30.0,
        bend_direction="right",
        nearby_features=[river_left],
        feature_side="right",
        feature_max_dist_m=150.0,
    )
    assert wrong_side == []
