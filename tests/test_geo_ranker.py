"""Tests for geodesic DBSCAN clustering, GeoRanker distance reranking & GeoRouter."""

from __future__ import annotations

import pytest

from geo_rails import geo_ranker


def test_geodesic_dbscan_groups_multi_source_cluster_and_flags_outlier():
    pts = [
        {"lat": 51.5074, "lon": -0.1278, "source": "plonk"},
        {"lat": 51.5082, "lon": -0.1270, "source": "geoclip"},
        {"lat": 51.5079, "lon": -0.1285, "source": "ocr"},
        {"lat": 48.8566, "lon": 2.3522, "source": "vpr"},  # Paris outlier
    ]
    res = geo_ranker.geodesic_dbscan(pts, eps_m=300.0, min_samples=2)
    assert res["cluster_count"] == 1
    assert res["clusters"][0]["count"] == 3
    assert res["clusters"][0]["source_diversity"] == 3
    assert res["noise_indices"] == [3]


def test_distance_aware_rerank_beats_single_source_high_score_outlier():
    # Single noisy GeoCLIP hit in Rome has higher raw score (0.82),
    # while three independent sources (PLONK, OCR, StreetCLIP) agree within 6 km in Milan!
    cands = [
        {"id": "rome_outlier", "lat": 41.9028, "lon": 12.4964, "score": 0.82, "source": "geoclip"},
        {"id": "milan_plonk", "lat": 45.4642, "lon": 9.1900, "score": 0.70, "source": "plonk"},
        {"id": "milan_ocr", "lat": 45.4700, "lon": 9.1950, "score": 0.68, "source": "ocr"},
        {"id": "milan_clip", "lat": 45.4590, "lon": 9.1850, "score": 0.66, "source": "streetclip"},
    ]
    ranked = geo_ranker.distance_aware_rerank(cands, sigma_km=20.0)
    assert ranked[0]["id"].startswith("milan_")
    assert len(ranked[0]["agreeing_sources"]) == 3
    assert ranked[0]["fused_score"] > ranked[-1]["fused_score"]


def test_route_paradigm_selects_expected_strategies():
    assert geo_ranker.route_paradigm(has_gps_exif=True)["paradigm"] == "exif_verify"
    assert geo_ranker.route_paradigm(is_indoor=True)["paradigm"] == "indoor_forensics"
    assert geo_ranker.route_paradigm(ocr_hits=3)["paradigm"] == "exact_text_first"
    assert geo_ranker.route_paradigm(has_mountain_skyline=True)["paradigm"] == "terrain_skyline"
    assert geo_ranker.route_paradigm(localizability=0.8)["paradigm"] == "street_vpr_snap"
    assert geo_ranker.route_paradigm()["paradigm"] == "broad_hybrid_search"

    with pytest.raises(ValueError):
        geo_ranker.geodesic_dbscan([], eps_m=-10.0)
