"""Bellingcat challenge gaps: centroid fallback, off-road rails, typology reject."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from geo_rails import _scene_gate, cluster, sat_scan, solver


def _png(path: Path, colour: tuple[int, int, int] = (80, 120, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), colour).save(path)
    return path


def _intake(image: Path) -> dict:
    return {"media": str(image), "image": str(image), "is_video": False,
            "video": None, "audio": None, "ocr": None, "pins": []}


def _hotspot(**overrides) -> dict:
    row = {"lat": 51.5, "lon": -0.12, "probability": 0.9, "count": 3,
           "bbox": (51.0, -1.0, 52.0, 0.0), "top_points": []}
    row.update(overrides)
    return row


def _members(*coords: tuple[float, float]) -> list[dict]:
    return [{"lat": lat, "lon": lon, "probability": 0.1} for lat, lon in coords]


# --- 1. centroid trap: merged cluster member fallback ----------------------


def test_member_points_dedupe_centroid_duplicates_and_cap() -> None:
    centroid = (51.5, -0.1)
    members = [
        (51.5, -0.1),           # the centroid itself
        (51.5001, -0.1),        # within 40 m of the centroid
        (51.6, -0.1),           # a real member
        (51.6001, -0.1),        # duplicate of the member above
        (51.7, -0.1),
        (51.8, -0.1),
        (51.9, -0.1),           # beyond the cap
    ]
    kept = cluster.dedupe_member_points(centroid, members, cap=3)
    assert kept == ((51.6, -0.1), (51.7, -0.1), (51.8, -0.1))


@pytest.mark.parametrize(
    "centroid,members,kwargs",
    [
        ((51.5, -0.1), [(91.0, 0.0)], {}),
        ((51.5, -0.1), [("51.6", -0.1)], {}),
        ((51.5, -0.1), [(True, -0.1)], {}),
        ((51.5, -0.1), [(51.6, -0.1)], {"cap": 0}),
        ((51.5, -0.1), [(51.6, -0.1)], {"min_km": float("nan")}),
    ],
)
def test_member_points_rejects_malformed_input(centroid, members, kwargs) -> None:
    with pytest.raises((TypeError, ValueError)):
        cluster.dedupe_member_points(centroid, members, **kwargs)


def test_sweep_falls_back_to_member_coords_after_centroid_miss(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = _png(tmp_path / "target.png")
    view = _png(tmp_path / "street.jpg")
    calls: list[tuple[float, float]] = []

    def fetch(lat, lon, _out_dir, **_kwargs):
        calls.append((lat, lon))
        if lat == pytest.approx(51.5):
            return []
        return [{"status": "ok", "path": str(view), "panoid": "p1"}]

    monkeypatch.setattr(solver.street_api, "fetch_street_views", fetch)
    monkeypatch.setattr(solver.match, "rank_candidates",
                        lambda *a, **k: [{"path": str(view), "inliers": 30,
                                          "dinov2_sim": 0.7, "combined_score": 0.9}])
    row = {"id": "h01", "label": "merged", "lat": 51.5, "lon": -0.1,
           "probability": 0.8, "members": [(51.6, -0.1), (51.5, -0.1)]}
    warnings: list[dict[str, str]] = []
    ranking, owner = solver._sweep_rank(
        image, [row], tmp_path, headings=(0,), match_timeout=1.0,
        use_vpr=False, screen_xfeat=False, warnings=warnings)
    assert ranking and owner[str(view)] == "h01"
    assert (51.6, -0.1) in calls
    assert not any("member points" in item["error"] for item in warnings)


def test_sweep_warns_once_when_centroid_and_members_are_dry(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = _png(tmp_path / "target.png")
    monkeypatch.setattr(solver.street_api, "fetch_street_views",
                        lambda *a, **k: [])
    row = {"id": "h01", "label": "merged", "lat": 51.5, "lon": -0.1,
           "probability": 0.8, "members": [(51.6, -0.1), (51.7, -0.1)]}
    warnings: list[dict[str, str]] = []
    ranking, _owner = solver._sweep_rank(
        image, [row], tmp_path, headings=(0,), match_timeout=1.0,
        use_vpr=False, screen_xfeat=False, warnings=warnings)
    assert ranking == []
    dry = [item for item in warnings if "member points" in item["error"]]
    assert len(dry) == 1 and "2 member points" in dry[0]["error"]


# --- 2. off-road fallback: DEM skyline + sat-scan ---------------------------


def _offroad_solve(tmp_path, monkeypatch, scene, members=()):
    image = _png(tmp_path / "target.png")
    hotspot = _hotspot(top_points=_members(*(members or ((51.6, -0.1),))))
    monkeypatch.setattr(solver, "_intake", lambda *a, **k: _intake(image))
    monkeypatch.setattr(solver, "_global_priors", lambda *a, **k: ([hotspot], []))
    monkeypatch.setattr(solver, "_cue_stage", lambda *a, **k: {
        "hard": [], "soft": [], "eliminated": [], "scene_context": scene,
        "typology": []})
    monkeypatch.setattr(solver.street_api, "fetch_street_views",
                        lambda *a, **k: [])
    return solver.solve_media(
        image, tmp_path / "case", run_ocr=False, run_cues=True,
        run_sweep=True, auto_mask=False)


def _patch_rails(monkeypatch, *, dem=None, sat=None) -> None:
    if dem is None:
        monkeypatch.setattr(solver.skyline, "extract_photo_ridge",
                            lambda *_a, **_k: np.zeros(8))
        monkeypatch.setattr(solver.skyline, "fetch_dem_mosaic",
                            lambda *_a, **_k: object())
        monkeypatch.setattr(solver.skyline, "raycast_horizon",
                            lambda *_a, **_k: np.zeros(8))
        monkeypatch.setattr(solver.skyline, "match_skyline",
                            lambda *_a, **_k: {"score": 0.44,
                                               "best_heading_deg": 90.0})
    else:
        monkeypatch.setattr(solver.skyline, "extract_photo_ridge",
                            lambda *_a, **_k: np.zeros(8))
        monkeypatch.setattr(solver.skyline, "fetch_dem_mosaic", dem)
    if sat is None:
        cell = SimpleNamespace(to_dict=lambda: {"lat": 51.6, "lon": -0.1,
                                                "score": 0.5})
        monkeypatch.setattr(sat_scan, "scan_bbox", lambda *_a, **_k: (cell,))
    else:
        monkeypatch.setattr(sat_scan, "scan_bbox", sat)


def test_offroad_scene_triggers_skyline_and_sat_when_sweep_is_empty(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_rails(monkeypatch)
    payload = _offroad_solve(
        tmp_path, monkeypatch,
        {"context": "nature_trail", "scores": {"nature_trail": 0.42,
                                               "open_water": 0.08,
                                               "road_street": 0.4}})
    offroad = payload["offroad"]
    assert offroad["triggered"] is True
    assert "nature_trail+open_water=0.50" == offroad["reason"]
    assert offroad["skyline"][0]["id"] == "h01"
    assert offroad["sat_scan"][0]["id"] == "h01"
    assert payload["decision"]["tier"] == "ABSTAIN"
    saved = json.loads((tmp_path / "case" / "board.json").read_text())
    sources = {e["source"] for e in saved["candidates"]["h01"]["evidence"]}
    assert "offroad_skyline" in sources


def test_offroad_rails_degrade_to_warnings_not_an_abort(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def dem(*_a, **_k):
        raise RuntimeError("DEM tile server offline")

    def sat(*_a, **_k):
        raise sat_scan.ScanError("every cell failed to fetch any tile")

    _patch_rails(monkeypatch, dem=dem, sat=sat)
    payload = _offroad_solve(
        tmp_path, monkeypatch,
        {"context": "open_water", "scores": {"open_water": 0.7,
                                             "road_street": 0.2}})
    assert payload["offroad"]["skyline"] == []
    assert payload["offroad"]["sat_scan"] == []
    stages = {item["stage"] for item in payload["warnings"]}
    assert "offroad_dem:h01" in stages and "offroad_sat:h01" in stages


def test_offroad_not_triggered_for_a_road_scene(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(solver, "_offroad_evidence",
                        lambda *_a, **_k: pytest.fail("must not probe off-road"))
    payload = _offroad_solve(
        tmp_path, monkeypatch,
        {"context": "road_street", "scores": {"road_street": 0.62,
                                              "open_water": 0.1}})
    assert "offroad" not in payload


@pytest.mark.parametrize(
    "scene,expected",
    [
        ({"scores": {"nature_trail": 0.41, "open_water": 0.0}}, "nature_trail"),
        ({"scores": {"road_street": 0.04}}, "road_street"),
        ({"scores": {"road_street": 0.06, "open_water": 0.1}}, None),
        ({"scores": {}}, None),
        ({"scores": {"open_water": "high"}}, None),
        ({"scores": {"road_street": float("nan")}}, None),
        ({"scores": None}, None),
        ({}, None),
        ("junk", None),
    ],
)
def test_offroad_trigger_boundaries(scene, expected) -> None:
    reason = solver._offroad_trigger({"scene_context": scene})
    if expected is None:
        assert reason is None
    else:
        assert reason is not None and expected in reason


# --- 3. typology: neutral reject class, runner-up margin, confidence cap ---


def _vector(**weights: float) -> list[float]:
    labels = [
        label for label, _prompt in
        (*_scene_gate.TYPOLOGY_PROMPTS, *_scene_gate.TYPOLOGY_BASELINE_PROMPTS,
         *_scene_gate.TYPOLOGY_REJECT_PROMPTS)
    ]
    return [weights.get(label, 0.0) for label in labels]


def test_salt_flat_scores_against_the_reject_class_not_a_caldera() -> None:
    # A salt flat sits close enough to "caldera lake" to clear the 0.55 floor;
    # only the neutral reject label in the batched softmax supplies the margin.
    salt_flat = _vector(volcanic_caldera_lake=0.60,
                        generic_landscape_reject=0.35,
                        ordinary_rural_scene=0.03, ordinary_urban_scene=0.02)
    assert _scene_gate.typology_from_scores(salt_flat) == []


def test_two_competing_rare_labels_are_ambiguous_and_suppressed() -> None:
    contested = _vector(volcanic_caldera_lake=0.55, seawall_resort_bay=0.44,
                        generic_landscape_reject=0.01)
    assert _scene_gate.typology_from_scores(contested) == []


def test_confident_rare_label_is_capped_below_one() -> None:
    genuine = _vector(volcanic_caldera_lake=0.99, generic_landscape_reject=0.002,
                      ordinary_urban_scene=0.002, ordinary_rural_scene=0.002,
                      uk_guided_busway=0.001, offshore_stilt_house=0.001,
                      seawall_resort_bay=0.001, brick_masonry_facade=0.001,
                      soviet_panel_apartment=0.001, rocket_launch_gantry=0.001)
    rows = _scene_gate.typology_from_scores(genuine)
    assert [row["label"] for row in rows] == ["volcanic_caldera_lake"]
    assert rows[0]["score"] == _scene_gate.TYPOLOGY_CONFIDENCE_CAP


def test_typology_rejects_short_zero_and_malformed_vectors() -> None:
    expected = len(_scene_gate.TYPOLOGY_TEXT_PROMPTS)
    assert _scene_gate.typology_from_scores([0.9] * (expected - 1)) == []
    assert _scene_gate.typology_from_scores([0.0] * expected) == []
    assert _scene_gate.typology_from_scores([float("nan")] * expected) == []
    assert expected > 0
