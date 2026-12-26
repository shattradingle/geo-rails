"""Regression coverage for turn-zero proposals, reference binding and scoring."""

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from geo_rails import _detective_intake as intake
from geo_rails import _reference_places, geo_math, geoclip, reference_index
from geo_rails._detective_gate import enforce_proof_gate
from geo_rails._detective_intake_consensus import register_geoclip_points
from geo_rails._detective_prompt import _rail_lines
from geo_rails._detective_tools_base import ToolContext
from geo_rails.board import Board


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("GEO_RAILS_REFERENCE_INDEX", str(tmp_path / "catalog"))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_HYBRID", "1")
    monkeypatch.delenv("GEO_RAILS_REFERENCE_PLACES", raising=False)
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "0.1")
    query = tmp_path / "q.png"
    Image.new("RGB", (8, 8)).save(query)
    return ToolContext(query, tmp_path, Board(tmp_path / "board.json"))


def fake_index(ctx, monkeypatch, coords, visual, geo):
    rows = []
    for i, (lat, lon) in enumerate(coords, start=1):
        path = ctx.out_dir / f"{i}.png"
        Image.new("RGB", (8, 8), (i, 0, 0)).save(path)
        rows.append((str(path), lat, lon, "synthetic", reference_index._digest(path)))
    encoded = []
    monkeypatch.setattr(reference_index, "_encode", lambda paths: encoded.extend(paths) or [1])
    monkeypatch.setattr(reference_index, "_visual_scores", lambda *_: (rows, visual))
    monkeypatch.setattr(geoclip, "score_coords", lambda *a, **kw: geo)
    return encoded


def test_remote_references_get_bounded_pins_and_local_views(ctx, monkeypatch):
    coords = [(i, 0) for i in range(5)] + [(10, 179.999), (10, -179.999)]
    coords += [(i, 0) for i in range(11, 19)]
    fake_index(ctx, monkeypatch, coords, [0.1] * len(coords), [0.2] * len(coords))
    # The missing file cannot consume a slot.
    (ctx.out_dir / "8.png").write_bytes(b"changed")
    result = reference_index.retrieve(ctx)
    reference_index.register(ctx, result)
    assert [r["lat"] for r in result["hits"]] == list(range(5))
    assert [r["lat"] for r in result["alternatives"]] == [10, 12, 13, 14, 15]
    assert len(ctx.board.candidates) == 10
    assert [Path(p).name for p in ctx.candidate_views["p06"]] == ["6.png", "7.png"]
    assert len(ctx.view_coords) == 11
    assert str(ctx.out_dir) not in json.dumps(result)
    assert "p06" in " ".join(_rail_lines({"retrieval": result}))
    assert ctx.board.candidates["p06"].probability_share == 0.05
    assert enforce_proof_gate(ctx.board, [], "p06", "CONFIRMED")["tier"] == "ABSTAIN"


def test_city_prior_preserves_plonk_and_raw_geo(ctx, monkeypatch):
    fake_index(ctx, monkeypatch, [(0, 0), (10, 0), (20, 0)], [0.1, 0.1, 0.4], [0.35, 0.30, -0.5])
    monkeypatch.setenv("GEO_RAILS_REFERENCE_PLACES", "fixture")
    monkeypatch.setattr(_reference_places, "_city_labels", lambda *_: ("West", "East", ""))
    monkeypatch.setattr(_reference_places._zeroshot, "score_prompts", lambda *a, **kw: (0.55, 0.45))
    result = reference_index.retrieve(ctx, plonk_hotspots=[dict(lat=10, lon=0, probability=0.8)])
    assert [h["lat"] for h in result["hits"]] == [20, 10, 0]
    assert [h["geo_similarity"] for h in result["hits"]] == [-0.5, 0.30, 0.35]


def test_visual_fallback_keeps_threshold_and_reuses_embedding(ctx, monkeypatch):
    calls = fake_index(ctx, monkeypatch, [(0, 0), (10, 0)], [0.15, 0.05], None)
    result = reference_index.retrieve(ctx, allow_visual_fallback=True)
    assert calls == [str(ctx.query_image)]
    assert result["fallback"] == "geoclip_unavailable"
    assert result["hybrid"] is False
    assert [h["lat"] for h in result["hits"]] == [0]
    assert "geo_similarity" not in result["hits"][0]
    monkeypatch.setattr(geoclip, "score_coords", lambda *a, **kw: [float("nan"), 0.3])
    with pytest.raises(ValueError, match="location scores"):
        reference_index.retrieve(ctx, allow_visual_fallback=True)


def test_retrieval_can_complete_before_unrelated_rails(ctx, monkeypatch):
    ready = threading.Event()
    spots = [dict(lat=45, lon=0, probability=0.2)]

    def retrieve(c, *, plonk_hotspots, allow_visual_fallback):
        assert c is ctx and plonk_hotspots == spots and allow_visual_fallback
        ready.set()
        return {"ok": True, "hits": []}

    monkeypatch.setattr(reference_index, "retrieve", retrieve)
    monkeypatch.setattr(intake, "_ocr_worker", lambda *_: {"ok": ready.wait(2)})
    jobs = {"plonk": lambda _: {"ok": True, "hotspots": spots}}
    results, _ = intake._run_intake_pool(
        ctx, ctx, None, jobs, ("ocr", "plonk"), allow_rev=False,
        use_retrieval=True, eff_deadline=time.monotonic() + 4,
    )
    assert results["ocr"]["ok"] and results["retrieval"]["ok"]


def test_gallery_points_are_distinct_unverified_and_capped(ctx):
    ctx.board.add_candidate("p01", "existing", 0, 0, 0.8)
    result = {"ok": True, "predictions": [
        dict(lat=0, lon=x, probability=0.2)
        for x in (0.001, float("nan"), 181, 1, 1.001, 2, 3, 4, 5, 6)
    ]}
    register_geoclip_points(ctx.board, result)
    assert [r["lon"] for r in result["gallery_points"]] == [1, 2, 3, 4, 5]
    assert "p02" in " ".join(_rail_lines({"geoclip": result}))
    assert ctx.board.candidates["p01"].probability_share == 0.8
    assert ctx.board.candidates["p02"].probability_share == 0.05
    assert enforce_proof_gate(ctx.board, [], "p02", "CONFIRMED")["tier"] == "ABSTAIN"


def test_angular_distance_and_vectorized_boosts():
    coords = [(0, -179.999), (90, 10), (-89.9, 0), (0, -0.001)]
    assert geo_math.distance_m(0, 179.999, *coords[0]) == pytest.approx(222.39, abs=0.01)
    assert geo_math.distance_m(90, -170, *coords[1]) < 1e-6
    assert geo_math.distance_m(0, 0, 0, 180) == pytest.approx(math.pi * geo_math.EARTH_RADIUS_M)
    spots = [dict(lat=0, lon=179.999, probability=0.6), dict(lat=89, lon=1, probability=0.4)]
    expected = [max(s["probability"] * math.exp(
        -geoclip.haversine_km(*c, s["lat"], s["lon"]) / 250
    ) for s in spots) for c in coords]
    assert reference_index._plonk_boosts(coords, spots) == pytest.approx(expected)


def test_cached_inference_without_worker_tracks_gallery_replacements(ctx, monkeypatch):
    root = ctx.out_dir
    monkeypatch.setattr(geoclip, "_local_stack", lambda: False)
    monkeypatch.setattr(geoclip, "AIDET_PYTHON", root / "missing")
    for name in geoclip.ASSETS:
        (root / name).write_bytes(b"fixture")
    (root / "coordinates_100K.csv").write_text("LAT,LON\n12,0\n24,0\n")
    gallery = np.eye(2, geoclip.GALLERY_SIZE, dtype=np.float32)
    np.save(root / geoclip.GALLERY_CACHE, gallery)
    np.save(root / geoclip.LOGIT_SCALE_CACHE, np.array([3.0]))
    np.save(geoclip.image_features_path(ctx.query_image, root), gallery[:1])

    def first():
        return geoclip.predict_geoclip(ctx.query_image, weights_dir=root).predictions[0].lat

    assert first() == 12
    np.save(root / "replacement.npy", gallery[::-1])
    (root / "replacement.npy").replace(root / geoclip.GALLERY_CACHE)
    assert first() == 24
    np.save(root / geoclip.LOGIT_SCALE_CACHE, np.array([float("nan")]))
    with pytest.raises(FileNotFoundError, match="aidet interpreter"):
        first()


def test_hybrid_visual_weight_lifts_dense_catalog_visual_cue_without_breaking_city_rerank(
    tmp_path, monkeypatch,
):
    from geo_rails import _reference_places as places

    # Real dense-catalog gap: GeoCLIP distractor leads by 0.06 while target has +0.16 MegaLoc advantage.
    rows = [
        ("distractor.jpg", 10.0, 0.0, "src", "d1"),
        ("target.jpg", 20.0, 0.0, "src", "d2"),
    ]
    ranked = reference_index._order(rows, [0.02, 0.18], [0.38, 0.32], 0.10)
    assert ranked[0][2][0] == "target.jpg"

    wheel = tmp_path / "wheel"
    wheel.write_bytes(b"unused")
    monkeypatch.setattr(places, "_city_labels", lambda *_: ("CityA", "CityB"))
    monkeypatch.setattr(places._zeroshot, "score_prompts", lambda *_a, **_kw: (0.5, 0.5))
    reranked = places.rerank(tmp_path / "q", ranked, 0.25, wheel, eligible=lambda *_: True)
    assert reranked[0][2][0] == "target.jpg"
