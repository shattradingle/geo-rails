import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from geo_rails import reference_index as index
from geo_rails._detective_gate import enforce_proof_gate
from geo_rails._detective_tools_base import ToolContext
from geo_rails.board import Board


def test_catalog_retrieval(tmp_path, monkeypatch):
    paths = [tmp_path / f"{i}.png" for i in range(6)]
    for i, path in enumerate(paths):
        Image.new("RGB", (24, 24), (i, 0, 0)).save(path)
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text("\n".join(json.dumps(dict(
        image=path.name, lat=lat, lon=1, source="synthetic"
    )) for path, lat in zip(paths[:5], [1, 2, 2.00001, 3, 4], strict=True)))
    db = tmp_path / "catalog.db"
    def encode(paths, backend):
        return SimpleNamespace(backend_used=backend, vectors=np.array([
            [1, int(index.Path(p).stem)] for p in paths
        ]))
    monkeypatch.setattr(index, "embed_vpr", encode)
    assert index.build(catalog, db) == 5
    with pytest.raises(FileExistsError):
        index.build(catalog, db)
    paths[3].write_bytes(paths[5].read_bytes())
    monkeypatch.setenv("GEO_RAILS_REFERENCE_INDEX", str(db))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "0.2")
    ctx = ToolContext(paths[0], tmp_path, Board(tmp_path / "b.json"))
    result = index.retrieve(ctx)
    assert result["min_similarity"] == 0.2
    assert [h["lat"] for h in result["hits"]] == [2, 4]
    index.register(ctx, result)
    assert ctx.candidate_views["p01"] == [str(paths[1])]
    assert ctx.view_coords[str(paths[1])] == (2, 1)
    assert "sim=" in ctx.board.candidates["p01"].label
    assert "sim=" in ctx.board.candidates["p01"].evidence[0]["note"]
    assert enforce_proof_gate(ctx.board, [], "p01", "CONFIRMED")["tier"] == "ABSTAIN"

    # String paths work and default threshold (0.10) preserves recall while 0.25 gates strong matches
    monkeypatch.delenv("GEO_RAILS_REFERENCE_MIN_SIM", raising=False)
    filtered = index.search(str(db), str(paths[0]))
    assert [h["lat"] for h in filtered] == [2, 4]
    raw = index._filtered_hits(db, paths[0], index._encode([str(paths[0])])[0], 20, -1.0)
    assert [h for score, h in raw if score >= index.DEFAULT_MIN_SIMILARITY] == filtered
    assert [h["lat"] for _, h in raw] == [2, 4]
    assert index.search(db, paths[0], min_similarity=0.25) == [filtered[0]]
    assert index.search(db, paths[0], min_similarity=0.8) == []
    with pytest.raises(ValueError, match="min_similarity"):
        index.search(db, paths[0], min_similarity=1.5)
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "bad")
    with pytest.raises(ValueError, match="GEO_RAILS_REFERENCE_MIN_SIM"):
        index.retrieve(ctx)

    # register() also skips hits below min_similarity if passed directly
    ctx2 = ToolContext(paths[0], tmp_path, Board(tmp_path / "b2.json"))
    index.register(ctx2, {
        "ok": True,
        "min_similarity": 0.25,
        "hits": [{"path": str(paths[1]), "lat": 2, "lon": 1, "source": "s", "similarity": 0.12}],
    })
    assert ctx2.board.candidates == {}


def test_invalid_catalog_never_published(tmp_path):
    catalog = tmp_path / "catalog.jsonl"
    db = tmp_path / "index"
    catalog.write_text(json.dumps(dict(image="a", lat=91, lon=1, source="example")))
    with pytest.raises(ValueError, match="coordinates"):
        index.build(catalog, db)
    assert not db.exists()


def test_hybrid_rank_filters_before_diversifying_and_registers_as_prior(tmp_path, monkeypatch):
    from geo_rails._detective_prompt import _rail_lines

    query = tmp_path / "0.png"
    coords = [0, 1, 1.01, 2, 3, 4, 5, 6, 7]
    catalog = tmp_path / "catalog"
    db = tmp_path / "db"
    rows = []
    for i, lat in enumerate(coords):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (8, 8), (i, 0, 0)).save(path)
        rows.append(json.dumps(dict(image=path.name, lat=lat, lon=0, source="synthetic")))
    catalog.write_text("\n".join(rows))
    monkeypatch.setattr(index, "_encode", lambda paths: np.array([
        [1, 0] if index.Path(p).stem in {"0", "7"} else [0, 1] for p in paths
    ], dtype="<f4"))
    index.build(catalog, db)
    (tmp_path / "8.png").write_bytes(b"changed")
    original = index.ReferenceGuard.accepts
    monkeypatch.setattr(index.ReferenceGuard, "accepts",
                        lambda self, p, sha: index.Path(p).stem != "3" and original(self, p, sha))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_INDEX", str(db))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_HYBRID", "1")
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "0.25")
    ctx = ToolContext(query, tmp_path, Board(tmp_path / "b.json"))

    def geo(path, points, timeout):
        assert path == query
        assert points == [(lat, 0) for lat in coords]
        return [1, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, -1, 1]

    monkeypatch.setattr(index.geoclip, "score_coords", geo)
    result = index.retrieve(ctx)
    assert [h["lat"] for h in result["hits"]] == [6, 1, 3, 4, 5]
    raw = index._filtered_hits(db, query, index._encode([query])[0], 20, 0.25, hybrid=True)
    assert [h for _, h in raw[:5]] == result["hits"]
    assert [h["lat"] for _, h in raw[5:]] == [1.01]
    index.register(ctx, result)
    assert len(ctx.board.candidates) == 5
    assert ctx.candidate_views["p02"] == [str(tmp_path / name) for name in ("1.png", "2.png")]
    assert ctx.view_coords[str(tmp_path / "2.png")] == (1.01, 0)
    assert str(tmp_path) not in json.dumps(result)
    assert ctx.board.candidates["p01"].probability_share == 1
    assert ctx.board.candidates["p02"].probability_share == 0.05
    assert enforce_proof_gate(ctx.board, [], "p02", "CONFIRMED")["tier"] == "ABSTAIN"
    assert "GeoCLIP area prior" in _rail_lines({"retrieval": result})[1]
    assert "candidate_images=[]" in _rail_lines({"retrieval": result})[1]
    for invalid in ([], [float("nan")] * len(rows), [1.5] * len(rows), None):
        monkeypatch.setattr(index.geoclip, "score_coords", lambda *a, out=invalid, **kw: out)
        with pytest.raises((ValueError, RuntimeError)):
            index.retrieve(ctx)


def test_hybrid_supplement_is_local_and_requires_visual_match(tmp_path, monkeypatch):
    from geo_rails import _detective_tools_visual as visual

    paths = [tmp_path / f"{i}.png" for i in range(4)]
    for i, path in enumerate(paths):
        Image.new("RGB", (8, 8), (i, 0, 0)).save(path)
    ctx = ToolContext(paths[0], tmp_path, Board(tmp_path / "board.json"))
    hits = [dict(lat=lat, lon=0, path=str(paths[i]), similarity=0.1, geo_similarity=0.2)
            for i, lat in enumerate((1, 1.01, 1.02), 1)]
    result = dict(hybrid=True, min_similarity=0.25, hits=hits[:1], additional_views=hits[1:])
    index.register(ctx, result)
    assert set(ctx.board.candidates) == {"p01"}
    assert ctx.board.candidates["p01"].lat == 1
    assert ctx.candidate_views == {"p01": [str(paths[1]), str(paths[2])]}
    assert str(paths[3]) not in ctx.view_coords
    assert str(tmp_path) not in json.dumps(result)
    assert enforce_proof_gate(ctx.board, [], "p01", "CONFIRMED")["tier"] == "ABSTAIN"

    def match(query, images, **kwargs):
        assert query == paths[0] and images == [str(paths[1]), str(paths[2])]
        return [dict(path=images[1], decision="STRONG", inliers=60, dinov2_sim=0.72, combined_score=0.74)]

    monkeypatch.setattr(visual.match, "rank_candidates", match)
    monkeypatch.setattr(visual, "prepare_match_query", lambda query, *_a: query)
    res = visual.run_match(dict(query_image="query", candidate_id="p01", candidate_images=[]), ctx)
    assert res.ok and res.payload["view_lat"] == 1.01
    assert ctx.board.candidates["p01"].lat == 1.01


def test_self_matches_and_changed_files_cannot_seed_city_prompts(tmp_path, monkeypatch):
    from geo_rails import _reference_places as places

    query = tmp_path / "q.png"
    # Same detailed pixels, distinct bytes. A digest-only check misses the copy.
    img = Image.fromarray(np.tile(np.array([15, 241, 160, 65, 210, 22, 125, 36, 227], "uint8"), (8, 1)))
    img.save(query)
    ranked = []
    for i in range(4):
        path = tmp_path / f"{i}.png"
        source = img if i == 0 else Image.new("RGB", (9, 8), (i, 0, 0))
        source.save(path, compress_level=0)
        ranked.append((0.1, 0.1, (str(path), i, 0, "test", index._digest(path))))
    assert index._digest(query) != ranked[0][2][4]
    (tmp_path / "1.png").write_bytes(b"replaced")
    monkeypatch.setenv("GEO_RAILS_REFERENCE_PLACES", str(tmp_path / "fixture"))
    monkeypatch.setattr(places, "_city_labels", lambda *_: ("Copy", "Changed", "West", "East"))
    prompts = []
    monkeypatch.setattr(places._zeroshot, "score_prompts",
                        lambda q, names, timeout: prompts.extend(names) or [1 / len(names)] * len(names))
    hits = index._select_hits(ranked, query, 5, 0.25, hybrid=True)
    assert [hit["lat"] for _, hit in hits] == [2, 3]
    assert prompts == ["a street view photo of West.", "a street view photo of East."]


def test_nearby_city_assignment_is_spherical_and_bounded():
    from geo_rails import _reference_places as places

    points = places._xyz([(0, 179.99), (0, 179.95), (80, 5)])
    coords = [(0, -179.99), (80, 6), (0, 0)]
    labels = places._assign_labels(coords, points, np.array([20_000, 1_000_000, 30_000]),
                                   ["Suburb", "City", "North"])
    assert labels == ("City", "North", "")


def test_city_band_preserves_catalog_ties_and_exact_distance_limit():
    from geo_rails import _reference_places as places

    # The southern city sorts first by z but loses a tie in catalog order.
    latitude = np.rad2deg(np.array([49.99, -49.99, 50.01]) / 6371)
    points = places._xyz([(lat, 0) for lat in latitude])
    coords = [(0, 0), (0, 180), (90, 0)]
    labels = places._assign_labels(coords, points, np.array([100, 100, 1_000_000]),
                                   ["North", "South", "Too far"])
    assert labels == ("North", "", "")


def test_street_prior_shuffles_only_weak_hits_and_rejects_bad_assets(tmp_path, monkeypatch):
    from geo_rails import _reference_places as places

    query = tmp_path / "opaque"
    wheel = tmp_path / "wheel"
    wheel.write_bytes(b"not the expected wheel")

    def row(i, geo, visual=0.05):
        return (visual, geo, ("path", i, 0, "source", str(i)))

    ranked = [row(3, 0.1, 0.30), row(1, 0.32), row(2, 0.31), row(4, 0.30)]
    with pytest.raises(ValueError, match="pinned"):
        places.rerank(query, ranked, 0.25, wheel, eligible=lambda *_: True)

    def labels(asset, coords):
        assert asset == wheel and coords == ((1, 0), (2, 0), (3, 0), (4, 0))
        return ("A", "B", "A", "")

    def score(image, prompts, timeout):
        assert image == query
        assert prompts == ["a street view photo of A.", "a street view photo of B."]
        return (0.01, 0.99)

    monkeypatch.setattr(places, "_city_labels", labels)
    monkeypatch.setattr(places._zeroshot, "score_prompts", score)
    result = places.rerank(query, ranked, 0.25, wheel, eligible=lambda *_: True)
    assert [item[2][1] for item in result] == [3, 2, 4, 1]
    assert sorted(result) == sorted(ranked)
    monkeypatch.setattr(places._zeroshot, "score_prompts", lambda *a, **kw: (0.5, 0.5))
    assert places.rerank(query, ranked, 0.25, wheel, eligible=lambda *_: True) == ranked
    monkeypatch.setattr(places._zeroshot, "score_prompts", lambda *a, **kw: (0.8, 0.8))
    with pytest.raises(ValueError, match="mass"):
        places.rerank(query, ranked, 0.25, wheel, eligible=lambda *_: True)


def test_hybrid_plonk_fusion_promotes_nearby_weak_hit_and_keeps_strong_visual(tmp_path, monkeypatch):
    query = tmp_path / "q.png"
    Image.new("RGB", (8, 8), (0, 0, 0)).save(query)
    coords = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
    catalog = tmp_path / "catalog.jsonl"
    db = tmp_path / "plonk.db"
    rows = []
    for i, (lat, lon) in enumerate(coords):
        path = tmp_path / f"r{i}.png"
        Image.new("RGB", (8, 8), (i + 1, 0, 0)).save(path)
        rows.append(json.dumps({"image": path.name, "lat": lat, "lon": lon, "source": "synthetic"}))
    catalog.write_text("\n".join(rows))
    # r2 has strong visual match (>=0.25); r0 and r1 are weak, with r0 slightly higher GeoCLIP.
    monkeypatch.setattr(index, "_encode", lambda paths: np.array([
        [1.0, 0.0] if index.Path(p).stem in {"q", "r2"} else [0.0, 1.0] for p in paths
    ], dtype="<f4"))
    index.build(catalog, db)
    monkeypatch.setenv("GEO_RAILS_REFERENCE_INDEX", str(db))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_HYBRID", "1")
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "0.25")
    monkeypatch.setattr(index.geoclip, "score_coords", lambda *_a, **_k: [0.35, 0.30, -0.50])
    ctx = ToolContext(query, tmp_path, Board(tmp_path / "b.json"))

    # PLONK hotspot right on r1 (10.0, 0.0) lifts r1 above r0, while strong visual r2 stays #1.
    res = index.retrieve(ctx, plonk_hotspots=[
        {"lat": 10.0, "lon": 0.0, "probability": 0.8},
        {"lat": float("nan"), "lon": 0.0, "probability": 1.0},
    ])
    assert res["plonk_fused"] is True
    assert [h["lat"] for h in res["hits"]] == [20.0, 10.0, 0.0]

    bad_only = index.retrieve(ctx, plonk_hotspots=[
        {"lat": float("nan"), "lon": 0.0, "probability": 1.0},
        {"lat": 10.0, "lon": 0.0, "probability": 0.0},
    ])
    assert bad_only["plonk_fused"] is False


def test_calibrated_default_keeps_non_hybrid_recall_and_protects_hybrid_ordering(tmp_path, monkeypatch):
    query = tmp_path / "q.png"
    Image.new("RGB", (8, 8), (0, 0, 0)).save(query)
    catalog = tmp_path / "catalog.jsonl"
    db = tmp_path / "cal.db"
    rows = []
    # r0 has sim=0.18 (weak: kept in non-hybrid at 0.10, stays behind GeoCLIP in hybrid < 0.25)
    # r1 has sim=0.05 (below 0.10 floor, but highest GeoCLIP)
    for i, lat in enumerate((10.0, 20.0)):
        path = tmp_path / f"r{i}.png"
        Image.new("RGB", (8, 8), (i + 1, 0, 0)).save(path)
        rows.append(json.dumps({"image": path.name, "lat": lat, "lon": 0.0, "source": "synthetic"}))
    catalog.write_text("\n".join(rows))
    vecs = {
        "q": [1.0, 0.0],
        "r0": [0.18, float(np.sqrt(1.0 - 0.18**2))],
        "r1": [0.05, float(np.sqrt(1.0 - 0.05**2))],
    }
    monkeypatch.setattr(index, "_encode", lambda paths: np.array(
        [vecs[index.Path(p).stem] for p in paths], dtype="<f4"
    ))
    index.build(catalog, db)
    monkeypatch.delenv("GEO_RAILS_REFERENCE_MIN_SIM", raising=False)
    monkeypatch.setenv("GEO_RAILS_REFERENCE_INDEX", str(db))

    # Non-hybrid keeps r0 (0.18 >= 0.10) as a low-weight prior (never proof).
    monkeypatch.delenv("GEO_RAILS_REFERENCE_HYBRID", raising=False)
    ctx_nh = ToolContext(query, tmp_path, Board(tmp_path / "nh.json"))
    res_nh = index.retrieve(ctx_nh)
    assert res_nh["min_similarity"] == index.DEFAULT_MIN_SIMILARITY == 0.10
    assert [h["lat"] for h in res_nh["hits"]] == [10.0]
    index.register(ctx_nh, res_nh)
    assert ctx_nh.board.candidates["p01"].probability_share == 0.05
    assert enforce_proof_gate(ctx_nh.board, [], "p01", "CONFIRMED")["tier"] == "ABSTAIN"

    # Hybrid does NOT let weak r0 (0.18 < 0.25) jump ahead of higher-GeoCLIP r1.
    monkeypatch.setenv("GEO_RAILS_REFERENCE_HYBRID", "1")
    monkeypatch.setattr(index.geoclip, "score_coords", lambda *_a, **_k: [0.10, 0.50])
    ctx_h = ToolContext(query, tmp_path, Board(tmp_path / "h.json"))
    res_h = index.retrieve(ctx_h)
    assert [h["lat"] for h in res_h["hits"]] == [20.0, 10.0]
    index.register(ctx_h, res_h)
    assert ctx_h.board.candidates["p01"].probability_share == 0.05
    assert ctx_h.board.candidates["p02"].probability_share == 0.05
    assert "GeoCLIP area prior" in ctx_h.board.candidates["p02"].label


def test_vector_cache_parity_invalidation_and_corrupt_recovery(tmp_path):
    import sqlite3
    from contextlib import closing

    from geo_rails import _reference_cache as cache

    rng = np.random.default_rng(42)
    db = tmp_path / "vec.sqlite3"
    mat = rng.standard_normal((37, 64)).astype("<f4")
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE megaloc_v1(path,lat,lon,source,digest TEXT UNIQUE,vector BLOB)")
        for i in range(len(mat)):
            conn.execute(
                "INSERT INTO megaloc_v1 VALUES (?,?,?,?,?,?)",
                (f"img_{i}.jpg", float(i), float(-i), "syn", f"sha_{i}", mat[i].tobytes()),
            )
    query = rng.standard_normal(64).astype("<f4")
    query /= np.linalg.norm(query)

    cache.invalidate(db)
    rows_sql, scores_sql = index._visual_scores_sqlite(db, query)
    rows_fast, scores_fast = index._visual_scores(db, query)
    assert rows_fast == rows_sql
    np.testing.assert_allclose(scores_fast, scores_sql, rtol=1e-6, atol=1e-6)
    assert np.argsort(-np.array(scores_fast))[:10].tolist() == np.argsort(-np.array(scores_sql))[:10].tolist()

    vec_path, meta_path = cache.sidecar_paths(db)
    assert vec_path.is_file() and meta_path.is_file()

    # Corrupt sidecar recovers cleanly from SQLite after dropping in-process cache.
    meta_path.write_text("{broken", encoding="utf-8")
    cache.invalidate(db)
    rows_rec, scores_rec = index._visual_scores(db, query)
    assert rows_rec == rows_sql
    np.testing.assert_allclose(scores_rec, scores_sql, rtol=1e-6, atol=1e-6)

    # Modifying SQLite automatically invalidates both in-process and disk caches.
    extra = rng.standard_normal(64).astype("<f4")
    extra /= np.linalg.norm(extra)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "INSERT INTO megaloc_v1 VALUES (?,?,?,?,?,?)",
            ("img_extra.jpg", 99.0, 0.0, "syn", "sha_extra", extra.tobytes()),
        )
    rows_new, scores_new = index._visual_scores(db, query)
    assert len(rows_new) == 38 and rows_new[-1][0] == "img_extra.jpg"
    rows_sql2, scores_sql2 = index._visual_scores_sqlite(db, query)
    assert rows_new == rows_sql2
    np.testing.assert_allclose(scores_new, scores_sql2, rtol=1e-6, atol=1e-6)
    cache.invalidate(db)
