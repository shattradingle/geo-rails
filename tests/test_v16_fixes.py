"""Regression tests for solver --near/cues/mask, GSV pitch/RPC, cues absent class, VPR top-k/upper, and wiki->nominatim."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from geo_rails import (
    _country_geo,
    _detective_intake,
    _detective_intake_consensus,
    _detective_tools,
    _detective_tools_lookup,
    _match_mask,
    cues_auto,
    match,
    solver,
    street_api,
)
from geo_rails._detective_media import MediaInfo
from geo_rails._detective_tools_base import ToolContext
from geo_rails.board import Board


def _scene_img(path: Path, w: int = 320, h: int = 240) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(11)
    for _ in range(30):
        x, y = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
        col = tuple(int(v) for v in rng.integers(40, 230, 3))
        cv2.rectangle(img, (x, y), (x + 20, y + 20), col, -1)
    cv2.imwrite(str(path), img)
    return path


def test_near_outranks_global_hotspots_and_rejects_far_clusters(tmp_path, monkeypatch):
    image = _scene_img(tmp_path / "q.png")
    london = _scene_img(tmp_path / "ldn.jpg")
    monkeypatch.setattr(solver, "_intake", lambda *a, **k: {
        "media": str(image), "image": str(image), "raw_image": str(image),
        "prior_crops": [], "is_video": False, "video": None, "audio": None, "ocr": None, "pins": [],
    })
    far_hotspots = [
        {"lat": 52.46, "lon": 5.81, "probability": 0.90, "count": 5},
        {"lat": 48.85, "lon": 2.35, "probability": 0.80, "count": 4},
    ]
    monkeypatch.setattr(solver, "_global_priors", lambda *a, **k: (far_hotspots, []))
    monkeypatch.setattr(
        solver.overpass, "fetch_candidates",
        lambda *_a, **_k: [SimpleNamespace(label="Overpass London", lat=51.515, lon=-0.125)],
    )
    swept_ids: list[str] = []

    def fake_sweep(_img, rows, _root, **_kw):
        swept_ids.extend(r["id"] for r in rows[: solver.MAX_SWEEP])
        return ([{"path": str(london), "inliers": 160, "dinov2_sim": 0.85, "combined_score": 0.9}],
                {str(london): rows[0]["id"]})

    monkeypatch.setattr(solver, "_sweep_rank", fake_sweep)
    res = solver.solve_media(
        image, tmp_path / "case", run_ocr=False, run_cues=False, auto_mask=False,
        overpass_cues=["highway=bus_stop"], near=(51.515, -0.125),
    )
    assert swept_ids == ["o01"]
    assert res["final"]["winner"] == "o01"
    assert len(res["excluded"]) == 2
    assert all("outside --near" in row["reason"] for row in res["excluded"])


def test_country_geo_filters_eliminated_hotspots_without_false_border_drop(tmp_path, monkeypatch):
    assert _country_geo.eliminated_country_at(52.46, 5.81, {"Netherlands"}) == "Netherlands"
    assert _country_geo.eliminated_country_at(51.51, -0.12, {"Netherlands"}) is None
    # Ambiguous overlapping box at Belgian/Dutch border is preserved if Belgium survives.
    assert _country_geo.eliminated_country_at(51.2, 4.5, {"Netherlands"}) is None

    image = _scene_img(tmp_path / "q.png")
    monkeypatch.setattr(solver, "_intake", lambda *a, **k: {
        "media": str(image), "image": str(image), "raw_image": str(image),
        "prior_crops": [], "is_video": False, "video": None, "audio": None, "ocr": None, "pins": [],
    })
    monkeypatch.setattr(solver, "_global_priors", lambda *a, **k: ([
        {"lat": 52.46, "lon": 5.81, "probability": 0.9, "count": 4},
        {"lat": 51.51, "lon": -0.12, "probability": 0.5, "count": 3},
    ], []))
    monkeypatch.setattr(solver, "_cue_stage", lambda *a, **k: {
        "hard": ["driving_side:left"], "soft": [],
        "eliminated": [{"country": "Netherlands", "reasons": ["driving_side=left"]}],
    })
    res = solver.solve_media(
        image, tmp_path / "case", run_ocr=False, run_sweep=False, auto_mask=False,
    )
    assert [c["id"] for c in res["candidates"]] == ["h02"]
    assert res["excluded"][0]["id"] == "h01"
    assert "Netherlands eliminated" in res["excluded"][0]["reason"]


def test_pure_background_crops_used_for_global_priors_instead_of_gray_mask(tmp_path, monkeypatch):
    img_path = _scene_img(tmp_path / "person_scene.png", w=400, h=300)
    monkeypatch.setattr(_match_mask, "_person_box", lambda _im: _match_mask.MaskBox(120, 60, 280, 295))
    monkeypatch.setattr(_match_mask, "_caption_boxes", lambda _im: [])
    masked = _match_mask.prepare_match_query(img_path, tmp_path / "out", auto_mask=True)
    pure = _match_mask.extract_pure_crops(img_path, tmp_path / "out", auto_mask=True)
    assert masked.name == "masked_query.png"
    assert pure
    for p in pure:
        arr = cv2.imread(str(p))
        assert not np.any(np.all(arr == _match_mask.NEUTRAL_GRAY, axis=2))

    # Turn-0 intake passes clean pure crop to plonk/geoclip, never masked_query.png.
    seen_prior_paths: list[Path] = []
    ctx = ToolContext(img_path, tmp_path / "det", Board(tmp_path / "det/board.json"), timeout=5.0)
    monkeypatch.setattr(_detective_intake.ocr_anchor, "ocr_image", lambda _p: ())
    monkeypatch.setattr(_detective_intake.cues_auto, "extract_visual_cues",
                        lambda _p: SimpleNamespace(hard_cues=(), soft_cues=(), recommended_meta_args={}))
    monkeypatch.setattr(_detective_intake.plonk, "predict_plonk", lambda p, **_k: (seen_prior_paths.append(p) or SimpleNamespace(hotspots=())))
    monkeypatch.setattr(_detective_intake.geoclip, "predict_geoclip", lambda p, **_k: (seen_prior_paths.append(p) or SimpleNamespace(hotspots=())))
    monkeypatch.setattr(_detective_intake.meta, "hierarchical_predict",
                        lambda _p, **_k: SimpleNamespace(status="ok", country_scores=(), city_scores=()))
    intake = _detective_intake.run_turn0_intake(MediaInfo("image", str(img_path), 400, 300), ctx.board, ctx)
    assert intake["masked_query"] and Path(intake["masked_query"]).name == "masked_query.png"
    assert seen_prior_paths and all(p.name.startswith("pure_bg_") for p in seen_prior_paths)


def test_cues_auto_absent_class_prevents_hallucinated_bollards_and_poles(tmp_path):
    image = _scene_img(tmp_path / "facade.png")

    def absent_scorer(_path, prompts):
        return [
            0.85 if ("no bollards" in p or "no utility poles" in p) else 0.05
            for p in prompts
        ]

    res = cues_auto.extract_visual_cues(image, scorer=absent_scorer)
    emitted = {d.trait for d in (*res.hard_cues, *res.soft_cues)}
    assert "bollards" not in emitted
    assert "poles" not in emitted
    assert cues_auto.ABSENT_VALUE not in res.raw_scores["bollards"]


def test_multi_pitch_sweep_and_fixed_gsv_grpc_payload(tmp_path, monkeypatch):
    view_a = _scene_img(tmp_path / "street/h01/gsv_P1_0.jpg")
    view_b = _scene_img(tmp_path / "street/h01/gsv_P1_90.jpg")
    view_up = _scene_img(tmp_path / "street/h01/gsv_P1_0_p-15_f90.jpg")
    calls: list[tuple[float, float]] = []

    def fake_fetch(_lat, _lon, _out, headings=(), radius_m=60.0, pitch=0.0, **_kw):
        calls.append((radius_m, pitch))
        if pitch == 0.0:
            return [
                {"status": "ok", "path": str(view_a), "panoid": "P1", "heading": 0.0},
                {"status": "ok", "path": str(view_b), "panoid": "P1", "heading": 90.0},
            ]
        return [{"status": "ok", "path": str(view_up), "panoid": "P1", "heading": 0.0}]

    seen_candidates: list[str] = []
    monkeypatch.setattr(solver.street_api, "fetch_street_views", fake_fetch)
    monkeypatch.setattr(solver.match, "rank_candidates",
                        lambda _q, paths, **_kw: seen_candidates.extend(paths) or [
                            {"path": paths[0], "inliers": 30, "dinov2_sim": 0.7, "combined_score": 0.8}
                        ])
    row = {"id": "h01", "label": "London", "lat": 51.5, "lon": -0.1, "probability": 0.8}
    solver._sweep_rank(
        _scene_img(tmp_path / "q.png"), [row], tmp_path, headings=(0, 90),
        match_timeout=1.0, use_vpr=False, screen_xfeat=False, warnings=[], pitches=(0.0, -15.0),
    )
    assert calls == [(60.0, 0.0), (60.0, -15.0)]
    assert len(seen_candidates) == 3

    payload = json.loads(street_api._grpc_query(51.5168, -0.1277, 60.0))
    assert payload[0] == ["apiv3"] and payload[2][10] is None
    no_heading = json.dumps([[0], [None, [None, "PANO"], None, None, None, [[None, [[None, None, 51.5, -0.1]]]], None]])
    assert street_api.parse_gsv_metadata(no_heading).heading is None


def test_rank_candidates_enforces_screen_top_k_and_upper_crop(tmp_path, monkeypatch):
    target = _scene_img(tmp_path / "q.png")
    cands = [_scene_img(tmp_path / f"c{i:02d}.jpg") for i in range(12)]
    geo_seen: list[int] = []

    def fake_embed(paths, **_kw):
        vecs = {}
        for p in paths:
            s = str(p)
            if "upper_" in Path(s).name:
                idx = int(Path(s).name.split("_")[1])
                vecs[s] = np.array([1.0 if idx == 7 else 0.1, 0.1 if idx == 7 else 1.0])
            elif s == str(target):
                vecs[s] = np.array([1.0, 0.0])
            else:
                idx = int(Path(s).stem[1:])
                vecs[s] = np.array([0.8 - 0.05 * idx, 0.6 + 0.05 * idx])
                vecs[s] /= np.linalg.norm(vecs[s])
        return vecs, "dinov2"

    def fake_geo(_t, _tg, grays, *_a):
        geo_seen.append(len(grays))
        return {k: (20, 30, "lightglue", None) for k in grays}

    monkeypatch.setattr(match, "embed_images", fake_embed)
    monkeypatch.setattr(match, "_geometry_scores", fake_geo)
    ranking = match.rank_candidates(
        target, cands, use_vpr=False, screen_xfeat=False, screen_top_k=3, vpr_upper_frac=0.62,
    )
    assert geo_seen == [3]
    assert len(ranking) == 12
    assert ranking[0]["path"] == str(cands[7])


def test_web_search_auto_geocodes_wikimedia_file_leads_and_skips_flags(tmp_path, monkeypatch):
    photo = _scene_img(tmp_path / "q.png")
    ctx = ToolContext(photo, tmp_path / "run", Board(tmp_path / "run/board.json"), timeout=5.0)
    monkeypatch.setattr(
        "geo_rails.web_search.search_web_text",
        lambda *_a, **_k: {
            "ok": True,
            "results": [
                {"title": "File:Flag of Finland.svg", "url": "https://commons.wikimedia.org/wiki/File:Flag_of_Finland.svg"},
                {"title": "File:Lehtisaari, Jyväskylä.jpg", "url": "https://commons.wikimedia.org/wiki/File:Lehtisaari,_Jyv%C3%A4skyl%C3%A4.jpg"},
            ],
        },
    )
    monkeypatch.setattr(
        _detective_tools_lookup, "nominatim_search",
        lambda q, *_a: [_detective_tools_lookup.NominatimHit(62.241, 25.749, f"{q}, Finland", "fi")],
    )
    res = _detective_tools_lookup.run_web_search({"query": "Jyvaskyla"}, ctx)
    assert res.ok
    assert res.payload["place_leads"] == ["Lehtisaari, Jyväskylä"]
    assert res.payload["auto_nominatim"][0]["candidate_id"] == "h01"
    assert ctx.board.candidates["h01"].lat == pytest.approx(62.241)


def test_meta_weights_turn0_priors_and_exclude_warns_last_h_anchor(tmp_path):
    board = Board(tmp_path / "b.json")
    plonk = {"ok": True, "hotspots": [{"lat": 43.74, "lon": -80.01, "probability": 0.40, "count": 2}]}
    geoclip = {"ok": True, "hotspots": [{"lat": 57.15, "lon": 24.85, "probability": 0.35, "count": 2}]}
    meta_res = {"ok": True, "countries": [{"label": "Latvia", "score": 0.60}]}
    ids = _detective_intake_consensus.register_consensus_priors(board, plonk, geoclip, meta_res=meta_res)
    assert ids[0] == "p01" and board.candidates["p01"].lat == pytest.approx(57.15)

    photo = _scene_img(tmp_path / "q.png")
    board.add_candidate("h01", "Sigulda", 57.15, 24.85, 0.9)
    ctx = ToolContext(photo, tmp_path, board, timeout=5.0)
    res = _detective_tools.run_exclude({
        "candidate_id": "h01", "reason": "no match", "artifact": str(photo), "covers": "spot",
    }, ctx)
    assert "next_hint" in res.payload
