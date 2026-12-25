"""Verification for detective promotion, walk cache, triangulation, cues, and eval."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest
from PIL import Image

from geo_rails import _detective_tools_visual as visual
from geo_rails import cues_auto, match, meta_lookup, pose
from geo_rails._detective_tools import ToolContext, dispatch
from geo_rails.board import Board
from geo_rails.geo_math import distance_m, step_along_bearing


@pytest.fixture()
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 300), (40, 90, 140)).save(path)
    return path


@pytest.fixture()
def ctx(tmp_path: Path, photo: Path) -> ToolContext:
    return ToolContext(photo, tmp_path, Board(tmp_path / "board.json"),
                       timeout=1.0, image_size=(1600, 900))


def _png(path: Path, colour: tuple[int, int, int] = (10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), colour).save(path)
    return path


def _scorer(target: str, high: float = 0.9, rest: float = 0.1):
    """Road-dominant scene probe: street fixtures must not trip the non-road gate."""

    def score(_path, prompts):
        return [
            0.9 if "public road or street" in prompt
            else high if target in prompt
            else rest
            for prompt in prompts
        ]

    return score


def _load_eval():
    path = Path(__file__).resolve().parents[1] / "scripts" / "eval_blind.py"
    spec = importlib.util.spec_from_file_location("eval_blind", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["eval_blind"] = module
    spec.loader.exec_module(module)
    return module


# Workstream 1: geometric promotion + finish hint


def test_classify_promotes_geometry_despite_weak_semantics() -> None:
    ranked = [
        {"inliers": 15, "dinov2_sim": 0.365, "combined_score": 0.42},
        {"inliers": 9, "dinov2_sim": 0.34, "combined_score": 0.30},
    ]
    promoted = match.classify_match_decision(ranked)
    assert promoted["decision"] == "PLAUSIBLE" and promoted["tier"] == "PLAUSIBLE"
    edge = match.classify_match_decision([
        {"inliers": 12, "dinov2_sim": 0.36, "combined_score": 0.40},
        {"inliers": 4, "dinov2_sim": 0.30, "combined_score": 0.36},
    ])
    assert edge["decision"] == "PLAUSIBLE"
    weak = match.classify_match_decision([
        {"inliers": 10, "dinov2_sim": 0.42, "combined_score": 0.5},
        {"inliers": 9, "dinov2_sim": 0.41, "combined_score": 0.49},
    ])
    flat = match.classify_match_decision([
        {"inliers": 30, "dinov2_sim": 0.70, "combined_score": 0.60},
        {"inliers": 29, "dinov2_sim": 0.69, "combined_score": 0.59},
    ])
    assert weak["decision"] == flat["decision"] == "ABSTAIN"
    below = match.classify_match_decision([
        {"inliers": 11, "dinov2_sim": 0.90, "combined_score": 0.90},
        {"inliers": 1, "dinov2_sim": 0.10, "combined_score": 0.10},
    ])
    assert below["decision"] == "ABSTAIN"


def test_plausible_match_does_not_authorize_confirmation(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx.board.add_candidate("h01", "Test Street", 51.52, -0.071, 1.0)
    ctx.board.record_evidence("h01", "agent", 1.0, "nominatim:Test Street",
                              "nominatim:Test Street")
    candidate = _png(ctx.out_dir / "street" / "wide.jpg")

    def fake_rank(_query, images, **_kwargs):
        return [{"path": images[0], "dinov2_sim": 0.36, "inliers": 15,
                 "combined_score": 0.42, "decision": "PLAUSIBLE"}]

    monkeypatch.setattr(visual, "prepare_match_query", lambda p, _o, auto=True: p)
    monkeypatch.setattr(visual, "_zoomed_views", lambda *_a: [])
    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    result = dispatch("match", {
        "query_image": "query", "candidate_images": [str(candidate)],
        "candidate_id": "h01"}, ctx)
    payload = result.payload
    assert "confirm_ready" not in payload and "proposed_tier" not in payload
    ctx.view_coords[str(candidate.resolve())] = (20.0, 5.0)
    rejected = dispatch("match", {
        "query_image": "query", "candidate_images": [str(candidate)],
        "candidate_id": "h01"}, ctx)
    assert not rejected.ok and "too far" in rejected.error


def test_run_match_without_nominatim_hit_is_not_confirm_ready(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx.board.add_candidate("h02", "Plain candidate", 51.52, -0.071, 1.0)
    candidate = _png(ctx.out_dir / "street" / "wide.jpg")
    monkeypatch.setattr(visual, "prepare_match_query", lambda p, _o, auto=True: p)
    monkeypatch.setattr(visual, "_zoomed_views", lambda *_a: [])
    monkeypatch.setattr(visual.match, "rank_candidates", lambda _q, images, **_k: [
        {"path": images[0], "dinov2_sim": 0.36, "inliers": 15,
         "combined_score": 0.42, "decision": "PLAUSIBLE"}])
    result = dispatch("match", {
        "query_image": "query", "candidate_images": [str(candidate)],
        "candidate_id": "h02"}, ctx)
    assert "confirm_ready" not in result.payload


# Workstream 2: duplicate walk cache + rotated axis hint


def test_street_walk_reuses_duplicate_multistep_walk(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[float, float]] = []

    def fake_fetch(lat: float, lon: float, out_dir: Path, **_kwargs):
        calls.append((lat, lon))
        path = out_dir / f"gsv_PANO_{len(calls)}.jpg"
        Image.new("RGB", (80, 60), (20, 30, 40)).save(path)
        return [{"source": "gsv", "path": str(path), "lat": lat, "lon": lon,
                 "heading": 0.0, "panoid": f"P{len(calls)}", "status": "ok"}]

    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    raw = {"lat": 51.51977, "lon": -0.07262, "bearing_deg": 90.0,
           "steps": 3, "step_m": 30.0}
    first = dispatch("street_walk", raw, ctx)
    assert first.ok and len(calls) == 3
    second = dispatch("street_walk", raw, ctx)
    assert second.ok and len(calls) == 3
    assert second.payload["reused_cache"] is True
    assert second.payload["view_paths"] == first.payload["view_paths"]
    hint = second.payload["next_hint"]
    assert "270" in hint and "180" in hint and "match" in hint


def test_street_walk_different_bearing_still_fetches(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[float] = []

    def fake_fetch(lat: float, lon: float, out_dir: Path, **kwargs):
        calls.append(lat)
        path = out_dir / f"gsv_PANO_{len(calls)}.jpg"
        Image.new("RGB", (80, 60), (20, 30, 40)).save(path)
        return [{"source": "gsv", "path": str(path), "lat": lat, "lon": lon,
                 "heading": 0.0, "panoid": f"P{len(calls)}", "status": "ok"}]

    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    base = {"lat": 51.51977, "lon": -0.07262, "steps": 2, "step_m": 30.0}
    dispatch("street_walk", {**base, "bearing_deg": 90.0}, ctx)
    result = dispatch("street_walk", {**base, "bearing_deg": 130.0}, ctx)
    assert len(calls) == 4
    assert "reused_cache" not in result.payload


# Workstream 3: 2-3 ray triangulation + tool wiring


def _pixel_rays(camera, heading, offsets, distances, width, hfov):
    focal = (width / 2.0) / math.tan(math.radians(hfov) / 2.0)
    rays = []
    for index, (offset, distance) in enumerate(zip(offsets, distances,
                                                   strict=True)):
        lat, lon = step_along_bearing(camera[0], camera[1],
                                      (heading + offset) % 360, distance)
        rays.append({"name": f"L{index}",
                     "px": width / 2.0 + focal * math.tan(math.radians(offset)),
                     "py": 450.0, "lat": lat, "lon": lon})
    return rays


def test_triangulate_recovers_three_pixel_rays() -> None:
    camera, heading = (51.5, -0.1), 45.0
    rays = _pixel_rays(camera, heading, (-20.0, 5.0, 25.0),
                       (300.0, 500.0, 800.0), 1600, 60.0)
    solved = pose.triangulate_bearings(rays, 1600, 900, hfov_deg=60.0)
    assert distance_m(camera[0], camera[1], solved["lat"], solved["lon"]) <= 25.0
    assert abs(solved["heading_deg"] - heading) <= 10.0
    assert solved["crossing_deg"] >= 12.0
    assert solved["error_radius_m"] > 0.0


def test_triangulate_two_explicit_bearings_and_collinear_reject() -> None:
    camera, heading = (51.5, -0.1), 70.0
    offsets = (-20.0, 20.0)
    pixel = _pixel_rays(camera, heading, offsets, (350.0, 600.0), 1600, 60.0)
    rays = [{**ray, "bearing_deg": (heading + offset) % 360}
            for ray, offset in zip(pixel, offsets, strict=True)]
    solved = pose.triangulate_bearings(rays, 1600, 900, hfov_deg=60.0)
    assert distance_m(camera[0], camera[1], solved["lat"], solved["lon"]) <= 25.0
    assert abs((solved["heading_deg"] - heading + 180) % 360 - 180) <= 5.0
    collinear = [
        {"name": "A", "px": 800, "py": 450, "lat": 51.5, "lon": -0.1,
         "bearing_deg": 10.0},
        {"name": "B", "px": 800, "py": 450, "lat": 51.51, "lon": -0.09,
         "bearing_deg": 190.0},
    ]
    with pytest.raises(ValueError, match="collinear"):
        pose.triangulate_bearings(collinear, 1600, 900)


def test_triangulate_action_upserts_board_radius(ctx: ToolContext) -> None:
    camera, heading = (51.5, -0.1), 30.0
    rays = _pixel_rays(camera, heading, (-15.0, 0.0, 15.0),
                       (400.0, 650.0, 900.0), 1600, 60.0)
    result = dispatch("triangulate", {"rays": rays, "width": 1600,
                                      "height": 900}, ctx)
    assert result.ok
    cid = result.payload["candidate_id"]
    candidate = ctx.board.candidates[cid]
    assert candidate.error_radius_m is not None
    assert candidate.error_radius_m <= 50.0
    assert "sat_grid" in result.payload["next_hint"]


# Workstream 4: long-tail cue vocabulary + meta mapping


def test_uniform_scores_produce_no_cues(tmp_path: Path) -> None:
    image = _png(tmp_path / "street.png")
    result = cues_auto.extract_visual_cues(
        image, scorer=lambda _p, prompts: [0.1] * len(prompts))
    assert result.hard_cues == () and result.soft_cues == ()


def test_guardrail_cue_is_soft_and_maps_to_plonkit(tmp_path: Path) -> None:
    image = _png(tmp_path / "street.png")
    result = cues_auto.extract_visual_cues(
        image, scorer=_scorer("w beam guardrail"))
    guard = [d for d in result.soft_cues if d.trait == "guardrails"]
    assert guard and guard[0].value == "w_beam"
    assert guard[0].weight == cues_auto.SOFT_WEIGHT
    assert all(d.trait != "guardrails" for d in result.hard_cues)
    calls = result.recommended_meta_args["meta_calls"]
    assert any(call["category"] == "guardrails" for call in calls)
    direct = next(call for call in calls if call["category"] == "guardrails")
    assert meta_lookup.lookup_meta(**direct)["ok"] is True


def test_utility_pole_cue_maps_to_utility_poles(tmp_path: Path) -> None:
    image = _png(tmp_path / "street.png")
    result = cues_auto.extract_visual_cues(
        image, scorer=_scorer("wooden telegraph"))
    calls = result.recommended_meta_args["meta_calls"]
    poles = [call for call in calls if call["category"] == "utility_poles"]
    assert poles and poles[0]["keywords"] == "wooden telegraph"
    assert meta_lookup.lookup_meta(**poles[0])["count"] >= 1


def test_meta_lookup_accepts_guardrail_aliases() -> None:
    payload = meta_lookup.lookup_meta(category="guardrail",
                                      keywords="wire_rope", limit=5)
    assert payload["ok"] is True
    assert all(row["category"] == "guardrails" for row in payload["entries"])


# Workstream 5: blind eval manifest + metrics


def test_eval_blind_build_dry_run_and_metric_math(tmp_path: Path,
                                                  capsys) -> None:
    module = _load_eval()
    target = tmp_path / "manifest.jsonl"
    built = module.build_manifest(module.SEED, target)
    assert built["rows"] == 50 and target.is_file()
    assert module.main(["--dry-run", "--manifest", str(target)]) == 0
    output = capsys.readouterr().out
    assert '"ok": true' in output
    checks, fixture = module._fixture_checks()
    assert all(check["ok"] for check in checks)
    assert fixture["under_25km_pct"] == 75.0
    assert fixture["false_confirmed_pct"] == 50.0


def test_eval_blind_handles_missing_prediction_and_bad_row(tmp_path: Path) -> None:
    module = _load_eval()
    row = module.ManifestRow("b01", "x", 0.0, 0.0, ("urban_eu",))
    metrics = module.evaluate([row], [])
    assert metrics["missing_predictions"] == 1
    assert metrics["under_100m_pct"] == 0.0
    assert metrics["median_m"] is None
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x", "gt_lat": 0, "gt_lon": 0, "tags": ["urban_eu"]}\n')
    with pytest.raises(ValueError, match="image"):
        module.load_manifest(bad)
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json\n")
    with pytest.raises(ValueError, match="broken.jsonl:1"):
        module.load_manifest(broken)


def test_parse_actions_unwraps_wrapped_actions_batch() -> None:
    from geo_rails import detective

    actions = detective.parse_actions({
        "thought": "parallel lookup",
        "action": "actions",
        "args": {"actions": [
            {"action": "nominatim", "args": {"query": "X"}},
            {"action": "sun", "args": {"lat": 51.5, "lon": -0.1}},
        ]},
    })
    assert [a.action for a in actions] == ["nominatim", "sun"]


def test_resolve_image_handles_crop_prefix_and_prior_rejects_strip(
        ctx: ToolContext) -> None:
    from PIL import Image

    from geo_rails._detective_tools import dispatch
    from geo_rails._detective_tools_base import resolve_image

    crops = ctx.out_dir / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    target = crops / "query_sign_wall_c01.png"
    Image.new("RGB", (530, 120), (20, 30, 40)).save(target)
    assert resolve_image("crop:query_sign_wall", ctx) == target
    res = dispatch("geoclip", {"image": "crop:query_sign_wall", "top_k": 5}, ctx)
    assert not res.ok
    assert "narrow/tiny crop" in res.payload["error"]


def test_abstain_match_blocks_confirm_ready_and_nominatim_proof(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    from geo_rails._detective_gate import enforce_proof_gate

    ctx.board.add_candidate("h02", "Kirkgate, Leeds", 53.795, -1.535, 1.0)
    ctx.board.record_evidence("h02", "agent", 1.0, "nominatim:Kirkgate", "nominatim:Kirkgate")
    candidate = _png(ctx.out_dir / "street" / "wide.jpg")
    monkeypatch.setattr(visual, "prepare_match_query", lambda p, _o, auto=True: p)
    monkeypatch.setattr(visual, "_zoomed_views", lambda *_a: [])
    monkeypatch.setattr(visual.match, "rank_candidates", lambda _q, images, **_k: [
        {"path": images[0], "dinov2_sim": 0.12, "inliers": 14,
         "combined_score": 0.28, "decision": "ABSTAIN"}])
    res = dispatch("match", {"query_image": "query", "candidate_images": [str(candidate)],
                             "candidate_id": "h02"}, ctx)
    assert "confirm_ready" not in res.payload
    trace = [
        {"action": "nominatim", "ok": True, "result": {"candidates": [{"candidate_id": "h02"}]}},
        {"action": "street", "ok": True, "result": {"candidate_id": "h02", "count": 6}},
        {"action": "match", "ok": False, "args": {"candidate_id": "h02"}, "result": res.payload},
    ]
    gate = enforce_proof_gate(ctx.board, trace, "h02", "CONFIRMED")
    assert gate["tier"] != "CONFIRMED" and gate["downgraded"] is True


def test_ocr_worker_drops_google_watermark_into_overlays(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    from geo_rails import _detective_intake as intake_mod
    from geo_rails import ocr_anchor

    monkeypatch.setattr(intake_mod.ocr_anchor, "ocr_image", lambda _p: (
        ocr_anchor.OcrLine("@202600gle", 0.96, (10, 10, 100, 30), "rapid"),
    ))
    payload = intake_mod._ocr_worker(ctx)
    assert payload["lines"] == [] and payload["empty"] is True
    assert [row["text"] for row in payload["overlay_lines"]] == ["@202600gle"]


def test_eval_blind_select_rows_filters_and_validates_ids() -> None:
    module = _load_eval()
    rows = [
        module.ManifestRow("u01", "a.jpg", 1.0, 2.0, ("urban_eu",)),
        module.ManifestRow("u12", "b.jpg", 3.0, 4.0, ("urban_eu",)),
        module.ManifestRow("u17", "c.jpg", 5.0, 6.0, ("night_offroad",)),
    ]
    assert [r.id for r in module._select_rows(rows, 50, "u17, u01, u17")] == ["u17", "u01"]
    assert [r.id for r in module._select_rows(rows, 2, None)] == ["u01", "u12"]
    with pytest.raises(ValueError, match="unknown --ids: u99"):
        module._select_rows(rows, 50, "u01,u99")
    with pytest.raises(ValueError, match="at least one row id"):
        module._select_rows(rows, 50, " , ")


def test_security_ssrf_temp_paths_and_null_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from geo_rails import (
        _aidet_client,
        _detective_llm_io,
        _reverse_serpapi,
        embed,
        match,
        satellite,
    )

    # 1. eval_blind._download & satellite.http_get & embed block unsafe/redirect SSRF URLs.
    module = _load_eval()
    for bad in ("file:///etc/passwd", "http://127.0.0.1/x.jpg", "http://169.254.169.254/latest"):
        with pytest.raises(OSError, match="unsafe URL"):
            module._download(bad, tmp_path, 5.0)
        with pytest.raises(satellite.SatelliteError, match="unsafe URL"):
            satellite.http_get(bad, timeout=2.0)
    monkeypatch.setattr(
        embed.requests, "head",
        lambda *_a, **_k: SimpleNamespace(status_code=302, headers={"Location": "http://127.0.0.1/secret"}),
    )
    assert embed.head_size("https://example.com/model.bin").error == "unsafe_url"
    with pytest.raises(ValueError, match="unsafe URL"):
        embed.speed_probe("http://10.0.0.1/model.bin")

    # 2. Runtime socket & cooldown default outside /tmp without touching host HOME.
    monkeypatch.delenv("GEO_AIDET_SOCKET_PATH", raising=False)
    monkeypatch.delenv("GEO_LLM_COOLDOWN_PATH", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    assert _aidet_client.socket_path().parent == tmp_path / "run"
    assert _detective_llm_io.cooldown_path().parent == tmp_path / "run"
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    assert _aidet_client.socket_path().parent == tmp_path / "home" / ".cache" / "geo_rails"
    assert _detective_llm_io.cooldown_path().parent == tmp_path / "home" / ".cache" / "geo_rails"

    # 3. Freeimage {"image": null} raises controlled RuntimeError; match & _parse_vectors validate dict vectors.
    monkeypatch.setattr(_reverse_serpapi.requests, "post", lambda *a, **k: SimpleNamespace(status_code=200, text="bad", json=lambda: {"image": None}))
    with pytest.raises(RuntimeError, match="image upload failed"):
        _reverse_serpapi._upload_temp_image(b"jpeg", 5.0)
    with pytest.raises(match.MatchError, match="no vectors"):
        match._parse_vectors('{"model": "x", "vectors": "bad"}')
