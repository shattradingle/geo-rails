"""Verification for v5: rectilinear zoom, staging, CLAHE, intake, escalation."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from geo_rails import _detective_intake as intake_mod
from geo_rails import _detective_prompt as prompt
from geo_rails import _detective_tools_visual as visual
from geo_rails import _street_render, match_lg, street_api
from geo_rails._detective_media import MediaInfo
from geo_rails._detective_tools import ToolContext, dispatch
from geo_rails.board import Board


@pytest.fixture()
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 300), (40, 90, 140)).save(path)
    return path


@pytest.fixture()
def ctx(tmp_path: Path, photo: Path) -> ToolContext:
    return ToolContext(photo, tmp_path, Board(tmp_path / "board.json"),
                       timeout=1.0, image_size=(400, 300))


def _gradient(size: tuple[int, int] = (240, 120)) -> Image.Image:
    width, height = size
    array = np.zeros((height, width, 3), dtype=np.uint8)
    array[..., 0] = np.arange(width, dtype=np.uint8)[None, :]
    array[..., 1] = np.arange(height, dtype=np.uint8)[:, None]
    array[..., 2] = 80
    return Image.fromarray(array)


def _png(path: Path, colour: tuple[int, int, int] = (10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), colour).save(path)
    return path


def _view(path: Path, panoid: str = "PANO") -> dict:
    return {"source": "gsv", "path": str(path), "lat": 51.5, "lon": -0.1,
            "heading": 0.0, "panoid": panoid, "status": "ok"}


def test_zoom_center_ratio_noop_and_validation() -> None:
    image = _gradient()
    zoomed = _street_render.zoom_center(image, 60.0)
    scale = math.tan(math.radians(30.0)) / math.tan(math.radians(45.0))
    width, height = image.size
    box = (round((width - width * scale) / 2.0),
           round((height - height * scale) / 2.0),
           round((width + width * scale) / 2.0),
           round((height + height * scale) / 2.0))
    expected = image.crop(box).resize(image.size, Image.Resampling.LANCZOS)
    assert zoomed.size == image.size
    assert np.array_equal(np.asarray(zoomed), np.asarray(expected))
    assert _street_render.zoom_center(image, 85.0) is image
    assert _street_render.zoom_center(image, 90.0) is image
    with pytest.raises(ValueError):
        _street_render.zoom_center(image, 5.0)
    with pytest.raises(ValueError):
        _street_render.zoom_center(image, 60.0, base_fov=200.0)


def test_ggpht_views_integration_uses_zoom_center(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _gradient((320, 240))
    saved: list[Image.Image] = []
    monkeypatch.setattr(street_api, "_fetch_image", lambda *_a, **_k: raw)
    monkeypatch.setattr(street_api, "_save_ok",
                        lambda _target, image: saved.append(image) or True)
    views = street_api._ggpht_views(object(), 51.5, -0.12, tmp_path, [0.0],
                                    fov=45.0)
    assert len(views) == 1 and saved[0].size == raw.size
    assert np.array_equal(np.asarray(saved[0]),
                          np.asarray(_street_render.zoom_center(raw, 45.0)))


def test_street_walk_stages_prefixes_and_forwards_lens(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def fake_fetch(lat: float, lon: float, out_dir: Path, **kwargs) -> list[dict]:
        calls.append(dict(kwargs))
        path = out_dir / "gsv_PANO_0.jpg"
        Image.new("RGB", (80, 60), (20, 30, 40)).save(path)
        return [_view(path, f"PANO{len(calls)}")]

    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    raw = {"lat": 51.51977, "lon": -0.07262, "bearing_deg": 0.0,
           "steps": 1, "step_m": 30.0, "pitch": 12.0, "fov": 60.0}
    first = dispatch("street_walk", raw, ctx)
    second = dispatch("street_walk", raw, ctx)
    assert first.ok and second.ok
    assert calls[0]["pitch"] == 12.0 and calls[0]["fov"] == 60.0
    root = ctx.out_dir / "street_walk"
    assert Path(first.payload["view_paths"][0]).name == "w01_s1_gsv_PANO_0.jpg"
    assert Path(second.payload["view_paths"][0]).name == "w02_s1_gsv_PANO_0.jpg"
    assert (root / "w01_s1_gsv_PANO_0.jpg").is_file()
    assert (root / "w02_s1_gsv_PANO_0.jpg").is_file()


def test_street_walk_default_lens_is_not_forwarded(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    def fake_fetch(lat: float, lon: float, out_dir: Path, **kwargs) -> list[dict]:
        calls.append(dict(kwargs))
        path = out_dir / "gsv_PANO_0.jpg"
        Image.new("RGB", (80, 60), (20, 30, 40)).save(path)
        return [_view(path)]

    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    result = dispatch("street_walk", {
        "lat": 51.52, "lon": -0.07, "bearing_deg": 0.0,
        "steps": 1, "step_m": 30.0}, ctx)
    assert result.ok
    assert "pitch" not in calls[0] and "fov" not in calls[0]
    assert Path(result.payload["view_paths"][0]).name == "w01_s1_gsv_PANO_0.jpg"


def test_street_multi_call_stages_unique_filenames(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch(lat: float, lon: float, out_dir: Path, **_kwargs) -> list[dict]:
        path = out_dir / "gsv_PANO_0.jpg"
        Image.new("RGB", (80, 60), (20, 30, 40)).save(path)
        return [_view(path)]

    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    first = dispatch("street", {"lat": 51.52, "lon": -0.071,
                                "candidate_id": "h01"}, ctx)
    second = dispatch("street", {"lat": 51.55, "lon": -0.08,
                                 "candidate_id": "h01"}, ctx)
    assert first.ok and second.ok
    assert Path(first.payload["view_paths"][0]).name == "s01_gsv_PANO_0.jpg"
    assert Path(second.payload["view_paths"][0]).name == "s02_gsv_PANO_0.jpg"
    assert (ctx.out_dir / "street" / "s01_gsv_PANO_0.jpg").is_file()
    assert (ctx.out_dir / "street" / "s02_gsv_PANO_0.jpg").is_file()


def test_clahe_rgb_boosts_dark_luminance() -> None:
    rng = np.random.default_rng(0)
    dark = rng.integers(0, 40, (60, 80, 3), dtype=np.uint8)
    boosted = match_lg._clahe_rgb(dark)
    assert boosted.shape == dark.shape and boosted.dtype == np.uint8
    assert float(boosted.mean()) > float(dark.mean())
    assert np.array_equal(boosted, match_lg._clahe_rgb(dark))


def _patch_lg_pixels(monkeypatch: pytest.MonkeyPatch, mean: int) -> None:
    monkeypatch.setattr(
        match_lg, "_load_rgb",
        lambda _path: np.full((20, 20, 3), mean, dtype=np.uint8))
    monkeypatch.setattr(match_lg, "_tensor", lambda rgb: rgb)
    monkeypatch.setattr(
        match_lg, "_clahe_rgb", lambda rgb: np.full_like(rgb, 200))


class FakeExtractor:
    def extract(self, tensor: object) -> dict[str, float]:
        return {"mean": float(np.asarray(tensor).mean())}


def test_run_worker_clahe_fallback_picks_higher_inliers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "dark.png"
    target.write_bytes(b"x")
    candidate = tmp_path / "cand.png"
    candidate.write_bytes(b"x")
    _patch_lg_pixels(monkeypatch, 20)

    def fake_counts(target_feat, _candidate, _matcher) -> match_lg.LightGlueMatch:
        if target_feat["mean"] > 100:
            return match_lg.LightGlueMatch("", 12, 9)
        return match_lg.LightGlueMatch("", 5, 2)

    monkeypatch.setattr(match_lg, "_pair_counts", fake_counts)
    payload = match_lg.run_worker(target, [candidate], "superpoint",
                                  extractor=FakeExtractor(), matcher=object())
    row = payload["results"][0]
    assert (row["matches"], row["inliers"]) == (12, 9)


def test_run_worker_bright_target_skips_clahe(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "bright.png"
    target.write_bytes(b"x")
    candidate = tmp_path / "cand.png"
    candidate.write_bytes(b"x")
    _patch_lg_pixels(monkeypatch, 120)

    def fail_boost(_rgb: np.ndarray) -> np.ndarray:
        raise AssertionError("CLAHE must not run on a bright target")

    monkeypatch.setattr(match_lg, "_clahe_rgb", fail_boost)
    monkeypatch.setattr(
        match_lg, "_pair_counts",
        lambda *_a: match_lg.LightGlueMatch("", 5, 2))
    payload = match_lg.run_worker(target, [candidate], "superpoint",
                                  extractor=FakeExtractor(), matcher=object())
    assert payload["results"][0]["inliers"] == 2


def test_escalate_ranks_masked_and_crop_and_picks_winner(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx.board.add_candidate("h01", "target", 51.52, -0.071, 1.0)
    crop = _png(ctx.out_dir / "crops" / "building.png")
    masked = _png(ctx.out_dir / "masked_query.png")
    zoomed = _png(ctx.out_dir / "street" / "gsv_Z_0_p12_f60.jpg")
    seen: list[Path] = []
    outcomes = {str(crop): ("CANDIDATE", 4, 0.4),
                str(masked): ("LOCK", 9, 0.9)}

    def fake_rank(query: Path, images: list[str], timeout: float = 0) -> list[dict]:
        seen.append(Path(query))
        decision, inliers, score = outcomes[str(query)]
        return [{"path": images[0], "decision": decision, "inliers": inliers,
                 "combined_score": score}]

    monkeypatch.setattr(visual, "_zoomed_views", lambda *_a: [zoomed])
    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    args = visual.MatchArgs("query", ("wide.png",), "h01", 1.0, True)
    initial = visual.MatchOutcome([], 3, "ABSTAIN", "", 0.0)
    outcome, extra = visual._escalate(args, ctx, masked, ["wide.png"], initial)
    assert set(seen) == {crop, masked}
    assert outcome is not None and outcome.inliers == 9
    assert outcome.decision == "LOCK"
    assert extra["escalated"] is True and extra["stage1_inliers"] == 3


def test_escalate_survives_one_query_failure(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx.board.add_candidate("h01", "target", 51.52, -0.071, 1.0)
    crop = _png(ctx.out_dir / "crops" / "building.png")
    masked = _png(ctx.out_dir / "masked_query.png")
    zoomed = _png(ctx.out_dir / "street" / "gsv_Z_0_p12_f60.jpg")

    def fake_rank(query: Path, images: list[str], timeout: float = 0) -> list[dict]:
        if Path(query) == crop:
            raise OSError("crop decode failed")
        return [{"path": images[0], "decision": "CANDIDATE", "inliers": 7,
                 "combined_score": 0.5}]

    monkeypatch.setattr(visual, "_zoomed_views", lambda *_a: [zoomed])
    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    args = visual.MatchArgs("query", ("wide.png",), "h01", 1.0, True)
    initial = visual.MatchOutcome([], 3, "ABSTAIN", "", 0.0)
    outcome, _extra = visual._escalate(args, ctx, masked, ["wide.png"], initial)
    assert outcome is not None and outcome.inliers == 7


def test_match_escalation_fires_at_three_inliers(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx.board.add_candidate("h01", "target", 51.52, -0.071, 1.0)
    candidate = _png(ctx.out_dir / "street" / "wide.jpg", (60, 60, 60))
    zoomed = _png(ctx.out_dir / "street" / "gsv_Z_0_p12_f60.jpg")
    calls: list[float] = []

    def fake_rank(query: Path, images: list[str], timeout: float = 0) -> list[dict]:
        calls.append(timeout)
        if len(calls) == 1:
            return [{"path": images[0], "decision": "ABSTAIN", "inliers": 3}]
        return [{"path": images[0], "decision": "LOCK", "inliers": 30,
                 "combined_score": 0.9}]

    monkeypatch.setattr(visual, "prepare_match_query", lambda p, _o, auto=True: p)
    monkeypatch.setattr(visual, "_zoomed_views", lambda *_a: [zoomed])
    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    result = dispatch("match", {
        "query_image": "query", "candidate_images": [str(candidate)],
        "candidate_id": "h01"}, ctx)
    assert result.payload["escalated"] is True
    assert result.payload["stage1_inliers"] == 3
    assert result.payload["decision"] == "LOCK"


def test_ocr_worker_filters_junk_and_music_overlays(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    lines = (
        intake_mod.ocr_anchor.OcrLine("PRINCELETSTREETEL", 0.92, (40, 20, 220, 50), "rapid"),
        intake_mod.ocr_anchor.OcrLine("Poppin Desserts", 0.88, (400, 40, 600, 75), "rapid"),
        intake_mod.ocr_anchor.OcrLine("Na Na Na Na Na", 0.95, (70, 300, 200, 325), "rapid"),
        intake_mod.ocr_anchor.OcrLine("(Caught Slippin)", 0.9, (72, 326, 200, 345), "rapid"),
        intake_mod.ocr_anchor.OcrLine("Ramirez", 0.98, (104, 347, 161, 364), "rapid"),
        intake_mod.ocr_anchor.OcrLine("London", 0.20, (1, 2, 3, 4), "rapid"),
        intake_mod.ocr_anchor.OcrLine("!!", 0.99, (1, 2, 3, 4), "rapid"),
    )
    monkeypatch.setattr(intake_mod.ocr_anchor, "ocr_image", lambda _p: lines)
    payload = intake_mod._ocr_worker(ctx)
    assert [row["text"] for row in payload["lines"]] == [
        "PRINCELETSTREETEL", "Poppin Desserts"]
    assert {row["text"] for row in payload["overlay_lines"]} == {
        "Na Na Na Na Na", "(Caught Slippin)", "Ramirez"}
    assert payload["ignored_count"] == 2
    assert payload["empty"] is False


def test_run_turn0_intake_overlay_only_activates_no_text_gate(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    lines = (
        intake_mod.ocr_anchor.OcrLine("Na Na Na Na Na", 0.95, (1, 2, 3, 4), "rapid"),
    )
    monkeypatch.setattr(intake_mod.ocr_anchor, "ocr_image", lambda _p: lines)
    monkeypatch.setattr(
        intake_mod.cues_auto, "extract_visual_cues",
        lambda _p: SimpleNamespace(hard_cues=(), soft_cues=(),
                                   recommended_meta_args={}))
    monkeypatch.setattr(
        intake_mod.plonk, "predict_plonk",
        lambda _p, **_k: SimpleNamespace(hotspots=()))
    monkeypatch.setattr(
        intake_mod.geoclip, "predict_geoclip",
        lambda _p, **_k: SimpleNamespace(hotspots=()))
    monkeypatch.setattr(
        intake_mod, "prepare_match_query",
        lambda _p, _o, auto_mask=True: ctx.query_image)
    media = MediaInfo("image", str(ctx.query_image), 400, 300)
    result = intake_mod.run_turn0_intake(media, ctx.board, ctx)
    assert result["ocr_empty"] is True
    assert result["ocr"]["lines"] == []
    assert [row["text"] for row in result["ocr"]["overlay_lines"]] == [
        "Na Na Na Na Na"]


def test_prompt_surfaces_overlay_noise_and_crop_budget() -> None:
    intake = {
        "ocr": {"ok": True, "lines": [], "empty": True,
                "overlay_lines": [{"text": "Na Na Na Na Na"}]},
        "ocr_empty": True,
    }
    text = prompt.initial_text(None, {"kind": "image"}, intake)
    assert "overlay noise (untrusted, non-location)" in text
    assert "Na Na Na Na Na" in text
    assert "NO-TEXT GATE ACTIVE" in text
    assert "at most 2 crops" in prompt.SYSTEM_PROMPT
    assert "Reserve the final turn" in prompt.SYSTEM_PROMPT


def test_escalation_zooms_matched_view_coords(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx.board.add_candidate("h01", "origin", 51.5197, -0.0726, 0.8)
    walked = ctx.out_dir / "street_walk" / "w01_s3_ggpht_60.jpg"
    walked.parent.mkdir(parents=True, exist_ok=True)
    _gradient((160, 120)).save(walked)
    ctx.view_coords[str(walked.resolve())] = (51.5201, -0.0706)
    seen_coords: list[tuple[float, float]] = []

    def fake_fetch(lat: float, lon: float, stage: Path, **_k) -> list[dict]:
        seen_coords.append((lat, lon))
        zoomed = stage / "ggpht_60_p12_f60.jpg"
        _gradient((160, 120)).save(zoomed)
        return [{"source": "gsv", "path": str(zoomed), "lat": lat, "lon": lon,
                 "heading": 60.0, "status": "ok"}]

    def fake_rank(_q: Path, images: list[str], **_k) -> list[dict]:
        inliers = 25 if "z01_" in images[0] else 12
        return [{"path": images[0], "dinov2_sim": 0.65, "inliers": inliers,
                 "combined_score": 0.7 if inliers == 25 else 0.35,
                 "decision": "LOCK" if inliers == 25 else "ABSTAIN"}]

    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    result = dispatch("match", {
        "query_image": "query", "candidate_images": [str(walked)],
        "candidate_id": "h01"}, ctx)
    assert seen_coords == [(51.5201, -0.0706)]
    assert result.payload["decision"] == "LOCK"
    assert result.payload["inliers"] == 25
