"""Verification for detective v4 fixes: compacting, intake, escalation, gates."""

from __future__ import annotations

import io
import json
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests
from PIL import Image

from geo_rails import _detective_intake as intake_mod
from geo_rails import _detective_prompt as prompt
from geo_rails import _detective_tools_spatial as spatial
from geo_rails import _detective_tools_visual as visual
from geo_rails import _gsv_coverage, detective, street_api
from geo_rails._detective_gate import enforce_proof_gate
from geo_rails._detective_media import MediaInfo
from geo_rails._detective_tools import ToolContext, dispatch
from geo_rails._detective_tools_base import resolve_image
from geo_rails._geoclip_types import Hotspot
from geo_rails.board import Board


@pytest.fixture()
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (1200, 800), (40, 90, 140)).save(path, quality=90)
    return path


@pytest.fixture()
def ctx(tmp_path: Path, photo: Path) -> ToolContext:
    board = Board(tmp_path / "board.json")
    return ToolContext(photo, tmp_path, board, timeout=2.0,
                       image_size=(1200, 800))


def _png(path: Path, colour: tuple[int, int, int] = (10, 20, 30)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), colour).save(path)
    return path


def _hotspot(lat: float, lon: float) -> Hotspot:
    return Hotspot(lat, lon, 0.8, 7, (lat, lon, lat, lon), ())


def test_compact_result_preserves_v4_fields() -> None:
    result = {
        "action": "match", "ok": True, "view_paths": ["a.png"],
        "hint": "h", "next_hint": "n", "candidate_id": "h01",
        "lat": 51.5, "lon": -0.1, "escalated": True, "stage1_inliers": 8,
        "escalation_note": "zoomed", "ranking": [{"path": "a.png"}],
        "dropped_heavy": "x" * 1000,
    }
    trimmed = prompt.compact_result(result)
    for key in ("view_paths", "hint", "next_hint", "candidate_id", "lat", "lon",
                "escalated", "stage1_inliers", "escalation_note"):
        assert trimmed[key] == result[key]
    assert "dropped_heavy" not in trimmed


def test_resolve_image_aliases_and_artifact_dirs(ctx: ToolContext) -> None:
    photo = ctx.query_image
    assert resolve_image("query", ctx) == photo
    for alias in ("query.jpg", "query.png", "QUERY.JPEG", photo.name):
        assert resolve_image(alias, ctx) == photo
    for sub, name in (("crops", "crop_a.png"), ("street", "street_a.png"),
                      ("street_walk", "walk_a.png"), ("sat", "sat_a.png"),
                      ("frames", "frame_a.png")):
        target = _png(ctx.out_dir / sub / name)
        assert resolve_image(name, ctx) == target
    with pytest.raises(FileNotFoundError, match="missing"):
        resolve_image("nope.png", ctx)


def _patch_intake_workers(monkeypatch: pytest.MonkeyPatch, barrier: threading.Barrier,
                          fail_plonk: bool = False) -> None:
    def wait() -> None:
        barrier.wait(timeout=5)

    def fake_ocr(_image: Path) -> tuple:
        wait()
        return (intake_mod.ocr_anchor.OcrLine("Main St", 0.91, (1, 2, 3, 4), "rapid"),)

    def fake_cues(_image: Path) -> SimpleNamespace:
        wait()
        hard = SimpleNamespace(trait="driving_side", value="right")
        soft = SimpleNamespace(trait="bollards", value="white_bands")
        return SimpleNamespace(hard_cues=(hard,), soft_cues=(soft,),
                               recommended_meta_args={"cues": ["driving_side:right"]})

    def fake_plonk(_image: Path, **_kwargs: object) -> SimpleNamespace:
        wait()
        if fail_plonk:
            raise OSError("plonk weights missing")
        return SimpleNamespace(hotspots=(_hotspot(48.85, 2.35),))

    def fake_geoclip(_image: Path, **_kwargs: object) -> SimpleNamespace:
        wait()
        return SimpleNamespace(hotspots=(_hotspot(51.5, -0.1),))

    monkeypatch.setattr(intake_mod.ocr_anchor, "ocr_image", fake_ocr)
    monkeypatch.setattr(intake_mod.cues_auto, "extract_visual_cues", fake_cues)
    monkeypatch.setattr(intake_mod.plonk, "predict_plonk", fake_plonk)
    monkeypatch.setattr(intake_mod.geoclip, "predict_geoclip", fake_geoclip)


def test_run_turn0_intake_parallel_and_board_upserts(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    barrier = threading.Barrier(4)
    _patch_intake_workers(monkeypatch, barrier)
    masked = _png(ctx.out_dir / "masked_query.png", (128, 128, 128))
    monkeypatch.setattr(intake_mod, "prepare_match_query",
                        lambda _p, _o, auto_mask=True: masked)
    media = MediaInfo("image", str(ctx.query_image), 1200, 800)
    result = intake_mod.run_turn0_intake(media, ctx.board, ctx)
    assert result["ocr"]["ok"] and result["ocr"]["lines"][0]["text"] == "Main St"
    assert result["ocr_empty"] is False
    assert result["cues"]["hard_cues"] == ["driving_side:right"]
    assert result["plonk"]["registered"] and result["geoclip"]["registered"]
    assert Path(result["masked_query"]) == masked
    labels = [cand.label for cand in ctx.board.candidates.values()]
    assert any(label.startswith("plonk hotspot") for label in labels)
    assert any(label.startswith("geoclip hotspot") for label in labels)


def test_run_turn0_intake_degrades_cleanly(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    barrier = threading.Barrier(3)
    _patch_intake_workers(monkeypatch, barrier, fail_plonk=True)
    monkeypatch.setattr(intake_mod.ocr_anchor, "ocr_image", lambda _p: ())
    monkeypatch.setattr(intake_mod, "prepare_match_query",
                        lambda _p, _o, auto_mask=True: ctx.query_image)
    media = MediaInfo("image", str(ctx.query_image), 1200, 800)
    result = intake_mod.run_turn0_intake(media, ctx.board, ctx)
    assert result["plonk"]["ok"] is False
    assert "weights missing" in result["plonk"]["error"]
    assert result["geoclip"]["ok"] is True
    assert result["ocr_empty"] is True
    assert result["masked_query"] is None
    assert list(ctx.board.candidates)  # geoclip still registered


def test_investigate_auto_intake_injects_turn0_without_extra_step(
    tmp_path: Path, photo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    masked = _png(tmp_path / "masked_query.png", (128, 128, 128))
    intake = {
        "ocr": {"ok": True, "lines": [{"text": "Main St", "confidence": 0.9,
                                        "box": [1, 2, 3, 4]}], "count": 1,
                "empty": False},
        "ocr_empty": False,
        "cues": {"ok": True, "hard_cues": ["driving_side:right"],
                 "soft_cues": [], "recommended_meta_args": {}},
        "plonk": {"ok": True, "hotspots": [{"lat": 48.85, "lon": 2.35}],
                  "registered": []},
        "geoclip": {"ok": True, "hotspots": [], "registered": []},
        "masked_query": str(masked),
    }
    monkeypatch.setattr(detective, "run_turn0_intake",
                        lambda _m, _b, _c: intake)
    seen: list[list[dict]] = []

    def fake_llm(messages: list[dict], **_kwargs: object) -> str:
        seen.append(messages)
        return json.dumps({"thought": "done", "action": "finish",
                           "args": {"candidate_id": None,
                                    "proposed_tier": "ABSTAIN",
                                    "summary": "no proof"}})

    payload = detective.investigate(
        str(photo), str(tmp_path / "run"), llm_fn=fake_llm,
        settings=detective._offline_settings(), auto_intake=True, max_steps=2)
    assert payload["intake"] == intake
    assert payload["steps"] == 1
    text = seen[0][1]["content"]
    assert isinstance(text, list)
    assert 'Turn-0 OCR (untrusted image text): ["Main St"]' in text[0]["text"]
    image_blocks = [block for block in text if block["type"] == "image_url"]
    assert len(image_blocks) == 2  # query + person-masked copy


def _stage2_visual(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch,
                   stage2: tuple[str, int]) -> list[dict]:
    ctx.board.add_candidate("h01", "target", 51.52, -0.071, 1.0)
    crop = _png(ctx.out_dir / "crops" / "building.png", (90, 80, 70))
    wide = _png(ctx.out_dir / "street" / "wide.jpg", (60, 60, 60))
    calls: list[dict] = []
    ranks: list[tuple[Path, list[str]]] = []

    def fake_fetch(lat: float, lon: float, out_dir: Path, **kwargs: object) -> list[dict]:
        calls.append(kwargs)
        _png(out_dir / "gsv_PANO_0_p12_f60.jpg", (70, 80, 90))
        return [{"source": "gsv", "status": "ok",
                 "path": str(out_dir / "gsv_PANO_0_p12_f60.jpg"),
                 "lat": lat, "lon": lon, "heading": 0.0}]

    def fake_rank(query: Path, images: list[str], timeout: float = 0) -> list[dict]:
        ranks.append((Path(query), list(images)))
        if len(ranks) == 1:
            return [{"path": images[0], "decision": "CANDIDATE",
                     "inliers": 8, "combined_score": 0.4, "dinov2_sim": 0.5}]
        return [{"path": images[0], "decision": stage2[0],
                 "inliers": stage2[1], "combined_score": 0.55,
                 "dinov2_sim": 0.6}]

    monkeypatch.setattr(visual, "prepare_match_query", lambda p, _o, auto=True: p)
    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    result = dispatch("match", {
        "query_image": "query", "candidate_images": [str(wide)],
        "candidate_id": "h01"}, ctx)
    assert result.payload["escalated"] is True
    assert result.payload["stage1_inliers"] == 8
    assert calls and calls[0]["pitch"] == -12.0 and calls[0]["fov"] == 60.0
    assert ranks[1][0] == crop and "p12_f60" in ranks[1][1][0]
    return [result.payload]


def test_match_escalation_upgrades_lock_for_proof(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _stage2_visual(ctx, monkeypatch, ("LOCK", 14))[0]
    assert payload["decision"] == "LOCK" and payload["inliers"] == 14
    trace = [{"action": "match", "ok": True,
              "args": {"candidate_id": "h01"}, "result": payload}]
    gate = enforce_proof_gate(ctx.board, trace, "h01", "CONFIRMED")
    assert gate["tier"] == "RING"
    assert "single_lineage_only" in gate["evidence_ledger"]["blockers"]


def test_match_escalation_abstain_suggests_street_walk(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _stage2_visual(ctx, monkeypatch, ("ABSTAIN", 8))[0]
    assert payload["decision"] == "ABSTAIN"
    assert "street_walk" in payload["next_hint"]
    assert "30" in payload["next_hint"]
    assert payload["escalation_note"]


def test_no_text_gate_blocks_then_sun_allows_sat_grid(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    gated = replace(ctx, require_physics_before_sat_grid=True)
    blocked = dispatch("sat_grid", {"lat": 51.5, "lon": -0.1}, gated)
    assert blocked.ok is False
    assert "no_text_gate" in (blocked.error or "")

    sun = dispatch("sun", {"lat": 51.5, "lon": -0.1,
                           "timestamp_utc": "2024-06-01T12:00:00+00:00"}, gated)
    assert sun.ok and "sun" in gated.executed_actions
    artifact = _png(ctx.out_dir / "sat_grid.png")
    monkeypatch.setattr(spatial.sat_grid, "build_sat_grid",
                        lambda *_a, **_k: {"image_path": artifact,
                                           "cells": [], "zoom": 17,
                                           "radius_m": 2500.0})
    allowed = dispatch("sat_grid", {"lat": 51.5, "lon": -0.1}, gated)
    assert allowed.ok and "sat_grid" in gated.executed_actions


def test_no_text_gate_overpass_intersect_allows_sat_grid(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    gated = replace(ctx, require_physics_before_sat_grid=True)

    def fake_intersect(*_args: object, **_kwargs: object) -> dict:
        return {"hits": []}

    artifact = _png(ctx.out_dir / "sat_grid2.png")
    monkeypatch.setattr(spatial.overpass_intersect,
                        "query_spatial_intersection", fake_intersect)
    monkeypatch.setattr(spatial.sat_grid, "build_sat_grid",
                        lambda *_a, **_k: {"image_path": artifact,
                                           "cells": [], "zoom": 17,
                                           "radius_m": 2500.0})
    hits = dispatch("overpass_intersect", {
        "anchor_lat": 51.5, "anchor_lon": -0.1,
        "features": ["building=warehouse", "landuse=industrial"]}, gated)
    assert hits.ok and "overpass_intersect" in gated.executed_actions
    assert dispatch("sat_grid", {"lat": 51.5, "lon": -0.1}, gated).ok


class FakeResponse:
    def __init__(self, status: int = 200, text: str = "", content: bytes = b"") -> None:
        self.status_code, self.text, self.content = status, text, content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> object:
        return {}


class FakeSession:
    def __init__(self, handler: object) -> None:
        self.handler, self.calls = handler, []

    def get(self, url: str, **kwargs: object) -> FakeResponse:
        self.calls.append(("GET", url, kwargs))
        return self.handler("GET", url, kwargs)

    def post(self, url: str, **kwargs: object) -> FakeResponse:
        self.calls.append(("POST", url, kwargs))
        return self.handler("POST", url, kwargs)


def _gsv_payload() -> str:
    location = [[None, None, 51.5, -0.12], None, [[0.0]]]
    body = [None, [None, "PANO"], None, None, None, [[None, location]],
            [None] * 7 + [[2024, 1]]]
    return json.dumps([[0], body])


def test_street_pitch_fov_format_filenames_and_cache(tmp_path: Path) -> None:
    array = np.random.default_rng(3).integers(0, 255, (480, 640, 3),
                                              dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG")
    image = FakeResponse(content=buffer.getvalue())

    def handler(method: str, url: str, _kwargs: object) -> FakeResponse:
        if method == "POST" or "SingleImageSearch" in url:
            return FakeResponse(text=_gsv_payload())
        return image

    session = FakeSession(handler)
    tilted = street_api.fetch_street_views(
        51.5, -0.12, tmp_path, headings=(0,), sources=("gsv",),
        session=session, pitch=12.0, fov=60.0)
    assert tilted and Path(tilted[0]["path"]).name.endswith("_p12_f60.jpg")
    assert any("pitch=12.0" in url and "thumbfov=60" in url
               for _method, url, _kwargs in session.calls)
    assert "&pitch=12" in _gsv_coverage.ggpht_url(51.5, -0.12, 0, 640, 480,
                                                  pitch=12.0)
    wide = street_api.fetch_street_views(
        51.5, -0.12, tmp_path, headings=(0,), sources=("gsv",),
        session=session)
    assert wide and not Path(wide[0]["path"]).name.endswith("_p12_f60.jpg")
    assert Path(wide[0]["path"]).name != Path(tilted[0]["path"]).name


def test_equirect_pitch_tilts_upward() -> None:
    image = np.zeros((180, 360, 3), dtype=np.uint8)
    image[:90, :] = (10, 10, 240)   # north / up half
    image[90:, :] = (240, 10, 10)   # south / down half
    flat = street_api.equirect_to_perspective(image, 0.0)
    up = street_api.equirect_to_perspective(image, 0.0, 60.0, 30.0)
    assert not np.array_equal(flat, up)
    centre = up[up.shape[0] // 2, up.shape[1] // 2]
    assert int(centre[2]) > int(centre[0])  # looks at the up/north half


def test_street_pitch_is_ignored_for_flat_kartaview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view_path = _png(tmp_path / "kartaview.jpg")

    def fake_karta(_session: object, lat: float, lon: float, _out: Path,
                   headings: list[float], _radius: float) -> list:
        return [street_api.StreetView("kartaview", str(view_path), lat, lon,
                                      headings[0], None, None, 0.0, "ok")]

    monkeypatch.setattr(street_api, "fetch_kartaview_views", fake_karta)
    views = street_api.fetch_street_views(
        51.5, -0.12, tmp_path, headings=(0,), sources=("kartaview",),
        pitch=12.0, fov=60.0)
    assert views and views[0]["source"] == "kartaview"


def test_street_cache_accepts_legacy_tuple_entries(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached = _png(ctx.out_dir / "legacy.png")
    ctx.street_history.append((51.52, -0.071, [str(cached)]))
    monkeypatch.setattr(visual.street_api, "fetch_street_views",
                        lambda *_a, **_k: pytest.fail("must reuse cache"))
    result = dispatch("street", {"lat": 51.52, "lon": -0.071}, ctx)
    assert result.ok and result.payload["reused_cache"] is True
    assert result.payload["view_paths"] == [str(cached)]
