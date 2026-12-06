"""TDD tests for detective tool wiring of offstreet, planning_photos, structural_narrow, oblique_aerial."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from geo_rails import (
    _detective_prompt,
    _detective_tools,
    board,
    oblique_venue,
    offstreet,
    planning_photos,
    street_api,
    structural_narrow,
)
from geo_rails._detective_tools_base import ToolContext


def _write_jpg(path: Path, seed: int = 1) -> Path:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(180, 240, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG")
    return path


def _ctx(tmp_path: Path) -> ToolContext:
    q = _write_jpg(tmp_path / "query.jpg", seed=99)
    return ToolContext(query_image=q, out_dir=tmp_path / "run", board=board.Board(tmp_path / "board.json"))


def test_prompt_lists_new_offstreet_tools() -> None:
    for name in ("offstreet", "planning_photos", "structural_narrow", "oblique_aerial"):
        assert name in _detective_prompt.TOOLS


def test_dispatch_offstreet_stages_views_contact_sheet_and_view_coords(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path)

    def fake_offstreet(lat, lon, out_dir, **kwargs):
        p = _write_jpg(Path(out_dir) / "la_0.jpg", seed=2)
        return {
            "views": [{
                "source": "lookaround", "path": str(p), "lat": lat, "lon": lon,
                "heading": 90.0, "panoid": "1", "distance_m": 5.0, "status": "ok",
            }],
            "errors": {}, "count": 1,
        }

    def fake_wd(lat, lon, out_dir, **kwargs):
        p = _write_jpg(Path(out_dir) / "wd_Q1.jpg", seed=3)
        return [{
            "source": "wikidata", "path": str(p), "lat": lat + 0.0001, "lon": lon,
            "heading": 0.0, "panoid": "Q1", "distance_m": 11.0, "title": "Brick Court", "status": "ok",
        }]

    monkeypatch.setattr(offstreet, "fetch_offstreet_views", fake_offstreet)
    monkeypatch.setattr(oblique_venue, "fetch_wikidata_geo_photos", fake_wd)

    res = _detective_tools.dispatch(
        "offstreet", {"lat": 51.511, "lon": -0.1277, "radius_m": 150, "pitch": -15}, ctx
    )
    assert res.ok is True
    assert res.payload["count"] == 2
    cid = res.payload["candidate_id"]
    assert cid in ctx.candidate_views and len(ctx.candidate_views[cid]) == 2
    assert len(ctx.view_coords) == 2
    assert res.artifacts and Path(res.artifacts[0]).is_file()


def test_dispatch_planning_photos_stages_rear_shots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path)

    def fake_plan(lat, lon, out_dir, **kwargs):
        p = _write_jpg(Path(out_dir) / "plan_00.jpg", seed=5)
        return {
            "views": [{
                "source": "planning", "path": str(p), "lat": lat, "lon": lon,
                "heading": 0.0, "panoid": "25/001/FULL", "distance_m": 14.0,
                "address": "44 Rear Mews", "app_uid": "25/001/FULL",
                "doc_title": "Existing Photos", "status": "ok",
            }],
            "count": 1, "applications_checked": 2, "errors": {},
        }

    monkeypatch.setattr(planning_photos, "fetch_planning_photos", fake_plan)
    res = _detective_tools.dispatch(
        "planning_photos", {"lat": 51.512, "lon": -0.135, "radius_m": 200}, ctx
    )
    assert res.ok is True
    assert res.payload["count"] == 1
    assert res.payload["candidate_id"] in ctx.candidate_views
    assert res.artifacts and Path(res.artifacts[0]).is_file()


def test_dispatch_structural_narrow_and_pin_top(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(
        structural_narrow,
        "narrow_structural",
        lambda *a, **kw: {
            "candidates": [{
                "source": "nhle", "label": "Goodwin's Court (Grade II*)",
                "lat": 51.5112, "lon": -0.1274, "distance_m": 40.0,
                "score": 11.0, "reasons": ["red brick", "cornice"],
            }],
            "count": 1, "errors": {},
        },
    )
    res = _detective_tools.dispatch(
        "structural_narrow",
        {"lat": 51.511, "lon": -0.1277, "keywords": ["red brick", "cornice"], "pin_top": 1},
        ctx,
    )
    assert res.ok is True
    assert res.payload["count"] == 1
    assert len(res.payload["pinned_ids"]) == 1
    assert res.payload["pinned_ids"][0] in ctx.board.candidates


def test_dispatch_oblique_aerial_returns_contact_sheet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path)

    def fake_ob(lat, lon, out_dir, **kwargs):
        paths = [_write_jpg(Path(out_dir) / f"c_{b}.jpg", seed=b + 1) for b in (0, 90)]
        return {
            "mode": "esri_z19_courtyard",
            "views": [{"source": "esri_courtyard", "path": str(p), "lat": lat, "lon": lon, "heading": h, "status": "ok"}
                      for p, h in zip(paths, (0.0, 90.0), strict=True)],
            "count": 2,
            "earth_3d_url": "https://earth.google.com/web/@51.511000,-0.127700,60a,220d,35y,0h,60t,0r",
        }

    monkeypatch.setattr(oblique_venue, "fetch_oblique_aerial", fake_ob)
    res = _detective_tools.dispatch("oblique_aerial", {"lat": 51.511, "lon": -0.1277}, ctx)
    assert res.ok is True
    assert res.payload["mode"] == "esri_z19_courtyard"
    assert res.artifacts and Path(res.artifacts[0]).is_file()


def test_street_api_accepts_lookaround_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_la(lat, lon, out_dir, headings, radius_m, **kwargs):
        p = _write_jpg(Path(out_dir) / "la_0.jpg", seed=7)
        return [{
            "source": "lookaround", "path": str(p), "lat": lat, "lon": lon,
            "heading": float(headings[0]), "panoid": "la1", "date": "2025-06-25",
            "distance_m": 4.0, "status": "ok",
        }]

    monkeypatch.setattr(offstreet, "fetch_lookaround_views", fake_la)
    views = street_api.fetch_street_views(
        51.5105, -0.1277, tmp_path, headings=(90,), sources=("lookaround",), radius_m=50.0,
    )
    assert len(views) == 1
    assert views[0]["source"] == "lookaround"
