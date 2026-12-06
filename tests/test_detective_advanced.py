"""TDD tests for _detective_tools_advanced wiring (gsv_history, lidar_skyline, multi_frame_fuse, audio_night_cues, doc_exhaust, rectify_crop)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from geo_rails import (
    _detective_gate,
    _detective_guard,
    _detective_prompt,
    _detective_tools,
    board,
    doc_exhaust,
    global_street,
    lidar_skyline,
    night_audio,
    rectify,
)
from geo_rails._detective_tools_base import ToolContext, resolve_image


def _write_jpg(path: Path, seed: int = 2) -> Path:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(180, 240, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)
    return path


def _ctx(tmp_path: Path) -> ToolContext:
    q = _write_jpg(tmp_path / "query.jpg", seed=9)
    return ToolContext(query_image=q, out_dir=tmp_path / "run", board=board.Board(tmp_path / "board.json"))


def test_prompt_guard_and_gate_include_advanced_tools() -> None:
    expected = {"gsv_history", "lidar_skyline", "multi_frame_fuse", "audio_night_cues", "doc_exhaust", "rectify_crop"}
    assert expected <= set(_detective_prompt.TOOLS)
    assert {"gsv_history", "lidar_skyline", "doc_exhaust"} <= _detective_guard.VERIFY_RESET
    assert {"gsv_history", "lidar_skyline", "multi_frame_fuse", "doc_exhaust"} <= _detective_gate.RING_TOOLS


def test_dispatch_gsv_history_and_doc_exhaust_stage_and_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(
        global_street, "fetch_gsv_historical_views",
        lambda lat, lon, out_dir, **kw: [{
            "source": "gsv_hist", "path": str(_write_jpg(Path(out_dir) / "hist_0.jpg", 3)),
            "lat": lat, "lon": lon, "heading": 0.0, "panoid": "p1", "date": "2017-03", "status": "ok",
        }],
    )
    r1 = _detective_tools.dispatch("gsv_history", {"lat": 51.5129, "lon": -0.1280}, ctx)
    assert r1.ok is True and r1.payload["count"] == 1
    assert resolve_image(Path(r1.payload["view_paths"][0]).name, ctx).is_file()

    monkeypatch.setattr(
        doc_exhaust, "fetch_lbc_and_appeal_docs",
        lambda lat, lon, out_dir, **kw: {
            "views": [{
                "source": "doc_exhaust", "path": str(_write_jpg(Path(out_dir) / "lbc_0.jpg", 4)),
                "lat": lat, "lon": lon, "heading": 0.0, "address": "14 West St", "status": "ok",
            }],
            "count": 1, "sightlines": [{"nhle_entries": ["1379185"], "sightlines": ["south elevation"]}], "errors": {},
        },
    )
    r2 = _detective_tools.dispatch("doc_exhaust", {"lat": 51.5129, "lon": -0.1280}, ctx)
    assert r2.ok is True and r2.payload["count"] == 1
    assert r2.payload["sightlines"]
    assert resolve_image(Path(r2.payload["view_paths"][0]).name, ctx).is_file()


def test_dispatch_lidar_multi_frame_night_and_rectify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(lidar_skyline, "fetch_ea_dsm_patch", lambda lat, lon, **kw: (np.full((41, 41), 20.0, dtype=np.float32), {"pixel_m": 1.0}))
    r_lid = _detective_tools.dispatch("lidar_skyline", {"lat": 51.5110, "lon": -0.1277}, ctx)
    assert r_lid.ok is True and "sky_view_factor" in r_lid.payload

    r_mf = _detective_tools.dispatch("multi_frame_fuse", {
        "frames": [
            {"frame_id": "f1", "timestamp_s": 0, "candidates": [{"label": "A", "lat": 51.5129, "lon": -0.1280, "score": 0.8}]},
            {"frame_id": "f2", "timestamp_s": 60, "candidates": [{"label": "B", "lat": 51.5131, "lon": -0.1278, "score": 0.7}]},
        ],
        "pin_top": 1,
    }, ctx)
    assert r_mf.ok is True and r_mf.payload["count"] == 1 and len(r_mf.payload["pinned_ids"]) == 1

    monkeypatch.setattr(night_audio, "analyze_night_sky", lambda p: {"is_night": True, "density_bucket": "dense_urban_core"})
    r_na = _detective_tools.dispatch("audio_night_cues", {"image": "query"}, ctx)
    assert r_na.ok is True and r_na.payload["night_sky"]["density_bucket"] == "dense_urban_core"

    monkeypatch.setattr(rectify, "rectify_facade", lambda src, dst, **kw: {"rectified": True, "path": str(_write_jpg(Path(dst), 8)), "tilt_deg": 18.0})
    r_rc = _detective_tools.dispatch("rectify_crop", {"image": "query"}, ctx)
    assert r_rc.ok is True and r_rc.payload["rectified"] is True
    assert resolve_image(Path(r_rc.payload["path"]).name, ctx).is_file()
