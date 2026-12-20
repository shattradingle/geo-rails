"""Stage 2 spot-snap tests: widened P/K fetch, VLM tie-break, strict bounds."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from geo_rails import _spot_snap as snap_mod
from geo_rails import _spot_snap_stage2 as stage2
from geo_rails._detective_gate import RING
from geo_rails._detective_tools_base import ToolContext
from geo_rails.board import Board


def _jpg(path: Path, *, query: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    color = (40, 60, 80) if query else (110, 120, 130)
    Image.new("RGB", (64, 64), color).save(path, format="JPEG")
    return path


def _ctx(tmp_path: Path, radius: float | None) -> tuple[Board, ToolContext]:
    query = _jpg(tmp_path / "query.jpg", query=True)
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "ring", 51.5000, -0.1000, error_radius_m=radius)
    return board, ToolContext(query, tmp_path, board)


def _stage1_fetch(lat, lon, out_dir, headings, radius_m, seq):
    path = _jpg(out_dir / f"s1_{seq}.jpg")
    return [{"status": "ok", "path": str(path), "lat": lat, "lon": lon,
             "heading": 0.0, "panoid": f"s1_{seq}"}]


def _stage1_rank(q, paths, timeout=20.0):
    return [{"path": paths[0], "inliers": 10, "dinov2_sim": 0.40,
             "combined_score": 0.30, "decision": "PLAUSIBLE"}]


def _stage1_only_rank(q, paths, timeout=20.0):
    if any("s2_" in p for p in paths):
        return [{"path": p, "inliers": 30, "dinov2_sim": 0.72,
                 "combined_score": 0.85, "decision": "LOCK"} for p in paths[:1]]
    return _stage1_rank(q, paths, timeout)


def test_stage2_widens_radius_and_snaps_on_lock(tmp_path: Path) -> None:
    board, ctx = _ctx(tmp_path, 800.0)
    radii: list[float] = []

    def fetch2(lat, lon, out_dir, headings, radius_m, seq):
        radii.append(radius_m)
        path = _jpg(out_dir / f"s2_{seq}.jpg")
        return [{"status": "ok", "path": str(path), "lat": lat + 0.0005,
                 "lon": lon, "heading": 0.0, "panoid": f"s2_{seq}"}]

    res = snap_mod.maybe_spot_snap(
        board, [], ctx, "h01", RING,
        fetch_fn=_stage1_fetch, rank_fn=_stage1_only_rank,
        stage2_fetch_fn=fetch2, vlm_fn=lambda *_a: {"best_index": 0},
    )
    assert res["snapped"] is True
    assert res["stage"] == 2
    assert res["locked"] is True
    assert radii and set(radii) == {250.0}
    assert board.candidates["h01"].lat == pytest.approx(51.5005)


def test_stage2_vlm_breaks_near_tie(tmp_path: Path) -> None:
    board, ctx = _ctx(tmp_path, 600.0)
    coords = {"a": 51.5004, "b": 51.4996}

    def fetch2(lat, lon, out_dir, headings, radius_m, seq):
        views = []
        for name, offset in (("a", 0.0004), ("b", -0.0004)):
            path = _jpg(out_dir / f"s2_{name}.jpg")
            views.append({"status": "ok", "path": str(path), "lat": lat + offset,
                          "lon": lon, "heading": 0.0, "panoid": f"s2_{name}"})
        return views

    ranked: dict[str, str] = {}

    def rank2(q, paths, timeout=20.0):
        if not any("s2_" in p for p in paths):
            return _stage1_rank(q, paths, timeout)
        ranked.update({Path(p).stem: p for p in paths})
        return [
            {"path": ranked["s2_a"], "inliers": 20, "dinov2_sim": 0.700,
             "combined_score": 0.70, "decision": "LOCK"},
            {"path": ranked["s2_b"], "inliers": 21, "dinov2_sim": 0.705,
             "combined_score": 0.71, "decision": "LOCK"},
        ]

    res = snap_mod.maybe_spot_snap(
        board, [], ctx, "h01", RING,
        fetch_fn=_stage1_fetch, rank_fn=rank2,
        stage2_fetch_fn=fetch2, vlm_fn=lambda *_a: {"best_index": 1},
    )
    assert res["snapped"] is True and res["stage"] == 2
    assert board.candidates["h01"].lat == pytest.approx(coords["b"])


def test_stage2_rejects_unusable_vlm_reply_without_changing_winner(tmp_path: Path) -> None:
    board, ctx = _ctx(tmp_path, 600.0)

    def fetch2(lat, lon, out_dir, headings, radius_m, seq):
        path = _jpg(out_dir / f"s2_{seq}.jpg")
        return [{"status": "ok", "path": str(path), "lat": lat + 0.0003,
                 "lon": lon, "heading": 0.0, "panoid": f"s2_{seq}"}]

    def rank2(q, paths, timeout=20.0):
        if any("s2_" in p for p in paths):
            return [{"path": paths[0], "inliers": 18, "dinov2_sim": 0.70,
                     "combined_score": 0.80, "decision": "LOCK"}]
        return _stage1_rank(q, paths, timeout)

    for index, reply in enumerate(({"best_index": True}, {"best_index": 99}, "nope", None)):
        board, ctx = _ctx(tmp_path / f"bad_{index}", 600.0)
        res = snap_mod.maybe_spot_snap(
            board, [], ctx, "h01", RING,
            fetch_fn=_stage1_fetch, rank_fn=rank2,
            stage2_fetch_fn=fetch2, vlm_fn=lambda *_a, r=reply: r,
        )
        assert res["snapped"] is True and res["stage"] == 2
        assert board.candidates["h01"].lat == pytest.approx(51.5003)


def test_stage2_skips_outside_uncertainty_band_and_keeps_below_threshold(
    tmp_path: Path,
) -> None:
    called = False

    def fetch2(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("stage2 must not run outside the 100m-1.5km band")

    for index, radius in enumerate((None, 50.0, 2000.0)):
        board, ctx = _ctx(tmp_path / f"band_{index}", radius)
        res = snap_mod.maybe_spot_snap(
            board, [], ctx, "h01", RING,
            fetch_fn=_stage1_fetch, rank_fn=_stage1_rank,
            stage2_fetch_fn=fetch2, vlm_fn=lambda *_a: None,
        )
        assert res["reason"] == "below_threshold"
        assert res["snapped"] is False
        assert "stage" not in res
    assert called is False


def test_stage2_contains_fetch_and_rank_failures(tmp_path: Path) -> None:
    board, ctx = _ctx(tmp_path, 800.0)

    def broken_fetch(*_args, **_kwargs):
        raise RuntimeError("upstream down")

    res = snap_mod.maybe_spot_snap(
        board, [], ctx, "h01", RING,
        fetch_fn=_stage1_fetch, rank_fn=_stage1_rank,
        stage2_fetch_fn=broken_fetch, vlm_fn=lambda *_a: None,
    )
    assert res["reason"] == "below_threshold" and res["snapped"] is False

    def fetch2(lat, lon, out_dir, headings, radius_m, seq):
        path = _jpg(out_dir / f"s2_{seq}.jpg")
        return [{"status": "ok", "path": str(path), "lat": lat, "lon": lon,
                 "heading": 0.0, "panoid": f"s2_{seq}"}]

    def broken_rank(q, paths, timeout=20.0):
        if any("s2_" in p for p in paths):
            raise TimeoutError("rank timed out")
        return _stage1_rank(q, paths, timeout)

    board, ctx = _ctx(tmp_path / "rank", 800.0)
    res = snap_mod.maybe_spot_snap(
        board, [], ctx, "h01", RING,
        fetch_fn=_stage1_fetch, rank_fn=broken_rank,
        stage2_fetch_fn=fetch2, vlm_fn=lambda *_a: None,
    )
    assert res["reason"] == "below_threshold"
    assert res["views"] > 0


def test_stage2_default_fetch_uses_free_sources_and_strict_bounds(
    tmp_path: Path, monkeypatch,
) -> None:
    seen: dict[str, object] = {}

    def fake_views(lat, lon, out_dir, headings, radius_m, sources):
        seen.update({"radius_m": radius_m, "sources": sources})
        return []

    monkeypatch.setattr(stage2.street_api, "fetch_street_views", fake_views)
    assert stage2.default_fetch(51.5, -0.1, tmp_path / "stage2", (0.0,), 250.0, 1) == []
    assert seen == {"radius_m": 250.0, "sources": ("panoramax", "kartaview")}

    for bad in ((float("nan"), -0.1), (51.5, 200.0)):
        with pytest.raises(ValueError):
            stage2.default_fetch(bad[0], bad[1], tmp_path / "x", (0.0,), 250.0, 1)
    with pytest.raises(ValueError):
        stage2.default_fetch(51.5, -0.1, tmp_path / "x", (0.0,), 300.0, 1)

    assert stage2.bounded_timeout(20.0) == 20.0
    assert stage2.bounded_timeout(45.0) == 30.0
    for bad_timeout in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            stage2.bounded_timeout(bad_timeout)


def test_beam_fallback_snaps_secondary_hypothesis(tmp_path: Path) -> None:
    query = _jpg(tmp_path / "q_beam.jpg", query=True)
    board = Board(tmp_path / "board_beam.json")
    board.add_candidate("h01", "primary_miss", 51.5000, -0.1000)
    board.add_candidate("h02", "alt_hit", 51.5100, -0.1000)

    def fetch(lat, lon, out_dir, headings, radius_m, seq):
        tag = "alt" if lat > 51.505 else "miss"
        path = _jpg(out_dir / f"{tag}_{seq}.jpg")
        return [{"status": "ok", "path": str(path), "lat": lat, "lon": lon,
                 "heading": 0.0, "panoid": f"{tag}_{seq}"}]

    def rank(_q, paths, timeout=20.0):
        if any("alt_" in p for p in paths):
            return [{"path": paths[0], "inliers": 18, "dinov2_sim": 0.62,
                     "combined_score": 0.85, "decision": "LOCK"}]
        return [{"path": paths[0], "inliers": 2, "dinov2_sim": 0.12,
                 "combined_score": 0.15, "decision": "ABSTAIN"}]

    ctx = ToolContext(query, tmp_path, board, timeout=5.0)
    trace = [{"step": 0, "action": "crop", "args": {}, "ok": True, "result": {"ok": True}}]
    res = snap_mod.maybe_spot_snap(
        board, trace, ctx, "h01", RING,
        fetch_fn=fetch, stage2_fetch_fn=lambda *_a: [], rank_fn=rank, vlm_fn=lambda *_a: None,
    )
    assert res["snapped"] is True
    assert res["candidate_id"] == "h02"
    assert res["stage"] == "beam"
    assert res["locked"] is True


def test_no_coverage_on_primary_runs_beam_fallback_and_confirmed_locks(tmp_path: Path) -> None:
    query = _jpg(tmp_path / "q_nocov.jpg", query=True)
    board = Board(tmp_path / "board_nocov.json")
    board.add_candidate("h01", "rural_gap", 51.5000, -0.1000)
    board.add_candidate("h02", "street_hit", 51.5200, -0.1000)

    def fetch(lat, lon, out_dir, headings, radius_m, seq):
        if lat < 51.51:
            return []  # primary has zero street coverage
        path = _jpg(out_dir / f"cov_{seq}.jpg")
        return [{"status": "ok", "path": str(path), "lat": lat, "lon": lon,
                 "heading": 0.0, "panoid": f"cov_{seq}"}]

    def rank(_q, paths, timeout=20.0):
        return [{"path": paths[0], "inliers": 30, "dinov2_sim": 0.72,
                 "combined_score": 0.88, "decision": "STRONG"}]

    ctx = ToolContext(query, tmp_path, board, timeout=5.0)
    trace = [{"step": 0, "action": "crop", "args": {}, "ok": True, "result": {"ok": True}}]
    res = snap_mod.maybe_spot_snap(
        board, trace, ctx, "h01", RING,
        fetch_fn=fetch, stage2_fetch_fn=lambda *_a: [], rank_fn=rank, vlm_fn=lambda *_a: None,
    )
    assert res["snapped"] is True
    assert res["candidate_id"] == "h02"
    assert res["locked"] is True
