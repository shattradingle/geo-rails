"""Red-first regression tests for detective prompt, gate deadlock, and verification fixes."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from PIL import Image

from geo_rails import _detective_prompt as prompt_mod
from geo_rails import _detective_tools_geo as geo_tools
from geo_rails import _detective_tools_spatial as spatial
from geo_rails import _detective_verify as verify_mod
from geo_rails import detective
from geo_rails._detective_deadline import bind_deadline
from geo_rails._detective_media import prepare_media
from geo_rails._detective_tools import dispatch
from geo_rails._detective_tools_base import ToolContext, ToolResult
from geo_rails.board import Board
from geo_rails.overpass_intersect import IntersectError


def _img(path: Path, color: tuple[int, int, int] = (90, 130, 170)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)
    return path


def _ctx(tmp_path: Path, **kw: object) -> ToolContext:
    query = _img(tmp_path / "query.jpg")
    board = Board(tmp_path / "board.json", reset=True)
    return ToolContext(query_image=query, out_dir=tmp_path, board=board, **kw)  # type: ignore[arg-type]


def test_initial_text_filters_disabled_tools_and_deadlocked_no_text_gate() -> None:
    intake = {"ocr_empty": True}
    # Config without reverse/web_search/meta_lookup/sat_grid (e.g. C2/restricted)
    allowed = frozenset({"crop", "nominatim", "street", "match", "finish"})
    text = prompt_mod.initial_text(None, {"kind": "image"}, intake=intake, allowed_tools=allowed)
    assert "reverse" not in text.lower()
    assert "web_search" not in text
    assert "meta_lookup" not in text
    assert "NO-TEXT GATE ACTIVE" not in text
    assert "nominatim" in text

    # Config with sat_grid enabled but NO physics gate tools enabled
    sat_only = frozenset({"crop", "sat_grid", "finish"})
    text_sat = prompt_mod.initial_text(None, {"kind": "image"}, intake=intake, allowed_tools=sat_only)
    assert "NO-TEXT GATE ACTIVE" not in text_sat


def test_no_text_gate_unblocks_on_valid_overpass_outage_not_bad_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _ctx(tmp_path, require_physics_before_sat_grid=True)
    artifact = _img(tmp_path / "sat_grid.png")
    monkeypatch.setattr(
        spatial.sat_grid, "build_sat_grid",
        lambda *_a, **_k: {"image_path": artifact, "cells": [], "zoom": 17, "radius_m": 2500.0},
    )

    # 1. Invalid args to overpass_intersect MUST NOT unlock no_text_gate
    bad = dispatch("overpass_intersect", {
        "anchor_lat": 51.5, "anchor_lon": -0.1, "features": ["building=warehouse"],
    }, ctx)
    assert not bad.ok
    assert detective._no_text_pending(ctx) is True
    still_blocked = dispatch("sat_grid", {"lat": 51.5, "lon": -0.1}, ctx)
    assert not still_blocked.ok and "no_text_gate" in (still_blocked.error or "")

    # 2. Valid args hitting mirror outage MUST unlock sat_grid and clear _no_text_pending
    def fail_mirrors(*_a: object, **_k: object) -> dict:
        raise IntersectError("overpass mirrors failed: 502")

    monkeypatch.setattr(spatial.overpass_intersect, "query_spatial_intersection", fail_mirrors)
    outage = dispatch("overpass_intersect", {
        "anchor_lat": 51.5, "anchor_lon": -0.1,
        "features": ["building=warehouse", "landuse=industrial"],
    }, ctx)
    assert not outage.ok
    assert detective._no_text_pending(ctx) is False
    unblocked = dispatch("sat_grid", {"lat": 51.5, "lon": -0.1}, ctx)
    assert unblocked.ok


def test_no_text_gate_unblocks_on_zero_hit_overpass_ring_nominatim_and_restricted_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _img(tmp_path / "sat_grid.png")
    monkeypatch.setattr(
        spatial.sat_grid, "build_sat_grid",
        lambda *_a, **_k: {"image_path": artifact, "cells": [], "zoom": 17, "radius_m": 2500.0},
    )

    # Zero-hit valid overpass_ring unlocks sat_grid and clears _no_text_pending
    ctx_ring = _ctx(tmp_path / "r1", require_physics_before_sat_grid=True)
    monkeypatch.setattr(geo_tools.overpass, "fetch_candidates", lambda *_a, **_k: [])
    ring_res = dispatch("overpass_ring", {
        "lat": 51.5, "lon": -0.1, "min_km": 1.0, "max_km": 5.0,
        "query_tags": ["building=warehouse"],
    }, ctx_ring)
    assert not ring_res.ok
    assert detective._no_text_pending(ctx_ring) is False
    assert dispatch("sat_grid", {"lat": 51.5, "lon": -0.1}, ctx_ring).ok

    # Successful nominatim clears _no_text_pending too (matches run_sat_grid)
    ctx_nom = _ctx(tmp_path / "r2", require_physics_before_sat_grid=True)
    ctx_nom.executed_actions.add("nominatim")
    assert detective._no_text_pending(ctx_nom) is False

    # Restricted allowed_tools without any physics gate tool must not deadlock sat_grid
    ctx_sat = _ctx(
        tmp_path / "r3",
        require_physics_before_sat_grid=True,
        allowed_tools=frozenset({"sat_grid", "finish"}),
    )
    assert detective._no_text_pending(ctx_sat) is False
    assert dispatch("sat_grid", {"lat": 51.5, "lon": -0.1}, ctx_sat).ok


def test_board_state_reports_staged_views_count_when_provided(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path)
    ctx.board.add_candidate("p01", "GeoCLIP prior", 51.5, -0.1, probability_share=0.05)
    ctx.board.add_candidate("p02", "Local ref", 51.6, -0.2, probability_share=1.0)
    v1 = _img(tmp_path / "v1.jpg")
    v2 = _img(tmp_path / "v2.jpg")
    ctx.candidate_views["p02"] = [str(v1), str(v2), str(tmp_path / "missing.jpg")]

    # Backward-compatible 1-arg call omits staged_views
    plain = prompt_mod.board_state(ctx.board)
    assert all("staged_views" not in row for row in plain["active"])

    # With candidate_views, existing staged view counts are exposed
    with_views = prompt_mod.board_state(ctx.board, candidate_views=ctx.candidate_views)
    by_id = {row["id"]: row for row in with_views["active"]}
    assert by_id["p01"]["staged_views"] == 0
    assert by_id["p02"]["staged_views"] == 2

    # _messages wires allowed_tools on Turn 0 and candidate_views on Turn 1+
    media = prepare_media(str(ctx.query_image), tmp_path)
    msgs0, _ = detective._messages(
        media, None, ctx.board, 0, 5, [], None, [],
        intake={"ocr_empty": True},
        allowed_tools=frozenset({"crop", "nominatim", "match", "finish"}),
        candidate_views=ctx.candidate_views,
    )
    assert "reverse" not in msgs0[1]["content"].lower()
    msgs1, _ = detective._messages(
        media, None, ctx.board, 1, 4, [], None, [],
        candidate_views=ctx.candidate_views,
    )
    state_json = json.loads(msgs1[1]["content"].split("Current state JSON:\n", 1)[1].split("\nReply with", 1)[0])
    rows1 = {row["id"]: row for row in state_json["board"]["active"]}
    assert rows1["p01"]["staged_views"] == 0
    assert rows1["p02"]["staged_views"] == 2


def test_verify_respects_allowed_tools_priority_and_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. allowed_tools without match/street/offstreet must block auto-verify calls
    ctx_no_match = _ctx(tmp_path / "v1", allowed_tools=frozenset({"crop", "finish"}))
    ctx_no_match.board.add_candidate("p01", "Local ref", 51.5, -0.1, probability_share=1.0)
    v1 = _img(tmp_path / "v1" / "ref.jpg")
    ctx_no_match.candidate_views["p01"] = [str(v1)]

    def forbidden(*_a: object, **_k: object) -> ToolResult:
        raise AssertionError("disabled tool must not be called by auto-verify")

    monkeypatch.setattr(verify_mod, "run_match", forbidden)
    monkeypatch.setattr(verify_mod, "run_street", forbidden)
    monkeypatch.setattr(verify_mod, "run_offstreet", forbidden)
    assert verify_mod.verify_unmatched_or_top_pin(ctx_no_match.board, [], ctx_no_match) is False

    # 2. Priority order: strong visual (prob=1.0) -> multi-view weak within the 2-cand cap
    ctx_prio = _ctx(tmp_path / "v2")
    for idx, (cid, prob, nviews) in enumerate([
        ("p01", 0.05, 1),
        ("p02", 0.05, 1),
        ("p03", 1.0, 1),
        ("p04", 0.05, 3),
        ("p05", 0.05, 1),
    ]):
        ctx_prio.board.add_candidate(cid, f"cand {cid}", 51.0 + idx * 0.1, -0.1, probability_share=prob)
        ctx_prio.candidate_views[cid] = [
            str(_img(tmp_path / "v2" / f"{cid}_{k}.jpg")) for k in range(nviews)
        ]
    called: list[str] = []

    def fake_match(args: dict, _ctx: ToolContext) -> ToolResult:
        cid = str(args["candidate_id"])
        called.append(cid)
        return ToolResult("match", False, {"candidate_id": cid, "decision": "ABSTAIN", "inliers": 3, "ranking": []})

    monkeypatch.setattr(verify_mod, "run_match", fake_match)
    monkeypatch.setattr(verify_mod, "run_street", lambda *_a, **_k: ToolResult("street", False, {}))
    trace: list[dict] = []
    assert verify_mod.verify_unmatched_or_top_pin(ctx_prio.board, trace, ctx_prio) is True
    assert called == ["p03", "p04"]

    # 3. Expired deadline stops verification immediately without running match/street
    ctx_exp = _ctx(tmp_path / "v3")
    ctx_exp.board.add_candidate("p01", "Local ref", 51.5, -0.1, probability_share=1.0)
    ctx_exp.candidate_views["p01"] = [str(_img(tmp_path / "v3" / "ref.jpg"))]
    monkeypatch.setattr(verify_mod, "run_match", forbidden)
    monkeypatch.setattr(verify_mod, "run_street", forbidden)
    with bind_deadline(time.monotonic() - 1.0):
        assert verify_mod.verify_unmatched_or_top_pin(ctx_exp.board, [], ctx_exp) is False


def test_street_and_offstreet_resolve_omitted_coords_from_candidate_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geo_rails import _detective_tools_offstreet as off_mod
    from geo_rails import _detective_tools_visual as vis_mod

    ctx = _ctx(tmp_path / "coords")
    ctx.board.add_candidate("h01", "Flagstaff Motel", 35.1959, -111.6290, probability_share=0.7)
    seen: list[tuple[str, float, float]] = []

    monkeypatch.setattr(
        vis_mod, "fetch_street_with_fallback",
        lambda args, _fn: (seen.append(("street", args.lat, args.lon)), ([], args.radius_m))[1],
    )
    res_s = vis_mod.run_street({"candidate_id": "h01"}, ctx)
    assert res_s.ok is False and seen[-1] == ("street", 35.1959, -111.6290)

    monkeypatch.setattr(
        off_mod.offstreet, "fetch_offstreet_views",
        lambda lat, lon, *_a, **_k: (seen.append(("offstreet", lat, lon)), {"views": [], "errors": {}})[1],
    )
    res_o = off_mod.run_offstreet({"candidate_id": "h01", "sources": ["commons"]}, ctx)
    assert res_o.ok is False and seen[-1] == ("offstreet", 35.1959, -111.6290)

    with pytest.raises(TypeError, match="lat must be numeric"):
        vis_mod.run_street({"candidate_id": "missing_id"}, ctx)
