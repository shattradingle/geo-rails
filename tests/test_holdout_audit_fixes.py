"""Regression tests for holdout/fresh eval audit fixes (ranking, contradiction, rival control)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from geo_rails import _detective_gate, _detective_verify, cli, loop, solver
from geo_rails._detective_gate import (
    CONFIRMED,
    RING,
    _has_positive_match,
    enforce_proof_gate,
)
from geo_rails._detective_tools_base import ToolContext, ToolResult
from geo_rails.board import Board


def _img(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), (80, 120, 160)).save(path)
    return path


def _nominatim_entry(cid: str, lat: float, lon: float, name: str = "Target Place") -> dict:
    return {
        "action": "nominatim",
        "ok": True,
        "args": {"query": name},
        "result": {
            "candidates": [
                {"candidate_id": cid, "lat": lat, "lon": lon, "display_name": name}
            ],
        },
    }


def _match_entry(
    cid: str, lat: float, lon: float, decision: str, inliers: int,
    *, ok: bool | None = None, vpr_sim: float = 0.85, same_copy: bool = False,
) -> dict:
    is_ok = (decision != "ABSTAIN" and not same_copy) if ok is None else ok
    return {
        "action": "match",
        "ok": is_ok,
        "args": {"candidate_id": cid},
        "result": {
            "candidate_id": cid,
            "view_lat": lat,
            "view_lon": lon,
            "decision": decision,
            "inliers": inliers,
            "vpr_sim": vpr_sim,
            "artifact_image": f"/tmp/{cid}_{decision}.jpg",
            "same_image_match": same_copy,
            "ranking": [{"dinov2_sim": vpr_sim}],
        },
    }


def test_abstain_only_prior_with_high_vpr_cannot_outrank_better_prior_or_anchor(
    tmp_path: Path,
) -> None:
    """Reproduces fresh_v1 f047: rejected ABSTAIN prior (vpr=0.557) beat 243m GeoCLIP prior."""
    board = Board(tmp_path / "board.json")
    board.add_candidate("p01", "geoclip hotspot", 9.9349, -84.0804, probability_share=0.70)
    board.record_evidence("p01", "agent", 1.0, "turn0 geoclip prior", "turn0 geoclip prior")

    board.add_candidate("p12", "Local visual prior", 6.9255, 79.8653, probability_share=1.0)
    board.record_evidence("p12", "agent", 1.0, "turn0 local visual prior", "turn0 local visual prior")
    board.record_evidence("p12", "match_inliers", 9.0, "ref.jpg", "match decision ABSTAIN")
    board.record_evidence("p12", "match_vpr_similarity", 0.557, "ref.jpg", "semantic similarity")

    assert _has_positive_match(board.candidates["p12"]) is False
    gate = enforce_proof_gate(board, [], None, RING)
    assert gate["candidate_id"] == "p01"


def test_abstain_only_with_25_texture_inliers_and_same_copy_never_rank_positive(
    tmp_path: Path,
) -> None:
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "Mapped Plaza", 49.3908, 8.6641, probability_share=0.5)
    board.record_evidence("h01", "agent", 1.0, "nominatim:Mapped Plaza", "nominatim:Mapped Plaza")

    board.add_candidate("p13", "street probe", 49.5000, 8.9000, probability_share=0.9)
    board.record_evidence("p13", "match_inliers", 25.0, "tex.jpg", "match decision ABSTAIN")
    board.record_evidence("p13", "match_vpr_similarity", 0.60, "tex.jpg", "semantic similarity")

    board.add_candidate("h02", "Copied Photo", 48.0000, 7.0000, probability_share=0.9)
    board.record_evidence("h02", "same_image_copy", 900.0, "dup.jpg", "spot_snap same_image_copy")
    board.record_evidence("h02", "match_vpr_similarity", 0.99, "dup.jpg", "semantic similarity")

    assert _has_positive_match(board.candidates["p13"]) is False
    assert _has_positive_match(board.candidates["h02"]) is False
    gate = enforce_proof_gate(board, [], None, RING)
    assert gate["candidate_id"] == "h01"


def test_earlier_abstain_angle_resolved_by_later_bound_lock_confirms(
    tmp_path: Path,
) -> None:
    """Wrong-heading ABSTAIN followed by street_walk/spot_snap LOCK must not poison ledger."""
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "Prilly-Malley", 46.5267, 6.6028, probability_share=0.7)
    board.add_candidate("h02", "Rival station", 46.6000, 6.7000, probability_share=0.3)
    trace = [
        _nominatim_entry("h01", 46.5267, 6.6028, "Prilly-Malley"),
        _match_entry("h01", 46.5262, 6.6031, "ABSTAIN", 6, ok=False, vpr_sim=0.25),
        _match_entry("h01", 46.5266, 6.6029, "LOCK", 48, ok=True, vpr_sim=0.84),
        _match_entry("h02", 46.6000, 6.7000, "ABSTAIN", 3, ok=False, vpr_sim=0.14),
    ]
    gate = enforce_proof_gate(board, trace, "h01", CONFIRMED)
    assert gate["tier"] == CONFIRMED
    assert gate["downgraded"] is False
    assert "active_contradiction" not in gate["evidence_ledger"]["blockers"]


def test_unverified_candidate_abstain_still_records_active_contradiction(
    tmp_path: Path,
) -> None:
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "Unconfirmed spot", 46.5267, 6.6028, probability_share=0.7)
    trace = [
        _nominatim_entry("h01", 46.5267, 6.6028, "Unconfirmed spot"),
        _match_entry("h01", 46.5262, 6.6031, "ABSTAIN", 6, ok=False, vpr_sim=0.25),
    ]
    gate = enforce_proof_gate(board, trace, "h01", CONFIRMED)
    assert gate["tier"] == RING
    assert "active_contradiction" in gate["evidence_ledger"]["blockers"]


def test_verify_runs_bounded_rival_check_when_sole_blocker_and_confirms(
    tmp_path: Path, monkeypatch,
) -> None:
    query = _img(tmp_path / "q.png")
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "Garden Court", -33.9328, 18.4468, probability_share=0.6)
    board.add_candidate("h02", "Victoria Junction", -33.9129, 18.4173, probability_share=0.4)
    ctx = ToolContext(query, tmp_path, board)
    trace = [
        _nominatim_entry("h01", -33.9328, 18.4468, "Garden Court"),
        _match_entry("h01", -33.9328, 18.4468, "LOCK", 64, ok=True, vpr_sim=0.88),
    ]

    # Before rival control, rival_control_missing is the sole blocker.
    pre = enforce_proof_gate(board, trace, "h01", CONFIRMED)
    assert pre["tier"] == RING
    assert pre["evidence_ledger"]["blockers"] == ["rival_control_missing"]

    calls: list[tuple[str, str]] = []

    def fake_street(args: dict, _ctx: ToolContext) -> ToolResult:
        calls.append(("street", args["candidate_id"]))
        return ToolResult("street", True, {"candidate_id": args["candidate_id"], "count": 4})

    def fake_match(args: dict, _ctx: ToolContext) -> ToolResult:
        cid = args["candidate_id"]
        calls.append(("match", cid))
        return ToolResult(
            "match", False,
            {
                "candidate_id": cid, "view_lat": -33.9129, "view_lon": 18.4173,
                "decision": "ABSTAIN", "inliers": 4, "vpr_sim": 0.15,
                "ranking": [{"dinov2_sim": 0.15}], "same_image_match": False,
            },
        )

    monkeypatch.setattr(_detective_verify, "run_street", fake_street)
    monkeypatch.setattr(_detective_verify, "run_match", fake_match)

    assert _detective_verify.verify_unmatched_or_top_pin(board, trace, ctx) is True
    assert calls == [("street", "h02"), ("match", "h02")]

    post = enforce_proof_gate(board, trace, "h01", CONFIRMED)
    assert post["tier"] == CONFIRMED
    assert post["downgraded"] is False
    assert post["evidence_ledger"]["rival_control_ok"] is True


def test_verify_skips_rival_check_for_single_lineage_lock(
    tmp_path: Path, monkeypatch,
) -> None:
    """Single-lineage locks (e.g. f025) must NOT trigger rival-control fetches."""
    query = _img(tmp_path / "q.png")
    board = Board(tmp_path / "board.json")
    board.add_candidate("p05", "Local prior", 50.1326, 8.7155, probability_share=0.6)
    board.add_candidate("p01", "Other prior", 51.0000, 9.0000, probability_share=0.4)
    ctx = ToolContext(query, tmp_path, board)
    trace = [
        _match_entry("p05", 50.1326, 8.7155, "STRONG", 53, ok=True, vpr_sim=0.72),
    ]
    calls: list[str] = []
    monkeypatch.setattr(
        _detective_verify, "run_street",
        lambda *_a, **_k: (calls.append("street"), ToolResult("street", False, {}))[1],
    )
    assert _detective_verify.verify_unmatched_or_top_pin(board, trace, ctx) is False
    assert calls == []


def test_verify_rival_check_catches_competing_visual_lock(
    tmp_path: Path, monkeypatch,
) -> None:
    query = _img(tmp_path / "q.png")
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "Generic Bridge A", 51.5000, -0.1000, probability_share=0.6)
    board.add_candidate("h02", "Generic Bridge B", 51.6000, -0.2000, probability_share=0.4)
    ctx = ToolContext(query, tmp_path, board)
    trace = [
        _nominatim_entry("h01", 51.5000, -0.1000, "Generic Bridge A"),
        _match_entry("h01", 51.5000, -0.1000, "LOCK", 35, ok=True, vpr_sim=0.80),
    ]
    monkeypatch.setattr(
        _detective_verify, "run_street",
        lambda args, _c: ToolResult("street", True, {"candidate_id": args["candidate_id"], "count": 4}),
    )
    monkeypatch.setattr(
        _detective_verify, "run_match",
        lambda args, _c: ToolResult(
            "match", True,
            {
                "candidate_id": args["candidate_id"], "view_lat": 51.6000, "view_lon": -0.2000,
                "decision": "LOCK", "inliers": 32, "vpr_sim": 0.79,
                "ranking": [{"dinov2_sim": 0.79}], "same_image_match": False,
            },
        ),
    )
    assert _detective_verify.verify_unmatched_or_top_pin(board, trace, ctx) is True
    post = enforce_proof_gate(board, trace, "h01", CONFIRMED)
    assert post["tier"] == RING
    assert "competing_visual_lock" in post["evidence_ledger"]["blockers"]


def test_legacy_loop_and_solver_imports_and_cli_help_remain_intact() -> None:
    assert callable(loop.run_loop)
    assert callable(solver.solve_media)
    assert "legacy v1" in (loop.__doc__ or "").lower()
    assert "legacy v2" in (solver.__doc__ or "").lower()
    help_text = cli.build_parser().format_help()
    assert "investigate" in help_text
    assert "legacy v1" in help_text
    assert "legacy v2" in help_text
    assert _detective_gate._has_abstain_only_match is not None
