"""Regression tests for multi-lineage proof gate corroboration and portable defaults."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from geo_rails import _geoclip_assets, embed, match_lg, match_loftr, state
from geo_rails._detective_gate import CONFIRMED, RING, enforce_proof_gate
from geo_rails.board import Board


def _board_with_rival(tmp_path: Path) -> Board:
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "Rural bridge", 51.5000, -0.1000, 0.7)
    board.add_candidate("h02", "Rival bridge", 51.6000, -0.2000, 0.3)
    return board


def _lock_and_rival_trace() -> list[dict]:
    return [
        {
            "action": "match",
            "ok": True,
            "args": {"candidate_id": "h01"},
            "result": {
                "candidate_id": "h01",
                "view_lat": 51.5000,
                "view_lon": -0.1000,
                "inliers": 42,
                "decision": "LOCK",
                "vpr_sim": 0.84,
                "artifact_image": "/tmp/proof.jpg",
                "ranking": [{"dinov2_sim": 0.84}],
            },
        },
        {
            "action": "match",
            "ok": True,
            "args": {"candidate_id": "h02"},
            "result": {
                "candidate_id": "h02",
                "view_lat": 51.6000,
                "view_lon": -0.2000,
                "inliers": 2,
                "decision": "ABSTAIN",
                "vpr_sim": 0.12,
                "ranking": [{"dinov2_sim": 0.12}],
            },
        },
    ]


def test_bare_lock_without_second_lineage_still_downgrades(tmp_path: Path) -> None:
    board = _board_with_rival(tmp_path)
    gate = enforce_proof_gate(board, _lock_and_rival_trace(), "h01", CONFIRMED)
    assert gate["tier"] == RING
    assert "single_lineage_only" in gate["evidence_ledger"]["blockers"]


def test_non_ocr_lock_with_map_corroboration_confirms(tmp_path: Path) -> None:
    board = _board_with_rival(tmp_path)
    trace = [
        {
            "action": "overpass_intersect",
            "ok": True,
            "args": {},
            "result": {
                "hits": [{"lat": 51.5001, "lon": -0.1001}],
                "registered": ["h01"],
            },
        },
        *_lock_and_rival_trace(),
    ]
    gate = enforce_proof_gate(board, trace, "h01", CONFIRMED)
    assert gate["tier"] == CONFIRMED
    assert gate["downgraded"] is False
    assert set(gate["evidence_ledger"]["lineages"]) >= {"geometry", "map"}


def test_non_ocr_lock_with_physics_corroboration_confirms(tmp_path: Path) -> None:
    board = _board_with_rival(tmp_path)
    trace = [
        {
            "action": "sun",
            "ok": True,
            "args": {},
            "result": {
                "center": [51.5000, -0.1000],
                "shadow_check": {"plausible": True, "delta_deg": 4.2},
            },
        },
        *_lock_and_rival_trace(),
    ]
    gate = enforce_proof_gate(board, trace, "h01", CONFIRMED)
    assert gate["tier"] == CONFIRMED
    assert gate["downgraded"] is False
    assert set(gate["evidence_ledger"]["lineages"]) >= {"geometry", "physics"}


def test_same_image_copy_still_blocked_with_corroboration(tmp_path: Path) -> None:
    board = _board_with_rival(tmp_path)
    trace = [
        {
            "action": "sun",
            "ok": True,
            "args": {},
            "result": {
                "center": [51.5000, -0.1000],
                "shadow_check": {"plausible": True, "delta_deg": 2.0},
            },
        },
        *_lock_and_rival_trace(),
    ]
    trace[1]["result"]["same_image_match"] = True
    trace[1]["result"]["same_image_reason"] = "exact_sha256"
    gate = enforce_proof_gate(board, trace, "h01", CONFIRMED)
    assert gate["tier"] != CONFIRMED
    assert "same_image_copy_ref" in gate["evidence_ledger"]["blockers"]


def test_worker_python_resolution_and_cli_prog_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert match_lg.AIDET_PYTHON == _geoclip_assets.AIDET_PYTHON
    assert match_loftr.AIDET_PYTHON == _geoclip_assets.AIDET_PYTHON
    assert embed.AIDET_PYTHON == _geoclip_assets.AIDET_PYTHON

    custom = tmp_path / "py"
    monkeypatch.setenv("GEO_RAILS_WORKER_PYTHON", str(custom))
    assert _geoclip_assets.resolve_worker_python() == custom

    monkeypatch.setenv("GEO_RAILS_WORK_DIR", str(tmp_path / "work"))
    assert state.default_work_dir("solve") == tmp_path / "work" / "solve"

    res = subprocess.run(
        [sys.executable, "-m", "geo_rails.pin", "--help"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert res.stdout.startswith("usage: geo-rails")
