"""Red-first regression test: auto-verify tries Commons fallback on Nominatim anchors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from geo_rails import _detective_verify as verify
from geo_rails._detective_tools_base import ToolContext, ToolResult
from geo_rails.board import Board


def test_auto_verify_runs_commons_fallback_on_nominatim_anchor_when_street_misses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    query = tmp_path / "q.jpg"
    query.write_bytes(b"\xff\xd8\xff\xd9")
    board = Board(tmp_path / "board.json", reset=True)
    board.add_candidate("h01", "Western Hills Motel, Flagstaff, AZ", 35.1959, -111.6290, 0.8)
    board.record_evidence("h01", "agent", 1.0, "nominatim:Western Hills Motel, Arizona", "nominatim:Western Hills Motel, Arizona")
    ctx = ToolContext(query, tmp_path / "out", board)

    called: list[tuple[str, str]] = []
    monkeypatch.setattr(
        verify, "run_street",
        lambda a, _c: (called.append(("street", a["candidate_id"])), ToolResult("street", False, {"count": 0}))[1],
    )
    monkeypatch.setattr(
        verify, "run_offstreet",
        lambda a, _c: (called.append(("offstreet", a["candidate_id"])), ToolResult("offstreet", True, {"count": 2}))[1],
    )
    monkeypatch.setattr(
        verify, "run_match",
        lambda a, _c: (
            called.append(("match", a["candidate_id"])),
            ToolResult("match", True, {"candidate_id": a["candidate_id"], "decision": "LOCK", "inliers": 42}),
        )[1],
    )

    trace: list[dict[str, Any]] = []
    changed = verify.verify_unmatched_or_top_pin(board, trace, ctx)
    assert changed is True
    assert called == [("street", "h01"), ("offstreet", "h01"), ("match", "h01")]


def test_auto_verify_does_not_run_commons_fallback_on_unanchored_prior(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    query = tmp_path / "q.jpg"
    query.write_bytes(b"\xff\xd8\xff\xd9")
    board = Board(tmp_path / "board.json", reset=True)
    board.add_candidate("p01", "geoclip hotspot", 35.19, -111.63, 0.4)
    board.record_evidence("p01", "agent", 0.4, "turn0 geoclip", "turn0 geoclip prior")
    ctx = ToolContext(query, tmp_path / "out", board)

    called: list[str] = []
    monkeypatch.setattr(
        verify, "run_street",
        lambda a, _c: (called.append("street"), ToolResult("street", False, {"count": 0}))[1],
    )
    monkeypatch.setattr(
        verify, "run_offstreet",
        lambda a, _c: pytest.fail("offstreet should not run on unanchored p01 priors"),
    )
    trace: list[dict[str, Any]] = []
    verify.verify_unmatched_or_top_pin(board, trace, ctx)
    assert called == ["street"]
