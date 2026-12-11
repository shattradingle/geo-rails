"""Evidence provenance tags on the board rows handed to the detective model."""

from __future__ import annotations

from pathlib import Path

import pytest

from geo_rails import _detective_prompt as prompt_mod
from geo_rails import _prompt_provenance as provenance
from geo_rails.board import Board


def _board(tmp_path: Path) -> Board:
    board = Board(tmp_path / "board_prov.json")
    board.add_candidate("h01", "wall guess", 51.5, -0.1)
    board.record_evidence("h01", "agent", 1.0, "vlm.png", "bare vlm guess")
    board.add_candidate("h02", "street hit", 51.51, -0.1)
    board.record_evidence("h02", "match_inliers", 40.0, "a.png", "match decision strong")
    return board


@pytest.mark.parametrize("evidence,expected", [
    ([{"note": "nominatim: Princelet Street", "source": "nominatim"}], True),
    ([{"note": "spot_snap locked"}], True),
    ([{"note": "turn0 plonk prior"}], True),
    ([{"note": "sat_scan matched warehouse"}], True),
    ([{"note": "street_walk 40m"}], True),
    ([{"note": "pose solved"}], True),
    ([{"note": "the model proposed this pin"}], False),
    ([{"note": "bare vlm guess"}], False),
    ([], False),
    (["plain string evidence"], False),
])
def test_row_grounded_detects_retrieved_tools(evidence, expected) -> None:
    assert provenance.row_grounded(evidence) is expected


def test_evidence_text_reads_dicts_and_strings() -> None:
    text = provenance.evidence_text([{"note": "Nomi", "covers": "X"}, "turn0 plonk"])
    assert text == "nomi x turn0 plonk"


def test_candidate_row_keeps_the_existing_keys(tmp_path: Path) -> None:
    board = _board(tmp_path)
    row = provenance.candidate_row(board.candidates["h02"])
    assert set(row) == {"id", "label", "lat", "lon", "inliers", "vpr_sim", "status",
                        "grounded"}
    assert row["id"] == "h02" and row["grounded"] is True
    assert isinstance(row["lat"], float)


@pytest.mark.parametrize("rows,expected", [
    ([], False),
    ([{"id": "h01", "grounded": True}], False),
    ([{"id": "h01", "grounded": False}, {"id": "h02", "grounded": True}], True),
    ([{"id": "h01"}], True),  # a row with no flag is uncertified, not grounded
])
def test_ungrounded_top_flag(rows, expected) -> None:
    assert provenance.ungrounded_top(rows) is expected


def test_board_state_tags_rows_and_flags_the_top_guess(tmp_path: Path) -> None:
    board = Board(tmp_path / "board_state.json")
    board.add_candidate("h01", "tops the board", 51.5, -0.1, probability_share=0.9)
    board.record_evidence("h01", "agent", 1.0, "vlm.png", "bare vlm guess")
    board.add_candidate("h02", "nothing yet", 51.6, -0.2)
    state = prompt_mod.board_state(board)
    assert set(state) == {"active", "excluded", "ungrounded_top"}
    assert [row["id"] for row in state["active"]] == ["h01", "h02"]
    assert [row["grounded"] for row in state["active"]] == [False, False]
    assert state["ungrounded_top"] is True


def test_board_state_clears_the_flag_once_the_top_row_is_grounded(tmp_path: Path) -> None:
    board = _board(tmp_path)
    state = prompt_mod.board_state(board)
    assert state["active"][0]["id"] == "h02"
    assert state["active"][0]["grounded"] is True
    assert state["ungrounded_top"] is False


def test_turn_text_adds_the_provenance_hint_only_when_needed(tmp_path: Path) -> None:
    guess = Board(tmp_path / "b_guess.json")
    guess.add_candidate("h01", "wall guess", 51.5, -0.1)
    guess.record_evidence("h01", "agent", 1.0, "vlm.png", "bare vlm guess")
    text = prompt_mod.turn_text(guess, 1, 10, [], None)
    assert provenance.UNGROUNDED_HINT in text
    assert "verify before finish" in text

    grounded = _board(tmp_path)
    clean = prompt_mod.turn_text(grounded, 1, 10, [], None)
    assert provenance.UNGROUNDED_HINT not in clean


def test_prompt_rules_mention_the_provenance_gate() -> None:
    assert "grounded:false" in prompt_mod.SYSTEM_PROMPT
    assert "before any finish leans on it" in prompt_mod.SYSTEM_PROMPT
