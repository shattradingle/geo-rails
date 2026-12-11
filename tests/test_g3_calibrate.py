"""Margin-gated G3: the calibration gates and the sweep tallies that judge them."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from geo_rails import _g3_calibrate, _g3_sweep
from geo_rails._detective_gate import _pick
from geo_rails.board import Board

RIGA = (56.9496, 24.1052)
BERLIN = (52.5200, 13.4050)  # ~840 km from Riga: far enough for a global prior
NEAR = (54.7000, 25.3000)  # ~13 km from the Vilnius anchor below
VILNIUS = (54.6000, 25.2000)


def _board(tmp_path: Path, pins: list[tuple[str, tuple[float, float], dict]]) -> Board:
    board = Board(tmp_path / "board.json")
    for cand_id, (lat, lon), kwargs in pins:
        board.add_candidate(cand_id, cand_id, lat, lon, **kwargs)
    return board


def _pair(tmp_path: Path, first, second) -> tuple:
    board = _board(tmp_path, [("h1", first, {}), ("h2", second, {})])
    return board.candidates["h1"], board.candidates["h2"]


def test_override_allowed_for_far_unproven_pins_with_real_margin(tmp_path: Path) -> None:
    top, alt = _pair(tmp_path, RIGA, BERLIN)
    assert _g3_calibrate.allow_g3_override(top, alt, {"h1": 0.20, "h2": 0.35})


def test_calibrated_defaults_are_the_swept_winners() -> None:
    assert _g3_calibrate.DEFAULT_PRIORS_ONLY is True
    assert _g3_calibrate.DEFAULT_MIN_MARGIN == 0.10
    assert _g3_calibrate.DEFAULT_MIN_SEP_KM == 0.0


def test_calibrated_margin_bracket_at_a_real_distance(tmp_path: Path) -> None:
    top, alt = _pair(tmp_path, VILNIUS, NEAR)  # 13 km: only the margin can refuse
    assert not _g3_calibrate.allow_g3_override(top, alt, {"h1": 0.30, "h2": 0.39})
    assert _g3_calibrate.allow_g3_override(top, alt, {"h1": 0.30, "h2": 0.41})


def test_override_refused_when_margin_is_noise(tmp_path: Path) -> None:
    top, alt = _pair(tmp_path, RIGA, BERLIN)
    assert not _g3_calibrate.allow_g3_override(top, alt, {"h1": 0.30, "h2": 0.31})
    assert _g3_calibrate.allow_g3_override(
        top, alt, {"h1": 0.30, "h2": 0.31}, min_margin=0.01)


def test_separation_gate_survives_only_when_asked_for(tmp_path: Path) -> None:
    top, alt = _pair(tmp_path, VILNIUS, NEAR)
    assert not _g3_calibrate.allow_g3_override(
        top, alt, {"h1": 0.1, "h2": 0.9}, min_sep_km=500.0)
    assert _g3_calibrate.allow_g3_override(top, alt, {"h1": 0.1, "h2": 0.9})


def test_priors_only_never_lets_g3_outrank_a_visual_match(tmp_path: Path) -> None:
    board = _board(tmp_path, [("h1", RIGA, {}), ("h2", BERLIN, {"vpr_sim": 0.8})])
    top, alt = board.candidates["h1"], board.candidates["h2"]
    assert not _g3_calibrate.allow_g3_override(top, alt, {"h1": 0.1, "h2": 0.9})
    assert _g3_calibrate.allow_g3_override(
        top, alt, {"h1": 0.1, "h2": 0.9}, priors_only=False)


def test_override_needs_a_score_for_both_pins(tmp_path: Path) -> None:
    top, alt = _pair(tmp_path, RIGA, BERLIN)
    assert not _g3_calibrate.allow_g3_override(top, alt, {"h1": 0.1})
    assert not _g3_calibrate.allow_g3_override(top, alt, {"h1": 0.1, "h2": math.nan})
    assert not _g3_calibrate.allow_g3_override(top, alt, {"h1": True, "h2": 0.9})


def test_override_refuses_the_same_pin(tmp_path: Path) -> None:
    top, _alt = _pair(tmp_path, RIGA, BERLIN)
    assert not _g3_calibrate.allow_g3_override(top, top, {"h1": 0.1, "h2": 0.9})


@pytest.mark.parametrize("bad", [math.nan, -0.01, "0.03", None, True])
def test_override_rejects_bad_thresholds(tmp_path: Path, bad: object) -> None:
    top, alt = _pair(tmp_path, RIGA, BERLIN)
    with pytest.raises(ValueError):
        _g3_calibrate.allow_g3_override(
            top, alt, {"h1": 0.1, "h2": 0.9}, min_margin=bad)
    with pytest.raises(ValueError):
        _g3_calibrate.gated_g3_scores(
            Board(tmp_path / "b2.json"), {"h1": 0.1}, min_sep_km=bad)


def test_gated_scores_pass_through_when_the_swap_earns_it(tmp_path: Path) -> None:
    board = _board(tmp_path, [("h1", RIGA, {}), ("h2", BERLIN, {})])
    scores = {"h1": 0.10, "h2": 0.90}
    assert _pick(board, None).id == "h1"
    gated = _g3_calibrate.gated_g3_scores(board, scores)
    assert gated == scores
    assert _pick(board, None, gated).id == "h2"


def test_gated_scores_return_empty_when_the_gate_refuses(tmp_path: Path) -> None:
    close = _board(tmp_path / "a", [("h1", VILNIUS, {}), ("h2", NEAR, {})])
    assert _g3_calibrate.gated_g3_scores(
        close, {"h1": 0.1, "h2": 0.9}, min_sep_km=500.0) == {}
    proven = _board(tmp_path / "b", [("h1", RIGA, {}), ("h2", BERLIN, {"vpr_sim": 0.8})])
    assert _g3_calibrate.gated_g3_scores(proven, {"h1": 0.1, "h2": 0.9}) == {}


def test_gated_scores_return_empty_for_empty_or_malformed_input(tmp_path: Path) -> None:
    board = _board(tmp_path, [("h1", RIGA, {}), ("h2", BERLIN, {})])
    assert _g3_calibrate.gated_g3_scores(board, {}) == {}
    assert _g3_calibrate.gated_g3_scores(board, {"h1": math.nan, "h2": math.inf}) == {}
    assert _g3_calibrate.gated_g3_scores(board, {"ghost": 1.0}) == {}


def test_gated_scores_return_empty_when_the_pin_does_not_move(tmp_path: Path) -> None:
    board = _board(tmp_path, [("h1", RIGA, {}), ("h2", BERLIN, {})])
    assert _g3_calibrate.gated_g3_scores(board, {"h1": 0.9, "h2": 0.1}) == {}


def test_gated_scores_on_an_empty_board_abstain(tmp_path: Path) -> None:
    assert _g3_calibrate.gated_g3_scores(Board(tmp_path / "empty.json"), {"h1": 1.0}) == {}


def test_sweep_grid_covers_every_gate_combination() -> None:
    configs = _g3_sweep.sweep_configs()
    assert len(configs) == (
        len(_g3_sweep.PRIORS_ONLY_OPTIONS)
        * len(_g3_sweep.MARGIN_OPTIONS)
        * len(_g3_sweep.SEP_KM_OPTIONS)
    )
    assert {c.priors_only for c in configs} == set(_g3_sweep.PRIORS_ONLY_OPTIONS)


def test_tally_counts_wins_losses_and_worst_regression() -> None:
    tally = _g3_sweep.GateTally(_g3_sweep.GateConfig())
    tally.add(10_000.0, 2_000.0)  # win
    tally.add(5_000.0, 5_000.0)  # unchanged
    tally.add(1_000.0, 61_000.0)  # loss by 60 km
    tally.add(4_000.0, None)  # pin abandoned: a regression, not a wash
    assert (tally.cases, tally.wins, tally.losses, tally.changed_pins) == (4, 1, 2, 2)
    assert tally.net == -1
    assert tally.max_regression_km == pytest.approx(60.0)
    assert tally.to_dict()["net"] == -1


def test_tally_grid_scores_every_config_from_one_pass() -> None:
    configs = [_g3_sweep.GateConfig(True, 0.03, 500.0), _g3_sweep.GateConfig(False, 0.0, 0.0)]
    tallies = _g3_sweep.tally_grid([(9_000.0, 1_000.0), (1_000.0, 1_000.0)], configs)
    assert [t.wins for t in tallies] == [1, 1]
    assert all(t.cases == 2 for t in tallies)
    assert all("|" not in t.row() for t in tallies)


def test_pick_with_gate_falls_back_to_the_deterministic_pin(tmp_path: Path) -> None:
    board = _board(tmp_path, [("h1", RIGA, {}), ("h2", BERLIN, {})])
    scores = {"h1": 0.1, "h2": 0.9}
    strict = _g3_sweep.GateConfig(True, 0.03, 5_000.0)
    loose = _g3_sweep.GateConfig(False, 0.0, 0.0)
    assert _g3_sweep.pick_with_gate(board, scores, strict).id == "h1"
    assert _g3_sweep.pick_with_gate(board, scores, loose).id == "h2"


def _prior_board(tmp_path: Path, pins: list[tuple[str, tuple[float, float], dict]]) -> Board:
    return _board(tmp_path, pins)


def test_board_helper_scores_only_while_priors_hold_the_pin(tmp_path: Path) -> None:
    # Equal shares: G3 only ever splits a tie the deterministic key already sees.
    board = _board(tmp_path, [
        ("p01", RIGA, {"probability_share": 0.4}),
        ("p02", BERLIN, {"probability_share": 0.4}),
    ])
    seen: list[tuple[tuple[float, float], ...]] = []

    def fake_scorer(_image, coords, *, timeout):
        seen.append(tuple(coords))
        return [0.10, 0.90]

    scores = _g3_calibrate.g3_scores_for_board(
        board, tmp_path / "query.jpg", scorer=fake_scorer)
    assert scores == {"p01": 0.10, "p02": 0.90}
    assert seen == [(RIGA, BERLIN)]
    assert _pick(board, None, scores).id == "p02"


def test_board_helper_never_scores_a_confirmed_or_thin_board(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_scorer(_image, _coords, *, timeout):
        calls.append("scored")
        return [0.10, 0.90]

    proven = _board(tmp_path / "a", [
        ("p01", RIGA, {}), ("p02", BERLIN, {}), ("h1", VILNIUS, {"status": "confirmed"}),
    ])
    assert _g3_calibrate.g3_scores_for_board(
        proven, tmp_path / "q.jpg", scorer=fake_scorer) == {}
    thin = _board(tmp_path / "b", [("p01", RIGA, {}), ("h1", BERLIN, {})])
    assert _g3_calibrate.g3_scores_for_board(
        thin, tmp_path / "q.jpg", scorer=fake_scorer) == {}
    assert calls == []


def test_board_helper_survives_a_missing_scorer_or_bad_scores(tmp_path: Path) -> None:
    board = _board(tmp_path, [("p01", RIGA, {}), ("p02", BERLIN, {})])

    def raising_scorer(_image, _coords, *, timeout):
        raise FileNotFoundError("image missing")

    assert _g3_calibrate.g3_scores_for_board(
        board, tmp_path / "q.jpg", scorer=raising_scorer) == {}
    assert _g3_calibrate.g3_scores_for_board(
        board, tmp_path / "q.jpg", scorer=lambda *a, **k: None) == {}
    assert _g3_calibrate.g3_scores_for_board(
        board, tmp_path / "q.jpg", scorer=lambda *a, **k: [0.9]) == {}
    assert _g3_calibrate.g3_scores_for_board(
        board, tmp_path / "q.jpg",
        scorer=lambda *a, **k: [math.nan, 0.9]) == {}
