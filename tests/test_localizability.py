"""PLONK localizability fast exit: does a signal-free frame deserve fewer turns?"""

from __future__ import annotations

from typing import Any

import pytest

from geo_rails import detective
from geo_rails._detective_tools import ToolResult
from geo_rails._localizability import (
    SOFT_MAX_TURNS,
    assess_localizability,
    lift_turn_cap,
    soft_turn_cap,
)
from geo_rails.board import Board

# Real noise shape: a plate/pet/screenshot spreads the prior over three continents.
FOOD_PLATE = ((40.71, -74.01, 0.031), (35.68, 139.69, 0.028), (48.85, 2.35, 0.019))
BALTIC_CLUSTER = ((54.60, 25.20, 0.021), (54.90, 25.40, 0.018), (55.10, 25.10, 0.014))


def _intake(
    ocr: tuple[str, ...] = (),
    reverse: tuple[str, ...] = (),
    hotspots: tuple[tuple[float, float, float], ...] = (),
) -> dict[str, Any]:
    return {
        "ocr": {"ok": True, "lines": [{"text": line} for line in ocr]},
        "reverse": {"ok": bool(reverse), "hits": [{"title": hit} for hit in reverse]},
        "plonk": {
            "ok": True,
            "hotspots": [
                {"lat": lat, "lon": lon, "probability": probability}
                for lat, lon, probability in hotspots
            ],
        },
    }


def test_food_plate_is_low_localizability() -> None:
    block = assess_localizability(_intake(hotspots=FOOD_PLATE))
    assert block["low_localizability"] is True
    assert block["soft_max_turns"] == SOFT_MAX_TURNS == 6
    assert "flat plonk prior" in block["reason"]


def test_anchored_street_shot_is_not_low_localizability() -> None:
    texted = assess_localizability(_intake(ocr=("PRINCELET ST",), hotspots=FOOD_PLATE))
    assert texted == {
        "low_localizability": False,
        "soft_max_turns": None,
        "reason": "ocr text present (1 lines)",
    }
    reversed_shot = assess_localizability(_intake(reverse=("spitalfields",)))
    assert reversed_shot["low_localizability"] is False
    assert "reverse hits present" in reversed_shot["reason"]


def test_a_peaked_or_clustered_prior_is_still_workable() -> None:
    peaked = assess_localizability(_intake(hotspots=((54.6, 25.2, 0.21),)))
    assert peaked["low_localizability"] is False
    assert "peaked" in peaked["reason"]
    clustered = assess_localizability(_intake(hotspots=BALTIC_CLUSTER))
    assert clustered["low_localizability"] is False
    assert "cluster within" in clustered["reason"]


@pytest.mark.parametrize(
    "intake",
    [
        {},
        {"ocr": {"lines": None}, "reverse": None, "plonk": None},
        {"plonk": {"ok": False, "error": "worker down"}},
        {"plonk": {"hotspots": ["not-a-row", {"lat": "x", "lon": 2.0}]}},
        {"plonk": {"hotspots": [{"lat": 54.6, "lon": 25.2, "probability": 0.01}]}},
    ],
)
def test_missing_or_malformed_rails_never_shorten_a_run(intake: dict[str, Any]) -> None:
    block = assess_localizability(intake)
    assert block["low_localizability"] is False
    assert block["soft_max_turns"] is None


def test_soft_cap_only_ever_shortens() -> None:
    low = {"localizability": {"low_localizability": True, "soft_max_turns": 6}}
    assert soft_turn_cap(15, low) == 6
    assert soft_turn_cap(4, low) == 4
    assert soft_turn_cap(15, None) == 15
    assert soft_turn_cap(15, {"localizability": {"low_localizability": True,
                                                 "soft_max_turns": True}}) == 15
    assert soft_turn_cap(15, {"localizability": {"low_localizability": False}}) == 15


def test_cap_lifts_on_a_real_anchor_only() -> None:
    class _Act:
        def __init__(self, action: str) -> None:
            self.action = action

    score_only = lift_turn_cap(6, 15, [_Act("plonk")], [{"hotspots": [{"lat": 1, "lon": 2}]}])
    assert score_only == 6
    weak_match = lift_turn_cap(6, 15, [_Act("match")], [{"inliers": 5}])
    assert weak_match == 6
    empty_ocr = lift_turn_cap(6, 15, [_Act("ocr")], [{"lines": []}])
    assert empty_ocr == 6
    assert lift_turn_cap(6, 15, [_Act("match")], [{"inliers": 6}]) == 15
    assert lift_turn_cap(6, 15, [_Act("nominatim")], [{"candidates": [{"lat": 1}]}]) == 15
    assert lift_turn_cap(6, 15, [_Act("ocr")], [{"lines": [{"text": "A1"}]}]) == 15
    assert lift_turn_cap(6, 15, [_Act("reverse")], [{"results": [{"title": "x"}]}]) == 15
    assert lift_turn_cap(6, 15, [_Act("ocr")], []) == 6


def _run(
    tmp_path, monkeypatch, intake: dict[str, Any], max_steps: int, anchor_at: int | None = None,
) -> list[int]:
    board = Board(tmp_path / "board.json")
    calls: list[int] = []

    def fake_turn(*_args: Any, **_kwargs: Any) -> tuple[list, list, list]:
        calls.append(len(calls))
        if anchor_at is not None and len(calls) == anchor_at:
            hit = {"candidates": [{"lat": 51.52, "lon": -0.071}]}
            return ([detective.Action("street sign", "nominatim", {})],
                    [ToolResult("nominatim", True, hit)], [dict(hit)])
        payload = {"ok": True}
        return ([detective.Action("look", "crop", {})],
                [ToolResult("crop", True, payload)], [dict(payload)])

    monkeypatch.setattr(detective, "_run_turn", fake_turn)
    trace, error, escalated = detective._run_loop(
        None, None, None, board, None, max_steps, intake, None, 6)
    assert error == "" and escalated is False
    assert len(trace) == len(calls)
    return calls


def test_loop_stops_at_the_soft_cap_on_a_noise_frame(tmp_path, monkeypatch) -> None:
    calls = _run(tmp_path, monkeypatch, {"localizability": {
        "low_localizability": True, "soft_max_turns": 6}}, max_steps=15)
    assert calls == [0, 1, 2, 3, 4, 5]


def test_loop_lifts_back_to_full_budget_once_an_anchor_appears(tmp_path, monkeypatch) -> None:
    calls = _run(tmp_path, monkeypatch, {"localizability": {
        "low_localizability": True, "soft_max_turns": 6}}, max_steps=15, anchor_at=3)
    assert len(calls) == 15


def test_loop_keeps_the_full_budget_without_the_gate(tmp_path, monkeypatch) -> None:
    calls = _run(tmp_path, monkeypatch, {"localizability": {
        "low_localizability": False, "soft_max_turns": None}}, max_steps=9)
    assert len(calls) == 9
