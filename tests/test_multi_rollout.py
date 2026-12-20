"""Offline tests for the Phase B multi-rollout ensemble (no network, no LLM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from geo_rails import multi_rollout, solver
from geo_rails.board import Board
from geo_rails.multi_rollout import run_multi_rollout


def _match_trace(cand: str, inliers: int = 40) -> list[dict[str, Any]]:
    return [{"action": "match", "ok": True, "args": {"candidate_id": cand},
             "result": {"inliers": inliers, "decision": "LOCK",
                        "view_lat": 51.5, "view_lon": -0.12,
                        "artifact_image": "match.png", "vpr_sim": 0.8}}]


def _writer(*, tiers: list[str] | None = None, costs: list[float] | None = None,
            inliers: list[int] | None = None, traces: list[list[dict]] | None = None,
            error_at: tuple[int, ...] = ()):
    calls: list[dict[str, Any]] = []

    def fake(image: str, out_dir: str, context: str | None = None,
             model_role: str | None = None, seed: int | None = None,
             temperature: float | None = None, **kwargs: Any) -> dict[str, Any]:
        index = len(calls)
        work = Path(out_dir)
        calls.append({"image": image, "out_dir": work, "model_role": model_role,
                      "seed": seed, "temperature": temperature, **kwargs})
        if index in error_at:
            raise RuntimeError(f"rollout {index} exploded")
        cand = f"h{index:02d}"
        board = Board(work / "board.json")
        board.add_candidate(cand, f"Site {index}", 51.5 + index * 0.01, -0.12,
                            probability_share=0.6)
        tier = (tiers or ["RING"] * 4)[index]
        trace = (traces or [[]] * 4)[index]
        if trace:
            board.record_evidence(cand, "lightglue_inliers", 40.0, "match.png",
                                  "match decision lock")
        inlier = (inliers or [10, 20, 30, 40])[index]
        cost = (costs or [0.01, 0.02, 0.03, 0.04])[index]
        return {"tier": tier,
                "final": {"candidate_id": cand, "lat": 51.5 + index * 0.01,
                          "lon": -0.12, "label": f"Site {index}"},
                "ranking": [{"inliers": inlier, "dinov2_sim": 0.7}],
                "trace": trace, "summary": f"rollout {index}",
                "est_cost_usd": cost, "prompt_tokens": 100 + index,
                "completion_tokens": 10 + index,
                "board": str(work / "board.json")}

    return fake, calls


def _judge(payload: dict[str, Any]):
    def fake(summaries, *, context=None, role=None, clues=(), **kwargs):
        assert summaries, "judge must receive rollout summaries"
        return payload
    return fake


def test_single_rollout_delegates_once_and_returns_payload(tmp_path: Path) -> None:
    fake, calls = _writer()
    payload = run_multi_rollout("x.png", out_dir=tmp_path / "one", rollouts=1,
                                investigate_fn=fake)
    assert len(calls) == 1
    assert payload["tier"] == "RING"
    assert "judge" not in payload and "rollouts" not in payload
    assert calls[0]["out_dir"] == tmp_path / "one"
    assert calls[0]["seed"] == 0


def test_four_rollouts_diversify_and_judge_selects_winner(tmp_path: Path) -> None:
    fake, calls = _writer(traces=[[], [], [],
                                  [{"action": "street", "ok": True,
                                    "args": {}, "result": {}}]])
    result = run_multi_rollout(
        "x.png", out_dir=tmp_path / "multi", rollouts=4, investigate_fn=fake,
        judge_fn=_judge({"pick": 3, "tier": "RING", "reason": "best geometry",
                         "cost_usd": 0.005, "prompt_tokens": 7,
                         "completion_tokens": 3}))
    assert [call["seed"] for call in calls] == [0, 1, 2, 3]
    assert len({call["out_dir"] for call in calls}) == 4
    assert result["winning_rollout"] == 3
    assert result["judge"]["pick"] == 3
    assert result["final"]["candidate_id"] == "h03"
    assert result["tier"] == "ABSTAIN"  # A street lookup alone cannot locate the query.
    assert len(result["rollouts"]) == 4
    assert (tmp_path / "multi" / "multi_rollout.json").is_file()
    assert (tmp_path / "multi" / "board.json").is_file()


def test_costs_and_tokens_sum_across_rollouts_and_judge(tmp_path: Path) -> None:
    fake, _calls = _writer()
    result = run_multi_rollout(
        "x.png", out_dir=tmp_path / "costs", rollouts=4, investigate_fn=fake,
        judge_fn=_judge({"pick": 0, "tier": "RING", "reason": "ok",
                         "cost_usd": 0.005, "prompt_tokens": 7,
                         "completion_tokens": 3}))
    assert result["est_cost_usd"] == pytest.approx(0.01 + 0.02 + 0.03 + 0.04 + 0.005)
    assert result["prompt_tokens"] == 100 + 101 + 102 + 103 + 7
    assert result["completion_tokens"] == 10 + 11 + 12 + 13 + 3


def test_judge_cannot_mint_confirmed_without_geometric_proof(tmp_path: Path) -> None:
    fake, _calls = _writer(tiers=["RING", "RING"])
    result = run_multi_rollout(
        "x.png", out_dir=tmp_path / "gate", rollouts=2, investigate_fn=fake,
        judge_fn=_judge({"pick": 0, "tier": "CONFIRMED", "reason": "trust me"}))
    assert result["proposed_tier"] == "CONFIRMED"
    assert result["tier"] != "CONFIRMED"
    assert result["downgraded"] is True
    assert result["final"]["candidate_id"] == "h00"


def test_proof_gate_keeps_confirmed_when_rollout_has_corroborated_lock(tmp_path: Path) -> None:
    fake, _calls = _writer(tiers=["CONFIRMED", "RING"],
                           traces=[[
                               {"action": "ocr", "ok": True, "result": {"lines": [
                                   {"text": "Oxford Street", "confidence": 0.96}]}},
                               {"action": "nominatim", "ok": True, "result": {"candidates": [
                                   {"candidate_id": "h00", "lat": 51.5, "lon": -0.12,
                                    "display_name": "Oxford Street, London"}]}},
                               *_match_trace("h00"),
                           ], []])
    result = run_multi_rollout(
        "x.png", out_dir=tmp_path / "lock", rollouts=2, investigate_fn=fake,
        judge_fn=_judge({"pick": 0, "tier": "CONFIRMED", "reason": "locked"}))
    assert result["tier"] == "CONFIRMED"
    assert result["downgraded"] is False
    assert result["proof_artifact"] == "match.png"
    assert result["trace"][-1]["action"] == "match"


def test_partial_rollout_failure_is_recorded_not_fatal(tmp_path: Path) -> None:
    fake, _calls = _writer(error_at=(1,))
    result = run_multi_rollout(
        "x.png", out_dir=tmp_path / "partial", rollouts=3, investigate_fn=fake,
        judge_fn=_judge({"pick": 0, "tier": "RING", "reason": "survivor"}))
    assert result["winning_rollout"] == 0
    assert result["rollouts"][1]["error"].startswith("RuntimeError")


def test_unfinished_rollout_cannot_win_but_still_costs_tokens(tmp_path: Path) -> None:
    fake, _ = _writer()

    def run(*args, **kwargs):
        payload = fake(*args, **kwargs)
        return dict(payload, timeout_no_finish=payload["final"]["candidate_id"] == "h00")

    result = run_multi_rollout("x.png", out_dir=tmp_path, rollouts=2, investigate_fn=run,
                               judge_fn=_judge({"pick": 0, "tier": "RING"}))
    assert result["winning_rollout"] == 1
    assert result["prompt_tokens"] == 201
    assert result["rollouts"][0]["error"] == "timeout_no_finish"


def test_all_rollouts_failing_raises(tmp_path: Path) -> None:
    fake, _calls = _writer(error_at=(0, 1))
    with pytest.raises(RuntimeError, match="all rollouts failed"):
        run_multi_rollout("x.png", out_dir=tmp_path / "dead", rollouts=2,
                          investigate_fn=fake, judge_fn=_judge({}))


@pytest.mark.parametrize("value", [0, 9, True, "4"])
def test_rollout_count_is_validated(value: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        run_multi_rollout("x.png", rollouts=value, investigate_fn=lambda *a, **k: {})


def test_solve_media_delegates_to_multi_rollout(tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake(image_path, context=None, *, out_dir=None, rollouts=1,
             investigate_fn=None, **kwargs):
        seen.update(image_path=image_path, out_dir=out_dir, rollouts=rollouts,
                    investigate_fn=investigate_fn, kwargs=kwargs)
        return {"tier": "RING", "final": {"lat": 1.0, "lon": 2.0}}

    monkeypatch.setattr(multi_rollout, "run_multi_rollout", fake)
    result = solver.solve_media(tmp_path / "missing.png", tmp_path / "out", rollouts=2)
    assert result["tier"] == "RING"
    assert seen["rollouts"] == 2
    assert seen["investigate_fn"] is solver.solve_media


def test_eval_blind_wires_rollouts_into_multi_rollout(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import eval_blind

    captured: dict[str, Any] = {}

    def fake(image_path, context=None, *, out_dir=None, **kwargs):
        captured.update(kwargs, image_path=image_path, out_dir=out_dir)
        return {"tier": "RING"}

    monkeypatch.setattr(multi_rollout, "run_multi_rollout", fake)
    image = tmp_path / "query.png"
    image.write_bytes(b"png")
    opts = eval_blind.LiveOptions(model="flash", rollouts=2)
    assert eval_blind._investigate_row(image, tmp_path / "work", opts)["tier"] == "RING"
    assert captured["rollouts"] == 2
    assert captured["rollout_role"] == "flash"
    assert Path(captured["out_dir"]) == tmp_path / "work"
