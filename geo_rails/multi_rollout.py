"""Multi-rollout detective ensemble: N diverse rollouts, one judge, one proof gate.

Diversity comes from independent output subdirectories plus a small seed /
temperature nudge when the investigate callable accepts them.  The judge only
ranks rollouts and states a tier; ``_detective_gate.enforce_proof_gate`` is the
single place allowed to turn that into a CONFIRMED pin.
"""

from __future__ import annotations

import inspect
import logging
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ._detective_gate import enforce_proof_gate, with_intake_ocr
from ._rollout_judge import (
    ABSTAIN,
    CONFIRMED,
    RING,
    TIER_RANK,
    RolloutResult,
    best_index,
    default_judge,
    merged_clues,
    parse_judgement,
    parse_rollout,
    resolve_role,
)
from .board import Board
from .state import atomic_json

__all__ = ("MAX_ROLLOUTS", "run_multi_rollout")

logger = logging.getLogger(__name__)
DEFAULT_ROLLOUTS = 4
MAX_ROLLOUTS = 8
BASE_TEMPERATURE = 0.2
TEMPERATURE_STEP = 0.1


def _default_investigate() -> Callable[..., Any]:
    from .detective import investigate

    return investigate


def _supported_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Feed only parameters the callable declares; a ``**kwargs`` sink gets everything."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    params = signature.parameters.values()
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params):
        return dict(kwargs)
    names = {param.name for param in params}
    return {key: value for key, value in kwargs.items() if key in names}


def _call(
    fn: Callable[..., Any], image_path: str | os.PathLike[str], out_dir: Path,
    *, context: str | None, role: str | None, index: int, kwargs: dict[str, Any],
) -> Any:
    extra: dict[str, Any] = {
        **kwargs, "context": context, "model_role": role,
        "seed": index, "temperature": round(BASE_TEMPERATURE + TEMPERATURE_STEP * index, 2),
    }
    return fn(str(image_path), str(out_dir), **_supported_kwargs(fn, extra))


def _run_rollout(
    fn: Callable[..., Any], image_path: str | os.PathLike[str], subdir: Path,
    index: int, context: str | None, role: str | None, kwargs: dict[str, Any],
) -> RolloutResult:
    subdir.mkdir(parents=True, exist_ok=True)
    try:
        payload = _call(fn, image_path, subdir, context=context, role=role,
                        index=index, kwargs=kwargs)
        if isinstance(payload, dict) and payload.get("intake"):
            payload = {**payload, "trace": with_intake_ocr(payload.get("trace") or [], payload["intake"])}
        return parse_rollout(payload, index=index, out_dir=subdir)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        message = f"{type(exc).__name__}: {exc}"
        logger.warning("rollout %s failed: %s", index, message)
        return parse_rollout(None, index=index, out_dir=subdir, error=message)


def _call_judge(
    fn: Callable[..., Any] | None, summaries: Sequence[Mapping[str, Any]],
    clues: Sequence[str], context: str | None, role: str | None,
) -> dict[str, Any]:
    if fn is None:
        return default_judge(summaries, context=context, role=role, clues=clues)
    raw = fn(summaries, context=context, role=role, clues=clues)
    if not isinstance(raw, Mapping):
        raise TypeError(f"judge_fn must return a mapping, got {type(raw).__name__}")
    return {**dict(raw), **parse_judgement(raw, len(summaries) or 1)}


def _claimed_tier(judge_tier: Any, rollout_tier: str) -> str:
    """Higher of judge claim and rollout tier, normalised to a gate-portable tier."""
    judge = str(judge_tier or "").upper()
    proposed = max((judge, rollout_tier), key=lambda value: TIER_RANK.get(value, 0))
    if proposed == CONFIRMED:
        return CONFIRMED
    if proposed == RING or proposed in {"STRONG", "PLAUSIBLE"}:
        return RING
    return ABSTAIN


def _load_board(result: RolloutResult) -> Board:
    if result.board_path.is_file():
        return Board(result.board_path)
    board = Board(result.board_path)
    if result.candidate_id and result.lat is not None and result.lon is not None:
        board.add_candidate(result.candidate_id, result.label or "rollout candidate",
                            result.lat, result.lon, probability_share=0.5)
    return board


def _copy_winning_board(result: RolloutResult, root: Path) -> None:
    source = result.board_path
    if not source.is_file():
        return
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "board.json"
    tmp = dest.with_name(f".{dest.name}.tmp")
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _num(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def _tokens(judge: Mapping[str, Any], key: str) -> int:
    value = judge.get(key)
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0


def _combine(
    results: list[RolloutResult], root: Path, context: str | None,
    judge_fn: Callable[..., Any] | None, judge_role: str | None,
) -> dict[str, Any]:
    live = [row for row in results if row.ok]
    if not live:
        detail = " | ".join(row.error for row in results)
        raise RuntimeError(f"all rollouts failed: {detail}")
    summaries = [row.to_summary() for row in results]
    judge = _call_judge(judge_fn, summaries, merged_clues(results), context, judge_role)
    pick = judge.get("pick")
    winner_index = (pick if isinstance(pick, int) and not isinstance(pick, bool)
                    and 0 <= pick < len(results) and results[pick].ok
                    else best_index(results))
    winner = results[winner_index]
    proposed = _claimed_tier(judge.get("tier"), winner.tier)
    gate = enforce_proof_gate(_load_board(winner), list(winner.trace),
                              winner.candidate_id, proposed)
    _copy_winning_board(winner, root)
    judge_cost = _num(judge.get("cost_usd"))
    payload: dict[str, Any] = {
        "tier": gate["tier"],
        "final": {"candidate_id": gate["candidate_id"], "lat": gate["lat"],
                  "lon": gate["lon"], "label": gate["label"]},
        "proposed_tier": gate["proposed_tier"], "downgraded": gate["downgraded"],
        "evidence_ledger": gate.get("evidence_ledger"),
        "reasons": gate["reasons"], "proof_artifact": gate["proof_artifact"],
        "judge": {key: judge[key] for key in
                  ("pick", "tier", "reason", "role", "model", "error")
                  if judge.get(key) is not None},
        "winning_rollout": winner_index,
        "trace": list(winner.trace),
        "rollouts": summaries,
        "est_cost_usd": round(sum(row.cost_usd for row in results) + judge_cost, 6),
        "prompt_tokens": sum(row.prompt_tokens for row in results) + _tokens(judge, "prompt_tokens"),
        "completion_tokens": (sum(row.completion_tokens for row in results)
                              + _tokens(judge, "completion_tokens")),
        "out_dir": str(root), "board": str(root / "board.json"),
        "context": context,
    }
    atomic_json(root / "multi_rollout.json", payload)
    return payload


def run_multi_rollout(
    image_path: str | os.PathLike[str], context: str | None = None, *,
    rollouts: int = DEFAULT_ROLLOUTS, rollout_role: str | None = "flash",
    judge_role: str | None = "free_judge",
    investigate_fn: Callable[..., Any] | None = None,
    judge_fn: Callable[..., Any] | None = None,
    out_dir: str | os.PathLike[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run N rollouts, judge them, and let the geometry gate own the final tier.

    ``rollouts <= 1`` makes exactly one investigate call and returns its payload
    untouched, so existing single-rollout callers keep byte-identical behaviour.
    """
    if isinstance(rollouts, bool) or not isinstance(rollouts, int):
        raise TypeError("rollouts must be an integer")
    if not 1 <= rollouts <= MAX_ROLLOUTS:
        raise ValueError(f"rollouts must be in 1..{MAX_ROLLOUTS}")
    root = (Path(out_dir) if out_dir is not None
            else Path(image_path).expanduser().resolve().parent
            / f"{Path(image_path).stem}_multi")
    fn = investigate_fn or _default_investigate()
    role = resolve_role(rollout_role)
    if rollouts == 1:
        return _call(fn, image_path, root, context=context, role=role,
                     index=0, kwargs=kwargs)
    results = [
        _run_rollout(fn, image_path, root / f"r{index}", index, context, role, kwargs)
        for index in range(rollouts)
    ]
    return _combine(results, root, context, judge_fn, judge_role)
