"""Agentic vision-LLM detective loop over geo_rails v2 and the evidence board."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import _detective_prompt as prompt
from ._detective_gate import enforce_proof_gate as enforce_proof_gate
from ._detective_guard import LoopGuard
from ._detective_intake import run_turn0_intake
from ._detective_llm import (
    FREE_MODELS,
    LlmError,
    LlmSession,
    LlmSettings,
    Provider,
    load_roles,
)
from ._detective_media import MediaInfo, prepare_media
from ._detective_tools import ToolContext, ToolResult, dispatch
from ._detective_verify import render_case_proof, verify_unmatched_or_top_pin
from ._spot_snap import maybe_spot_snap
from .board import Board
from .state import atomic_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Action:
    thought: str
    action: str
    args: dict[str, Any]


def _parse_args_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TypeError("args must be an object") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError("args must be an object")
    return raw


def parse_action(doc: dict[str, Any]) -> Action:
    action = doc.get("action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must be a non-blank string")
    thought = doc.get("thought")
    return Action(thought.strip() if isinstance(thought, str) else "", action.strip(), _parse_args_obj(doc.get("args")))


MAX_BATCH_ACTIONS = 3


def parse_actions(doc: dict[str, Any]) -> list[Action]:
    """Accept one action or an independent 2-3 action batch (never finish)."""
    raw_actions = doc.get("actions")
    if raw_actions is None and doc.get("action") == "actions":
        args = doc.get("args")
        raw_actions = args.get("actions") if isinstance(args, dict) and "actions" in args else (args if isinstance(args, list) else None)
    if raw_actions is None:
        return [parse_action(doc)]
    if not isinstance(raw_actions, list) or not raw_actions:
        raise ValueError("actions must be a non-empty list")
    if len(raw_actions) > MAX_BATCH_ACTIONS:
        raise ValueError(f"too many actions: {len(raw_actions)} > {MAX_BATCH_ACTIONS}")
    thought = doc.get("thought")
    base = thought.strip() if isinstance(thought, str) else ""
    actions: list[Action] = []
    for item in raw_actions:
        if not isinstance(item, dict):
            raise TypeError("each action must be an object")
        parsed = parse_action({"thought": base, **item})
        if parsed.action == "finish":
            raise ValueError("finish cannot be batched")
        actions.append(parsed)
    return actions


def _offline_settings() -> LlmSettings:
    provider = Provider("freellmapi", "http://127.0.0.1:3001", (), (), {}, {})
    return LlmSettings({"freellmapi": provider}, {"vision": FREE_MODELS},
                       Path("<offline>"))


def _load_settings(llm_fn: Any) -> LlmSettings:
    try:
        return load_roles()
    except FileNotFoundError:
        if llm_fn is None:
            raise
        return _offline_settings()


def _messages(media: MediaInfo, context: str | None, board: Board, step: int,
              max_steps: int, history: list[dict[str, Any]],
              last: dict[str, Any] | None, artifacts: list[str],
              intake: dict[str, Any] | None = None,
              no_text_pending: bool = False,
              blocked_tools: list[str] | tuple[str, ...] = ()) -> tuple[list[dict], list[str]]:
    system = {"role": "system", "content": prompt.SYSTEM_PROMPT}
    if step == 0:
        text = prompt.initial_text(context, media.to_dict(), intake=intake)
        images = [media.query_image]
        if media.contact_sheet:
            images.append(media.contact_sheet)
        masked = (intake or {}).get("masked_query")
        if isinstance(masked, str) and Path(masked).is_file():
            if Path(masked).resolve() != Path(media.query_image).resolve():
                images.append(Path(masked))
    else:
        text = prompt.turn_text(board, step, max_steps, history, last,
                                no_text_pending=no_text_pending,
                                blocked_tools=blocked_tools)
        images = [media.query_image, *artifacts[-2:]]
    return [system, {"role": "user", "content": text}], images


def _no_text_pending(ctx: ToolContext) -> bool:
    return ctx.require_physics_before_sat_grid and ctx.executed_actions.isdisjoint(
        {"sun", "overpass_intersect"})


def _safe_dispatch(action: Action, ctx: ToolContext) -> ToolResult:
    try:
        return dispatch(action.action, action.args, ctx)
    except (OSError, ValueError, RuntimeError, LookupError, TypeError) as exc:
        logger.warning("action %s raised %s: %s", action.action, type(exc).__name__, exc)
        return ToolResult(action.action, False, {"error": f"{type(exc).__name__}: {exc}"})


def _execute(actions: list[Action], ctx: ToolContext, guard: LoopGuard | None = None) -> list[ToolResult]:
    def _one(act: Action) -> ToolResult:
        if guard is not None and (dup := guard.duplicate_reason(act.action, act.args, ctx.board)):
            return ToolResult(act.action, False, {"error": dup})
        if guard is not None:
            guard.record_dispatch(act.action, act.args)
        return _safe_dispatch(act, ctx)
    if len(actions) == 1:
        return [_one(actions[0])]
    with ThreadPoolExecutor(max_workers=MAX_BATCH_ACTIONS) as pool:
        pre = [(a, guard.duplicate_reason(a.action, a.args, ctx.board) if guard else None) for a in actions]
        for a, d in pre:
            if not d and guard is not None:
                guard.record_dispatch(a.action, a.args)
        futs = [None if d else pool.submit(_safe_dispatch, a, ctx) for a, d in pre]
        return [ToolResult(a.action, False, {"error": d}) if d else f.result()
                for (a, d), f in zip(pre, futs, strict=True)]


def _run_turn(session: LlmSession, media: MediaInfo, context: str | None, board: Board,
              ctx: ToolContext, step: int, max_steps: int, budget: int,
              history: list[dict[str, Any]], last: dict[str, Any] | None, artifacts: list[str],
              intake: dict[str, Any] | None = None, guard: LoopGuard | None = None,
              ) -> tuple[list[Action], list[ToolResult], list[dict[str, Any]]]:
    blocked = guard.exhausted_tools() if guard is not None else ()
    messages, images = _messages(
        media, context, board, step, max_steps, history, last, artifacts,
        intake, _no_text_pending(ctx), blocked,
    )
    actions = parse_actions(session.ask_json(messages, images))[:budget]
    results = _execute(actions, ctx, guard)
    return actions, results, [result.to_dict() for result in results]


def _proposal(trace: list[dict[str, Any]], budget_exhausted: bool) -> tuple[str | None, str, str]:
    for entry in reversed(trace):
        result = entry.get("result")
        if entry.get("action") != "finish" or not isinstance(result, dict):
            continue
        cand = result.get("candidate_id")
        tier = str(result.get("proposed_tier") or "ABSTAIN")
        summary = str(result.get("summary") or "")
        return (cand if isinstance(cand, str) else None), tier, summary
    return None, "RING" if budget_exhausted else "ABSTAIN", ""


def _render_proof(media: MediaInfo, out: Path, gate: dict[str, Any],
                  summary: str) -> str:
    return render_case_proof(media.query_image, out, gate, summary)


def _has_visual_lock(board: Board) -> bool:
    return any(
        c.status != "excluded" and (c.status == "confirmed" or c.inliers >= 12)
        for c in board.candidates.values()
    )


def _build_payload(
    gate: dict[str, Any], finish_summary: str, trace: list[dict[str, Any]],
    media: MediaInfo, session: LlmSession, root: Path, proof: str,
    intake: dict[str, Any] | None, snap: dict[str, Any] | None,
    escalated_to: str | None, llm_error: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tier": gate["tier"], "final": {
            "candidate_id": gate["candidate_id"], "lat": gate["lat"],
            "lon": gate["lon"], "label": gate["label"]},
        "proposed_tier": gate["proposed_tier"], "downgraded": gate["downgraded"],
        "reasons": gate["reasons"], "summary": finish_summary or "no model summary",
        "steps": len(trace), "trace": trace, "media": media.to_dict(),
        "model_used": session.model_used, "turns": session.turns,
        "prompt_tokens": session.prompt_tokens,
        "completion_tokens": session.completion_tokens,
        "est_cost_usd": round(session.est_cost_usd, 6),
        "out_dir": str(root), "board": str(root / "board.json"),
        "proof_png": proof, "llm_errors": session.errors,
        "intake": intake, "spot_snap": snap,
    }
    if escalated_to:
        payload["escalated_role"] = escalated_to
    if llm_error:
        payload["error"] = llm_error
    return payload


def _is_early_abstain(step: int, max_steps: int, actions: list[Any], trace: list[dict], nudged: bool, escalate_role: str | None) -> bool:
    return (
        bool(escalate_role) and not nudged and step + 2 < max_steps
        and any(a.action == "finish" and str(a.args.get("proposed_tier") or "ABSTAIN").upper() == "ABSTAIN" for a in actions)
        and sum(1 for e in trace if e.get("action") in {"street", "match"}) < 2
    )

def _maybe_escalate(session: LlmSession, role: str | None, escalated: bool) -> bool:
    if role and not escalated:
        session.switch_role(role, free_first=False)
        return True
    return escalated


def _run_loop(
    session: LlmSession, media: MediaInfo, context: str | None,
    board: Board, ctx: ToolContext, max_steps: int,
    intake: dict[str, Any] | None, escalate_role: str | None, escalate_step: int,
) -> tuple[list[dict[str, Any]], str, bool]:
    trace: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    last: dict[str, Any] | None = None
    artifacts: list[str] = []
    llm_error, escalated, schema_streak, guard = "", False, 0, LoopGuard()
    abstain_nudged = False
    for step in range(max_steps):
        if len(trace) >= max_steps:
            break
        if escalate_role and not escalated and step >= escalate_step and not _has_visual_lock(board):
            escalated = _maybe_escalate(session, escalate_role, escalated)
        try:
            actions, results, payloads = _run_turn(
                session, media, context, board, ctx, step, max_steps,
                max_steps - len(trace), history, last, artifacts, intake, guard)
        except LlmError as exc:
            llm_error = f"{type(exc).__name__}: {exc}"
            break
        except (ValueError, TypeError) as exc:
            schema_streak += 1
            err_msg = f"{type(exc).__name__}: {exc}"
            trace.append({"step": step, "thought": "", "action": "_schema_error", "args": {}, "ok": False, "result": {"error": err_msg}})
            history.append({"step": step, "action": "_schema_error", "ok": False, "thought": ""})
            last = {"action": "_schema_error", "ok": False, "error": f"{err_msg}. Reply ONLY with JSON having 'action' and object 'args'."}
            if schema_streak >= 3 or len(trace) >= max_steps:
                llm_error = err_msg
                break
            continue
        schema_streak = 0
        if _is_early_abstain(step, max_steps, actions, trace, abstain_nudged, escalate_role):
            abstain_nudged = True
            escalated = _maybe_escalate(session, escalate_role, escalated)
            last = {"action": "finish", "ok": False, "error": "Premature ABSTAIN blocked before street verification; test top candidate with street+match or search tools first."}
            continue
        for action, result, payload in zip(actions, results, payloads, strict=True):
            trace.append({"step": step, "thought": action.thought, "action": action.action, "args": action.args, "ok": result.ok, "result": payload})
            history.append({"step": step, "action": action.action, "ok": result.ok, "thought": action.thought})
        last = guard.observe(actions[-1].action, prompt.compact_result(payloads[-1]))
        artifacts.extend(result.artifacts[-1] for result in results if result.artifacts)
        board.save()
        if any(action.action == "finish" for action in actions):
            break
    return trace, llm_error, escalated


def investigate(media_path: str, out_dir: str, context: str | None = None,
                max_steps: int = 15, model_role: str | None = None,
                free_first: bool = True, llm_fn: Any = None,
                settings: LlmSettings | None = None,
                auto_intake: bool | None = None,
                spot_snap: bool | None = None,
                escalate_role: str | None = None,
                escalate_step: int = 6) -> dict[str, Any]:
    """Run the bounded loop, optional close-in spot snap, then deterministic proof gate."""
    if not 1 <= max_steps <= 60:
        raise ValueError("max_steps must be in 1..60")
    run_intake = (llm_fn is None) if auto_intake is None else auto_intake
    run_snap = (llm_fn is None) if spot_snap is None else spot_snap
    root = Path(out_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    media = prepare_media(media_path, root)
    board = Board(root / "board.json")
    session = LlmSession(settings or _load_settings(llm_fn), model_role,
                         free_first, llm_fn=llm_fn)
    ctx = ToolContext(Path(media.query_image), root, board,
                      image_size=(media.width, media.height))
    intake: dict[str, Any] | None = None
    if run_intake:
        intake = run_turn0_intake(media, board, ctx)
        ctx = replace(
            ctx,
            require_physics_before_sat_grid=bool(intake.get("ocr_empty") is True),
            preferred_countries=frozenset(intake.get("preferred_countries") or ()),
            eliminated_countries=frozenset(intake.get("eliminated_countries") or ()),
            intake_prior_on_query=bool(intake.get("prior_on_query", True)),
        )
        board.save()
    trace, llm_error, escalated = _run_loop(
        session, media, context, board, ctx, max_steps, intake, escalate_role, escalate_step,
    )
    proposed_id, tier, finish_summary = _proposal(trace, not llm_error)
    snap: dict[str, Any] | None = None
    if run_snap:
        if verify_unmatched_or_top_pin(board, trace, ctx):
            board.save()
        snap = maybe_spot_snap(board, trace, ctx, proposed_id, tier)
        if snap.get("snapped"):
            board.save()
        if snap.get("locked") and isinstance(snap.get("candidate_id"), str):
            proposed_id, tier = snap["candidate_id"], "CONFIRMED"
    gate = enforce_proof_gate(board, trace, proposed_id, tier)
    proof = _render_proof(media, root / "proof.png", gate,
                          finish_summary or str(gate["reasons"]))
    payload = _build_payload(
        gate, finish_summary, trace, media, session, root, proof,
        intake, snap, escalate_role if escalated else None, llm_error,
    )
    atomic_json(root / "investigate.json", payload)
    return payload


def main(media_path: str, out_dir: str, **kwargs: Any) -> dict[str, Any]:
    return investigate(media_path, out_dir, **kwargs)
