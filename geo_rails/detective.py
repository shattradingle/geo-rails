"""Agentic vision-LLM detective loop over geo_rails v2 and the evidence board."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import _detective_prompt as prompt
from ._detective_actions import MAX_BATCH_ACTIONS
from ._detective_actions import Action as Action
from ._detective_actions import parse_action as parse_action
from ._detective_actions import parse_actions as parse_actions
from ._detective_deadline import (
    await_future,
    bind_deadline,
    expired,
    remaining_s,
    resolve_query_deadline_s,
    shutdown_pool,
)
from ._detective_decision import grounded_finish
from ._detective_gate import enforce_proof_gate as enforce_proof_gate
from ._detective_gate import with_intake_ocr
from ._detective_guard import LoopGuard
from ._detective_intake import run_turn0_intake
from ._detective_llm import (
    FREE_MODELS,
    CallBudget,
    LlmError,
    LlmSession,
    LlmSettings,
    Provider,
    load_roles,
)
from ._detective_media import MediaInfo, prepare_media
from ._detective_tools import ToolContext, ToolResult, dispatch
from ._detective_tools_base import physics_gate_pending
from ._detective_verify import (
    render_case_proof,
    verify_rival_control,
    verify_unmatched_or_top_pin,
)
from ._g3_calibrate import g3_scores_for_board
from ._localizability import lift_turn_cap, soft_turn_cap
from ._spot_snap import maybe_spot_snap
from ._spot_snap_stage2 import default_vlm as _stage2_default_vlm
from .board import Board
from .state import atomic_json

logger = logging.getLogger(__name__)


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
              remaining: int, history: list[dict[str, Any]],
              last: dict[str, Any] | None, artifacts: list[str],
              intake: dict[str, Any] | None = None,
              no_text_pending: bool = False,
              blocked_tools: list[str] | tuple[str, ...] = (),
              allowed_tools: frozenset[str] | None = None,
              candidate_views: Mapping[str, Sequence[str]] | None = None) -> tuple[list[dict], list[str]]:
    final_slot = remaining == 1 and (allowed_tools is None or "finish" in allowed_tools)
    if final_slot:
        allowed_tools = frozenset({"finish"})
    system = {"role": "system", "content": prompt.build_system_prompt(allowed_tools)}
    if step == 0:
        text = prompt.initial_text(context, media.to_dict(), intake=intake, allowed_tools=allowed_tools)
        images = [media.query_image]
        if media.contact_sheet:
            images.append(media.contact_sheet)
        masked = (intake or {}).get("masked_query")
        if isinstance(masked, str) and Path(masked).is_file():
            if Path(masked).resolve() != Path(media.query_image).resolve():
                images.append(Path(masked))
    else:
        text = prompt.turn_text(board, step, remaining, history, last,
                                no_text_pending=no_text_pending,
                                blocked_tools=blocked_tools,
                                candidate_views=candidate_views)
        images = [media.query_image, *artifacts[-2:]]
    if final_slot:
        text += (
            "\nLast action. Reply with exactly one finish action now. Use an existing active "
            "candidate_id or null. Abstain if evidence is insufficient. Do not batch."
        )
    else:
        text += f"\n{remaining} actions left including finish. Each tool in a batch costs one action."
    return [system, {"role": "user", "content": text}], images


def _no_text_pending(ctx: ToolContext) -> bool:
    return physics_gate_pending(ctx)


def _safe_dispatch(action: Action, ctx: ToolContext) -> ToolResult:
    try:
        return dispatch(action.action, action.args, ctx)
    except (OSError, ValueError, RuntimeError, LookupError, TypeError) as exc:
        logger.warning("action %s raised %s: %s", action.action, type(exc).__name__, exc)
        return ToolResult(action.action, False, {"error": f"{type(exc).__name__}: {exc}"})


_VIEW_PRODUCERS = {"street", "street_walk", "offstreet", "planning_photos"}


def _dispatch_after_views(
    action: Action, ctx: ToolContext, producers: tuple[Future[ToolResult], ...],
    deadline: float | None = None,
) -> ToolResult:
    # Staging can assign the candidate ID during lookup. Let the normal
    # resolver check the cache and provenance even if a lookup failed.
    if action.action == "match" and not action.args.get("candidate_images"):
        for producer in producers:
            done, _ = await_future(producer, deadline)
            if not done:
                return ToolResult(action.action, False, {
                    "error": f"TimeoutError: {action.action} timed out waiting for staged views"
                })
    return _safe_dispatch(action, ctx)


def _collect_batch_results(
    pre: list[tuple[Action, str | None]],
    futs: list[Future[ToolResult] | None],
    deadline: float | None,
) -> tuple[list[ToolResult], bool]:
    out: list[ToolResult] = []
    timed_out = False
    for (act, dup), fut in zip(pre, futs, strict=True):
        if dup:
            out.append(ToolResult(act.action, False, {"error": dup}))
            continue
        done, val = await_future(fut, deadline)
        if not done:
            timed_out = True
            out.append(ToolResult(act.action, False, {
                "error": f"TimeoutError: {act.action} exceeded query deadline"
            }))
        else:
            out.append(val)
    return out, timed_out


def _execute(
    actions: list[Action], ctx: ToolContext, guard: LoopGuard | None = None,
    deadline: float | None = None,
) -> list[ToolResult]:
    def _one(act: Action) -> ToolResult:
        if guard is not None and (dup := guard.duplicate_reason(act.action, act.args, ctx.board)):
            return ToolResult(act.action, False, {"error": dup})
        if guard is not None:
            guard.record_dispatch(act.action, act.args)
        if act.action != "finish" and expired(deadline):
            return ToolResult(act.action, False, {
                "error": f"TimeoutError: {act.action} exceeded query deadline"
            })
        return _safe_dispatch(act, ctx)
    if len(actions) == 1:
        return [_one(actions[0])]
    pool = ThreadPoolExecutor(max_workers=MAX_BATCH_ACTIONS)
    timed_out = False
    try:
        pre = [(a, guard.duplicate_reason(a.action, a.args, ctx.board) if guard else None) for a in actions]
        for a, d in pre:
            if not d and guard is not None:
                guard.record_dispatch(a.action, a.args)
        producers: list[Future[ToolResult]] = []
        futs: list[Future[ToolResult] | None] = []
        for action, blocked in pre:
            future = None if blocked else pool.submit(
                _dispatch_after_views, action, ctx, tuple(producers), deadline
            )
            futs.append(future)
            if future is not None and action.action in _VIEW_PRODUCERS:
                producers.append(future)
        out, timed_out = _collect_batch_results(pre, futs, deadline)
        return out
    finally:
        shutdown_pool(pool, timed_out)


def _ask_bounded(session: LlmSession, messages: list[dict], images: list[str],
                 deadline: float | None) -> Any:
    rem = remaining_s(deadline)
    if rem is not None and rem <= 0.0:
        raise LlmError("query_deadline_exceeded")
    prev = session.timeout
    if rem is not None:
        session.timeout = max(0.1, min(prev, rem))
    try:
        return session.ask_json(messages, images)
    finally:
        session.timeout = prev


def _run_turn(session: LlmSession, media: MediaInfo, context: str | None, board: Board,
              ctx: ToolContext, step: int, budget: int,
              history: list[dict[str, Any]], last: dict[str, Any] | None, artifacts: list[str],
              intake: dict[str, Any] | None = None, guard: LoopGuard | None = None,
              trace: list[dict[str, Any]] | None = None,
              deadline: float | None = None,
              ) -> tuple[list[Action], list[ToolResult], list[dict[str, Any]]]:
    can_finish = ctx.allowed_tools is None or "finish" in ctx.allowed_tools
    # Preserve explicitly model-only runs when automatic intake is disabled.
    if (budget == 1 and can_finish and trace and intake is not None
            and (decision := grounded_finish(board, trace, intake))):
        results = _execute([decision], ctx, guard, deadline=deadline)
        return [decision], results, [dict(results[0].to_dict(), proposal_source="grounded")]
    blocked = guard.exhausted_tools() if guard is not None else ()
    messages, images = _messages(
        media, context, board, step, budget, history, last, artifacts,
        intake, _no_text_pending(ctx), blocked, ctx.allowed_tools,
        candidate_views=ctx.candidate_views,
    )
    actions = parse_actions(_ask_bounded(session, messages, images, deadline))
    if can_finish and budget == 1 and actions[0].action != "finish":
        # Never launch an expensive tool with no chance to use its result.
        actions = actions[:1]
        results = [ToolResult(actions[0].action, False, {"error": "last action reserved for finish"})]
    else:
        # A complete batch ending in finish already pays for the final action.
        reserve = can_finish and (len(actions) > budget or actions[-1].action != "finish")
        actions = actions[:budget - int(reserve)]
        results = _execute(actions, ctx, guard, deadline=deadline)
    return actions, results, [result.to_dict() for result in results]


def _proposal(trace: list[dict[str, Any]]) -> tuple[str | None, str, str, bool]:
    for entry in reversed(trace):
        result = entry.get("result")
        if entry.get("action") != "finish" or not entry.get("ok") or not isinstance(result, dict):
            continue
        cand = result.get("candidate_id")
        tier = str(result.get("proposed_tier") or "ABSTAIN")
        summary = str(result.get("summary") or "")
        return (cand if isinstance(cand, str) else None), tier, summary, False
    return None, "ABSTAIN", "", True


def _has_visual_lock(board: Board) -> bool:
    return any(
        c.status != "excluded" and (c.status == "confirmed" or c.inliers >= 12)
        for c in board.candidates.values()
    )


def _build_payload(
    gate: dict[str, Any], finish_summary: str, trace: list[dict[str, Any]],
    media: MediaInfo, session: LlmSession, root: Path, proof: str,
    intake: dict[str, Any] | None, snap: dict[str, Any] | None,
    escalated_to: str | None, llm_error: str, elapsed_s: float = 0.0,
    timeout_no_finish: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tier": gate["tier"], "final": {
            "candidate_id": gate["candidate_id"], "lat": gate["lat"],
            "lon": gate["lon"], "label": gate["label"]},
        "proposed_tier": gate["proposed_tier"], "downgraded": gate["downgraded"],
        "reasons": gate["reasons"], "summary": finish_summary or "no model summary",
        "evidence_ledger": gate.get("evidence_ledger"),
        "timeout_no_finish": timeout_no_finish,
        "steps": len(trace), "trace": trace, "media": media.to_dict(),
        "model_used": session.model_used, "turns": session.turns,
        "provider_calls": len(session.call_log),
        "call_log": session.call_log,
        "budget_exhausted": session.budget_exhausted,
        "elapsed_s": round(elapsed_s, 4),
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
        and len(actions) == 1 and actions[0].action == "finish"
        and str(actions[0].args.get("proposed_tier") or "ABSTAIN").upper() == "ABSTAIN"
        and sum(1 for e in trace if e.get("action") in {"street", "match"}) < 2
    )

def _maybe_escalate(session: LlmSession, role: str | None, escalated: bool) -> bool:
    if role and not escalated:
        session.switch_role(role, free_first=False)
        return True
    return escalated


def _loop_done(trace_len: int, turn_cap: int, deadline: float | None) -> tuple[bool, str]:
    if trace_len >= turn_cap:
        return True, ""
    if expired(deadline):
        return True, "query_deadline_exceeded"
    return False, ""


def _run_loop(
    session: LlmSession, media: MediaInfo, context: str | None,
    board: Board, ctx: ToolContext, max_steps: int,
    intake: dict[str, Any] | None, escalate_role: str | None, escalate_step: int,
    deadline: float | None = None,
) -> tuple[list[dict[str, Any]], str, bool]:
    trace: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    last: dict[str, Any] | None = None
    artifacts: list[str] = []
    llm_error, escalated, schema_streak, guard = "", False, 0, LoopGuard()
    abstain_nudged = False
    # A signal-free frame starts on the soft budget; any real anchor lifts it back.
    turn_cap = soft_turn_cap(max_steps, intake)
    for step in range(max_steps):
        stop, reason = _loop_done(len(trace), turn_cap, deadline)
        if stop:
            llm_error = reason or llm_error
            break
        if escalate_role and not escalated and step >= escalate_step and not _has_visual_lock(board):
            escalated = _maybe_escalate(session, escalate_role, escalated)
        try:
            actions, results, payloads = _run_turn(
                session, media, context, board, ctx, step,
                turn_cap - len(trace), history, last, artifacts, intake, guard, trace,
                deadline=deadline)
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
        if results[-1].ok and _is_early_abstain(len(trace), turn_cap, actions, trace, abstain_nudged, escalate_role):
            abstain_nudged = True
            escalated = _maybe_escalate(session, escalate_role, escalated)
            results[0] = ToolResult("finish", False, {
                "error": "Premature ABSTAIN blocked before street verification. Test the top candidate first."
            })
            payloads[0] = results[0].to_dict()
        for action, result, payload in zip(actions, results, payloads, strict=True):
            trace.append({"step": step, "thought": action.thought, "action": action.action, "args": action.args, "ok": result.ok, "result": payload})
            history.append({"step": step, "action": action.action, "ok": result.ok, "thought": action.thought})
        last = guard.observe(actions[-1].action, prompt.compact_result(payloads[-1]))
        artifacts.extend(result.artifacts[-1] for result in results if result.artifacts)
        turn_cap = lift_turn_cap(turn_cap, max_steps, actions, payloads)
        board.save()
        if actions[-1].action == "finish" and results[-1].ok:
            break
    return trace, llm_error, escalated


def _verify_proposal(board: Board, trace: list[dict], ctx: ToolContext, intake: dict | None,
                     proposed_id: str | None, tier: str, *,
                     vlm_fn: Any = None) -> dict:
    verified_changed = verify_unmatched_or_top_pin(board, trace, ctx)
    rival_changed = verify_rival_control(board, trace, ctx, intake)
    if verified_changed or rival_changed:
        board.save()
        # A staged view can prove a different candidate. Only pivot on a
        # unique, fully gated confirmation, never on a stronger prior.
        decision = grounded_finish(board, trace, intake) if tier != "ABSTAIN" else None
        if decision and decision.args["proposed_tier"] == "CONFIRMED":
            return {"ran": False, "snapped": False, "reason": "verified_before_snap",
                    "candidate_id": decision.args["candidate_id"], "locked": True}
    if vlm_fn is None:
        snap = maybe_spot_snap(board, trace, ctx, proposed_id, tier)
    else:
        snap = maybe_spot_snap(board, trace, ctx, proposed_id, tier, vlm_fn=vlm_fn)
    if snap.get("snapped"):
        board.save()
        if snap.get("locked") and verify_rival_control(board, trace, ctx, intake):
            board.save()
    return snap


def investigate(media_path: str, out_dir: str, context: str | None = None,
                max_steps: int = 15, model_role: str | None = None,
                free_first: bool = True, llm_fn: Any = None,
                settings: LlmSettings | None = None,
                auto_intake: bool | None = None,
                spot_snap: bool | None = None,
                escalate_role: str | None = None,
                escalate_step: int = 6,
                allowed_tools: frozenset[str] | set[str] | tuple[str, ...] | None = None,
                auto_reverse: bool = True,
                g3_tiebreak: bool = True,
                call_budget: CallBudget | None = None,
                strict_routing: bool = False,
                deadline_s: float | None = None) -> dict[str, Any]:
    """Run the bounded loop, optional close-in spot snap, then deterministic proof gate."""
    t0 = time.perf_counter()
    if not 1 <= max_steps <= 60:
        raise ValueError("max_steps must be in 1..60")
    budget_s = resolve_query_deadline_s(deadline_s)
    deadline = None if budget_s is None else time.monotonic() + budget_s
    run_intake = (llm_fn is None) if auto_intake is None else auto_intake
    run_snap = (llm_fn is None) if spot_snap is None else spot_snap
    tools_allow = frozenset(allowed_tools) if allowed_tools is not None else None
    root = Path(out_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    media = prepare_media(media_path, root)
    board = Board(root / "board.json")
    session = LlmSession(settings or _load_settings(llm_fn), model_role,
                         free_first, llm_fn=llm_fn, call_budget=call_budget,
                         strict_routing=strict_routing)
    ctx = ToolContext(Path(media.query_image), root, board,
                      image_size=(media.width, media.height),
                      allowed_tools=tools_allow,
                      auto_reverse=auto_reverse)
    intake: dict[str, Any] | None = None
    if run_intake:
        with bind_deadline(deadline):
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
        deadline=deadline,
    )
    proposed_id, tier, finish_summary, timeout_no_finish = _proposal(trace)
    grounded = not timeout_no_finish and trace[-1]["result"].get("proposal_source") == "grounded"
    proposed = board.candidates.get(proposed_id)
    proposal = None
    if proposed and proposed.status != "excluded" and not timeout_no_finish:
        proposal = {"candidate_id": proposed_id, "tier": tier, "lat": proposed.lat, "lon": proposed.lon}
    snap: dict[str, Any] | None = None
    if run_snap and not timeout_no_finish and not expired(deadline):
        stage2_vlm = None if llm_fn is not None else (
            lambda q, v, t: _stage2_default_vlm(
                q, v, t,
                settings=session.settings,
                free_first=session.free_first,
                call_budget=session.call_budget,
                strict_routing=session.strict_routing,
            )
        )
        with bind_deadline(deadline):
            snap = _verify_proposal(
                board, trace, ctx, intake, proposed_id, tier, vlm_fn=stage2_vlm
            )
        if snap.get("reason") == "verified_before_snap":
            finish_summary = f"Geometric verification confirmed {snap['candidate_id']} before spot snap."
        if snap.get("locked") and isinstance(snap.get("candidate_id"), str):
            proposed_id, tier = snap["candidate_id"], "CONFIRMED"
    # G3 only votes on an undecided board; an empty map leaves the gate unchanged.
    g3 = (
        g3_scores_for_board(board, media.query_image)
        if g3_tiebreak and not timeout_no_finish and not expired(deadline) else {}
    )
    evidence = with_intake_ocr(trace, intake)
    gate = enforce_proof_gate(board, evidence, proposed_id, tier, g3 or None)
    proof = render_case_proof(media.query_image, root / "proof.png", gate,
                              finish_summary or str(gate["reasons"]))
    payload = _build_payload(
        gate, finish_summary, trace, media, session, root, proof,
        intake, snap, escalate_role if escalated else None, llm_error,
        elapsed_s=time.perf_counter() - t0,
        timeout_no_finish=timeout_no_finish,
    )
    payload["model_proposal"] = None if grounded else proposal
    if grounded:
        payload["grounded_proposal"] = proposal
    atomic_json(root / "investigate.json", payload)
    return payload


def main(media_path: str, out_dir: str, **kwargs: Any) -> dict[str, Any]:
    return investigate(media_path, out_dir, **kwargs)
