"""Deterministic post-loop verification for un-matched street views and unverified pins."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from . import geo_math
from ._detective_deadline import current_deadline, expired
from ._detective_gate import (
    NEAR_M,
    _bound_match,
    _match_proof,
    anchor_quality,
    build_evidence_ledger,
    prior_proximity_score,
    turn0_priors,
    with_intake_ocr,
)
from ._detective_tools_base import ToolContext
from ._detective_tools_offstreet import run_offstreet
from ._detective_tools_visual import run_match, run_street
from .board import Board, Candidate, render_proof

logger = logging.getLogger(__name__)


def _summary_sheet(query: Path, out: Path, title: str, lines: list[str]) -> None:
    with Image.open(query) as opened:
        image = opened.convert("RGB")
    image.thumbnail((720, 520), Image.Resampling.LANCZOS)
    height = image.height + 120 + 20 * len(lines)
    canvas = Image.new("RGB", (max(760, image.width), height), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), title[:120], fill=(245, 245, 245))
    canvas.paste(image, (12, 50))
    y = image.height + 62
    for line in lines:
        draw.text((16, y), line[:150], fill=(215, 215, 220))
        y += 20
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG")


def render_case_proof(
    query_image: str | Path, out: Path, gate: dict[str, Any], summary: str,
) -> str:
    artifact = gate.get("proof_artifact")
    metrics = {"tier": gate["tier"], "candidate": gate.get("candidate_id"),
               "lat": gate.get("lat"), "lon": gate.get("lon"),
               "summary": summary[:70]}
    if isinstance(artifact, str) and Path(artifact).is_file():
        try:
            render_proof(query_image, artifact, out, f"{gate['tier']} proof", metrics)
            return str(out)
        except (OSError, ValueError) as exc:
            logger.debug("proof render failed for %s; summary sheet: %s", artifact, exc)
    lines = [f"{key}: {value}" for key, value in metrics.items()]
    _summary_sheet(Path(query_image), out, f"{gate['tier']} proof", lines)
    return str(out)


def _matched_paths(trace: list[dict[str, Any]]) -> set[str]:
    seen: set[str] = set()
    for entry in trace:
        if entry.get("action") != "match":
            continue
        result = entry.get("result")
        if not isinstance(result, dict):
            continue
        for row in result.get("ranking") or ():
            if isinstance(row, dict) and isinstance(row.get("path"), str):
                seen.add(str(Path(row["path"]).resolve()))
        if isinstance(result.get("artifact_image"), str):
            seen.add(str(Path(result["artifact_image"]).resolve()))
    return seen


def _append_trace(
    trace: list[dict[str, Any]], action: str, args: dict[str, Any],
    thought: str, res: Any,
) -> None:
    trace.append({
        "step": len(trace),
        "thought": thought,
        "action": action,
        "args": args,
        "ok": bool(res.ok),
        "result": res.to_dict(),
    })


def _failed_street_cids(trace: list[dict[str, Any]]) -> set[str]:
    return {
        str((entry.get("args") or {}).get("candidate_id") or "")
        for entry in trace
        if entry.get("action") == "street" and not entry.get("ok") and isinstance(entry.get("args"), dict)
    }


def _top_unverified(
    board: Board, trace: list[dict[str, Any]], limit: int = 1, min_quality: int = 0,
) -> list[Candidate]:
    matched_cids = {
        str((entry.get("args") or {}).get("candidate_id") or "")
        for entry in trace
        if entry.get("action") == "match" and isinstance(entry.get("args"), dict)
    }
    failed_street = _failed_street_cids(trace)
    priors = turn0_priors(board)
    active = [
        c for c in board.candidates.values()
        if c.status != "excluded" and c.id not in matched_cids and anchor_quality(c) >= min_quality
    ]
    active.sort(
        key=lambda c: (
            not c.id.startswith("p"),
            anchor_quality(c),
            c.id not in failed_street,
            len(c.evidence),
            prior_proximity_score(c, priors),
            c.probability_share,
        ),
        reverse=True,
    )
    return active[:limit]


MAX_AUTO_VERIFY_CANDS = 2
MAX_RIVAL_PROBES = 2


def _tools_allowed(ctx: ToolContext, *names: str) -> bool:
    return ctx.allowed_tools is None or all(name in ctx.allowed_tools for name in names)


def _match_is_bound_rival(entry: dict[str, Any], rival: Candidate) -> bool:
    res = entry.get("result")
    return (
        isinstance(res, dict)
        and not res.get("error")
        and bool(res.get("ranking"))
        and not res.get("same_image_match")
        and _bound_match(res, rival)
    )


def _rival_candidates(
    board: Board, trace: list[dict[str, Any]], ctx: ToolContext, winner: Candidate,
) -> list[Candidate]:
    matched_cids = {
        str((e.get("args") or {}).get("candidate_id") or "")
        for e in trace
        if e.get("action") == "match" and isinstance(e.get("args"), dict)
    }
    failed_street = _failed_street_cids(trace)
    rivals = [
        c for c in board.candidates.values()
        if c.status != "excluded"
        and c.id != winner.id
        and c.id not in matched_cids
        and geo_math.distance_m(c.lat, c.lon, winner.lat, winner.lon) > NEAR_M
    ]
    rivals.sort(
        key=lambda c: (
            bool(ctx.candidate_views.get(c.id)),
            not c.id.startswith("p"),
            c.id not in failed_street,
            anchor_quality(c),
            c.probability_share,
        ),
        reverse=True,
    )
    return rivals[:MAX_RIVAL_PROBES]


def _probe_rival(
    rival: Candidate, trace: list[dict[str, Any]], ctx: ToolContext, seen: set[str],
) -> tuple[bool, bool]:
    staged = [
        p for p in ctx.candidate_views.get(rival.id, ())
        if Path(p).is_file() and str(Path(p).resolve()) not in seen
    ]
    if staged:
        args = {"candidate_id": rival.id, "query_image": "query", "candidate_images": staged[:12]}
        try:
            res = run_match(args, ctx)
        except (OSError, ValueError, RuntimeError, LookupError) as exc:
            logger.debug("auto_verify rival match failed for %s: %s", rival.id, exc)
            return False, False
        _append_trace(trace, "match", args, "auto-verify rival control on staged views", res)
        return True, _match_is_bound_rival(trace[-1], rival)
    if not _tools_allowed(ctx, "street"):
        return False, False
    did_street, _ = _try_street_match(rival, trace, ctx)
    bound = bool(trace) and trace[-1].get("action") == "match" and _match_is_bound_rival(trace[-1], rival)
    return did_street, bound


def verify_rival_control(
    board: Board, trace: list[dict[str, Any]], ctx: ToolContext | None,
    intake: dict[str, Any] | None = None,
) -> bool:
    """Run one bounded rival match when rival_control_missing is the sole blocker."""
    if ctx is None or not _tools_allowed(ctx, "match") or expired(current_deadline()):
        return False
    evidence = with_intake_ocr(trace, intake)
    locked = [
        c for c in board.candidates.values()
        if c.status != "excluded" and _match_proof(trace, c)[0]
    ]
    if len(locked) != 1:
        return False
    winner = locked[0]
    ledger = build_evidence_ledger(board, evidence, winner.id)
    if ledger.get("blockers") != ["rival_control_missing"]:
        return False
    seen = _matched_paths(trace)
    changed = False
    for rival in _rival_candidates(board, trace, ctx, winner):
        if expired(current_deadline()):
            break
        probed, bound = _probe_rival(rival, trace, ctx, seen)
        changed = changed or probed
        if bound:
            return True
    return changed


def _match_staged_views(
    board: Board, trace: list[dict[str, Any]], ctx: ToolContext, seen: set[str],
) -> tuple[bool, bool]:
    if not _tools_allowed(ctx, "match") or expired(current_deadline()):
        return False, False
    changed = False
    candidates: list[tuple[Candidate, list[str]]] = []
    for cid, paths in ctx.candidate_views.items():
        cand = board.candidates.get(cid)
        if cand is None or cand.status == "excluded":
            continue
        unmatched = [p for p in paths if Path(p).is_file() and str(Path(p).resolve()) not in seen]
        if unmatched:
            candidates.append((cand, unmatched))
    # Prioritize h* anchors, strong visual hits (prob=1.0), and multi-view staged pins.
    candidates.sort(
        key=lambda item: (
            not item[0].id.startswith("p"),
            anchor_quality(item[0]),
            item[0].probability_share,
            len(item[0].evidence),
            len(item[1]),
        ),
        reverse=True,
    )
    for cand, unmatched in candidates[:MAX_AUTO_VERIFY_CANDS]:
        if expired(current_deadline()):
            break
        args = {"candidate_id": cand.id, "query_image": "query", "candidate_images": unmatched[:12]}
        try:
            res = run_match(args, ctx)
        except (OSError, ValueError, RuntimeError, LookupError) as exc:
            logger.debug("auto_verify trailing match failed for %s: %s", cand.id, exc)
            continue
        _append_trace(trace, "match", args, "auto-verify staged street views", res)
        changed = True
        if _match_proof(trace[-1:], cand)[0]:
            return changed, True
    return changed, False


def _try_street_match(
    cand: Candidate, trace: list[dict[str, Any]], ctx: ToolContext,
) -> tuple[bool, int]:
    if not _tools_allowed(ctx, "street", "match") or expired(current_deadline()):
        return False, 0
    s_args = {"candidate_id": cand.id, "lat": cand.lat, "lon": cand.lon,
              "radius_m": 150.0, "max_views": 6}
    try:
        s_res = run_street(s_args, ctx)
    except (OSError, ValueError, RuntimeError, LookupError) as exc:
        logger.debug("auto_verify street failed for %s: %s", cand.id, exc)
        return False, 0
    _append_trace(trace, "street", s_args, "auto-verify top unverified anchor", s_res)
    if not s_res.ok or expired(current_deadline()):
        return True, 0
    m_args = {"candidate_id": cand.id, "query_image": "query"}
    try:
        m_res = run_match(m_args, ctx)
    except (OSError, ValueError, RuntimeError, LookupError) as exc:
        logger.debug("auto_verify match failed for %s: %s", cand.id, exc)
        return True, 0
    _append_trace(trace, "match", m_args, "auto-verify matched street views", m_res)
    return True, int((m_res.payload or {}).get("inliers") or 0)


def _try_offstreet_commons(
    cand: Candidate, trace: list[dict[str, Any]], ctx: ToolContext,
) -> bool:
    if not _tools_allowed(ctx, "offstreet", "match") or expired(current_deadline()):
        return False
    o_args = {
        "candidate_id": cand.id, "lat": cand.lat, "lon": cand.lon,
        "radius_m": 250.0, "sources": ["commons"],
    }
    try:
        o_res = run_offstreet(o_args, ctx)
    except (OSError, ValueError, RuntimeError, LookupError) as exc:
        logger.debug("auto_verify offstreet failed for %s: %s", cand.id, exc)
        return False
    _append_trace(trace, "offstreet", o_args, "auto-verify wikimedia_coords via commons", o_res)
    if not o_res.ok or expired(current_deadline()):
        return True
    m_args = {"candidate_id": cand.id, "query_image": "query"}
    try:
        m_res = run_match(m_args, ctx)
    except (OSError, ValueError, RuntimeError, LookupError) as exc:
        logger.debug("auto_verify offstreet match failed for %s: %s", cand.id, exc)
        return True
    _append_trace(trace, "match", m_args, "auto-verify matched commons view", m_res)
    return True


def _ground_top_unverified(
    board: Board, trace: list[dict[str, Any]], ctx: ToolContext, min_quality: int = 0,
) -> bool:
    if expired(current_deadline()):
        return False
    changed = False
    for cand in _top_unverified(board, trace, limit=1, min_quality=min_quality):
        if expired(current_deadline()):
            break
        did_street, inliers = _try_street_match(cand, trace, ctx)
        changed = changed or did_street
        if anchor_quality(cand) >= 2 and inliers < 12:
            if _try_offstreet_commons(cand, trace, ctx):
                changed = True
    return changed


def verify_unmatched_or_top_pin(
    board: Board, trace: list[dict[str, Any]], ctx: ToolContext,
) -> bool:
    """Match trailing walk/street views, or run bounded street+match on unverified anchors."""
    if any(
        c.status == "confirmed" or _match_proof(trace, c)[0]
        for c in board.candidates.values() if c.status != "excluded"
    ):
        return verify_rival_control(board, trace, ctx)
    changed, locked = _match_staged_views(board, trace, ctx, _matched_paths(trace))
    if locked:
        return verify_rival_control(board, trace, ctx) or changed
    if any(entry.get("action") == "match" for entry in trace):
        return _ground_top_unverified(board, trace, ctx, min_quality=1) or changed
    return _ground_top_unverified(board, trace, ctx) or changed
