"""Tool dispatcher for the detective LLM.

The heavy per-domain handlers live in sibling modules; this file owns the public
registry, the board-mutating actions, and the structured-error boundary.
"""

from __future__ import annotations

import re
import subprocess
from typing import Any

from ._detective_tools_base import (
    ERRORS,
    ExcludeArgs,
    FinishArgs,
    HypothesisArgs,
    ToolContext,
    ToolError,
    ToolResult,
    _number,
    _text,
    next_id,
    resolve_image,
    upsert_candidate,
)
from ._detective_tools_lookup import (
    run_crop,
    run_nominatim,
    run_ocr,
    run_prior,
    run_reverse,
    run_web_search,
)
from ._lookup_meta import run_meta_lookup

__all__ = [
    "ERRORS", "ExcludeArgs", "FinishArgs", "HypothesisArgs", "ToolContext",
    "ToolError", "ToolResult", "dispatch", "next_id", "resolve_image",
    "upsert_candidate",
]


def parse_exclude(raw: dict[str, Any]) -> ExcludeArgs:
    if not isinstance(raw.get("artifact"), str) or not raw["artifact"].strip():
        raise ValueError(
            "artifact must be non-blank text (pass the inspected filename, e.g. street_contact_sheet.png or sat_grid_*.png)"
        )
    return ExcludeArgs(_text(raw, "candidate_id"), _text(raw, "reason"),
                       _text(raw, "artifact"), _text(raw, "covers", "artifact view"))


def parse_hypothesis(raw: dict[str, Any]) -> HypothesisArgs:
    evidence = str(raw.get("evidence") or "")
    cand_id = raw.get("candidate_id")
    if cand_id is not None and (not isinstance(cand_id, str) or not cand_id.strip()):
        raise ValueError("candidate_id must be text")
    return HypothesisArgs(
        cand_id.strip() if isinstance(cand_id, str) else "",
        _text(raw, "label"),
        _number(raw, "lat", lo=-90.0, hi=90.0),
        _number(raw, "lon", lo=-180.0, hi=180.0),
        evidence,
    )


def parse_finish(raw: dict[str, Any]) -> FinishArgs:
    tier = _text(raw, "proposed_tier", "ABSTAIN").upper()
    if tier not in {"CONFIRMED", "RING", "ABSTAIN"}:
        raise ValueError(f"proposed_tier must be CONFIRMED/RING/ABSTAIN: {tier!r}")
    cand_id = raw.get("candidate_id")
    if cand_id is not None and (not isinstance(cand_id, str) or not cand_id.strip()):
        raise ValueError("candidate_id must be text or null")
    summary = str(raw.get("summary") or "")
    return FinishArgs(cand_id.strip() if isinstance(cand_id, str) else None,
                      summary, tier)


def run_exclude(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_exclude(raw)
    cand = ctx.board.candidates.get(args.candidate_id)
    if (
        cand is not None and cand.id.startswith("p")
        and any("turn0" in str(ev).lower() for ev in cand.evidence)
        and cand.vpr_sim == 0.0 and len(cand.evidence) <= 1
        and re.search(r"\b(?:sat|sat_grid|satellite)\b", args.reason, re.I)
        and "street" not in args.reason.lower()
    ):
        return ToolResult("exclude", False, {
            "candidate_id": args.candidate_id,
            "error": "Narrow sat_grid alone cannot exclude a regional Turn-0 hotspot; verify with street/reverse/overpass first.",
        })
    ctx.board.exclude_candidate(args.candidate_id, args.reason, args.artifact, args.covers)
    out: dict[str, Any] = {"candidate_id": args.candidate_id, "reason": args.reason}
    active_h = [c for c in ctx.board.candidates.values()
                if c.status != "excluded" and not c.id.startswith("p")]
    if args.candidate_id.startswith("h") and not active_h:
        out["next_hint"] = (
            "All h* anchors are now excluded; if only one street pin failed to match, "
            "add_hypothesis nearby rather than falling back to distant p* priors."
        )
    return ToolResult("exclude", True, out)


def run_add_hypothesis(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_hypothesis(raw)
    cid = upsert_candidate(ctx.board, args.label, args.lat, args.lon,
                           args.evidence, args.cand_id)
    if args.cand_id and args.cand_id in ctx.board.candidates:
        cid = args.cand_id
    return ToolResult("add_hypothesis", True, {"candidate_id": cid,
                                               "lat": args.lat, "lon": args.lon,
                                               "label": args.label})


def run_finish(raw: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    args = parse_finish(raw)
    return ToolResult("finish", True, {"candidate_id": args.candidate_id,
                                       "summary": args.summary,
                                       "proposed_tier": args.proposed_tier,
                                       "finished": True})


_SIMPLE = {
    "crop": run_crop, "ocr": run_ocr, "nominatim": run_nominatim,
    "reverse": run_reverse, "web_search": run_web_search,
    "meta_lookup": run_meta_lookup, "exclude": run_exclude,
    "add_hypothesis": run_add_hypothesis, "finish": run_finish,
}


_EXTRA_ERRORS = (LookupError, ArithmeticError, UnicodeError, subprocess.SubprocessError)


def dispatch(action: str, raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if not isinstance(raw, dict):
        return ToolResult(action or "unknown", False, {}, error="args must be an object")
    if ctx.allowed_tools is not None and action not in ctx.allowed_tools:
        return ToolResult(
            action or "unknown",
            False,
            {},
            error=f"tool disabled by config: {action}",
        )
    handler = _SIMPLE.get(action)
    try:
        if action in {"plonk", "geoclip"}:
            result = run_prior(raw, ctx, action)
        elif handler is not None:
            result = handler(raw, ctx)
        else:
            result = _dispatch_rare(action, raw, ctx)
    except (*ERRORS, *_EXTRA_ERRORS) as exc:
        return ToolResult(action, False, {}, error=f"{type(exc).__name__}: {exc}")
    if result.ok:
        ctx.executed_actions.add(action)
    return result


def _dispatch_rare(action: str, raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    """Geo/visual/scene handlers are imported lazily to keep this module cheap."""
    from . import scene_cues
    if action in scene_cues.ACTIONS:
        return scene_cues.run(action, raw, ctx)
    from . import _detective_tools_geo as geo
    if action in geo.ACTIONS:
        return geo.run(action, raw, ctx)
    from . import _detective_tools_offstreet as offstreet_tools
    if action in offstreet_tools.ACTIONS:
        return offstreet_tools.run(action, raw, ctx)
    from . import _detective_tools_advanced as adv_tools
    if action in adv_tools.ACTIONS:
        return adv_tools.run(action, raw, ctx)
    from . import _detective_tools_visual as visual
    if action in visual.ACTIONS:
        return visual.run(action, raw, ctx)
    from . import _detective_tools_v3 as v3_tools
    if action in v3_tools.ACTIONS:
        return v3_tools.run(action, raw, ctx)
    return ToolResult(action or "unknown", False, {}, error=f"unknown action: {action!r}")
