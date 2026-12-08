"""Bounded beam fallback and close-in facade zoom-lock for spot-snap."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import geo_math, street_api
from ._street_render import next_seq, stage_views
from .board import Candidate

BEAM_MAX = 3
PROBE_RADIUS_M = 110.0
HEADINGS = (0.0, 90.0, 180.0, 270.0)
ZOOM_FOV = 55.0
ZOOM_PITCH = -10.0


def beam_candidates(board: Any, trace: list[dict[str, Any]], primary: Candidate) -> list[Candidate]:
    """Return up to 3 distinct investigated alternatives when primary did not lock."""
    if not trace:
        return []
    alts: list[Candidate] = []
    for cand in board.candidates.values():
        if cand.id == primary.id or cand.status == "excluded":
            continue
        dist = geo_math.distance_m(primary.lat, primary.lon, cand.lat, cand.lon)
        if not math.isfinite(dist) or dist < 250.0:
            continue
        alts.append(cand)
    alts.sort(key=lambda c: (not c.id.startswith("p"), c.inliers, c.vpr_sim, c.probability_share), reverse=True)
    return alts[:BEAM_MAX]


def beam_fallback(run: Any, hooks: Any) -> tuple[dict[str, Any] | None, int]:
    """Probe up to 3 distinct investigated hypotheses via tight 3-point crosses."""
    from . import _spot_snap_stage2 as stage2

    extra_views = 0
    fetcher = run.fetch_fn or stage2.default_fetch
    budget = min(run.timeout, 25.0) if math.isfinite(run.timeout) and run.timeout > 0 else 12.0
    for alt in beam_candidates(run.board, run.trace, run.cand):
        if not (math.isfinite(alt.lat) and math.isfinite(alt.lon)):
            continue
        probes = [
            (alt.lat, alt.lon),
            geo_math.step_along_bearing(alt.lat, alt.lon, 0.0, PROBE_RADIUS_M),
            geo_math.step_along_bearing(alt.lat, alt.lon, 180.0, PROBE_RADIUS_M),
        ]
        try:
            views = hooks.collect_views(
                probes, run.out_dir, HEADINGS, 65.0, fetcher, run.seen_panos, run.seen_coords,
            )
        except (OSError, ValueError, RuntimeError, street_api.StreetApiError):
            continue
        extra_views += len(views)
        if not views:
            continue
        try:
            winners = hooks.rank_winners(run.query, views, budget, run.rank_fn, 1)
        except (OSError, ValueError, RuntimeError, LookupError):
            continue
        if winners and hooks.should_snap(alt, winners[0]):
            result = hooks.apply_snap(
                run.board, run.trace, alt, run.query, winners[0], run.total_views + extra_views,
            )
            result["stage"] = "beam"
            return result, extra_views
        if not alt.id.startswith("p") and (
            os_res := stage2.try_offstreet_upgrade(replace(run, cand=alt, total_views=run.total_views + extra_views), hooks)
        ):
            return os_res, extra_views
    return None, extra_views


def beam_or_reason(pass_ctx: Any, hooks: Any, reason: str) -> dict[str, Any]:
    """Run beam fallback when primary failed before ranking; else report reason."""
    beam_res, _ = beam_fallback(pass_ctx, hooks)
    return beam_res or {"ran": True, "snapped": False, "reason": reason, "views": pass_ctx.total_views}


def maybe_zoom_lock(
    winner: Any, total_views: int, query: Path, out_dir: Path, timeout: float,
    parse_row: Callable[[dict[str, Any]], Any],
    rank_fn: Callable[..., list[dict[str, Any]]],
    rank_winners: Callable[..., list[Any]],
    allow_live_zoom: bool,
) -> tuple[Any, int]:
    """Run zoom_lock only on live runs when winner is promising but not yet 25+ LOCK."""
    promising = winner.inliers >= 8 or winner.vpr_sim >= 0.45
    already_locked = winner.decision in {"STRONG", "LOCK", "CONFIRMED"} or (
        winner.inliers >= 25 and winner.vpr_sim >= 0.65
    )
    if not (allow_live_zoom and promising and not already_locked):
        return winner, total_views
    zoomed, z_views = zoom_lock(winner, query, out_dir, timeout, parse_row, rank_fn, rank_winners)
    total_views += z_views
    if zoomed.inliers < 25 and zoomed.inliers >= 16 and zoomed.vpr_sim >= 0.65:
        lvl, l_views = zoom_lock(
            zoomed, query, out_dir, timeout, parse_row, rank_fn, rank_winners, pitch=0.0,
        )
        total_views += l_views
        if lvl.rank_key > zoomed.rank_key:
            zoomed = lvl
    return zoomed, total_views


def zoom_lock(
    winner: Any, query: Path, out_dir: Path, timeout: float,
    parse_row: Callable[[dict[str, Any]], Any],
    rank_fn: Callable[..., list[dict[str, Any]]],
    rank_winners: Callable[..., list[Any]],
    *,
    pitch: float = ZOOM_PITCH,
) -> tuple[Any, int]:
    """Re-probe winning pano heading at fov=55 to upgrade 8-24 inliers into LOCK."""
    if not (math.isfinite(timeout) and timeout > 0):
        return winner, 0
    budget = min(timeout, 20.0)
    yaw = winner.view.heading
    headings = tuple(round((yaw + delta) % 360.0, 1) for delta in (-20.0, 0.0, 20.0))
    seq = next_seq(out_dir, "snapz")
    try:
        raw = stage_views(
            out_dir, f"_snapz{seq:02d}", f"snapz{seq:02d}_",
            lambda stage: street_api.fetch_street_views(
                winner.view.lat, winner.view.lon, stage,
                headings=headings, radius_m=40.0, pitch=pitch, fov=ZOOM_FOV),
        )
    except (OSError, ValueError, RuntimeError, street_api.StreetApiError):
        return winner, 0
    views = [v for row in raw if (v := parse_row(row)) is not None]
    if not views:
        return winner, 0
    try:
        ranked = rank_winners(query, views, budget, rank_fn, 1)
    except (OSError, ValueError, RuntimeError, LookupError):
        return winner, len(views)
    if ranked and ranked[0].rank_key > winner.rank_key:
        return ranked[0], len(views)
    return winner, len(views)
