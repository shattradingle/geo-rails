"""Deterministic post-loop close-in street-view VPR + geometry spot-snapper.

When the detective loop lands on a neighbourhood-level RING candidate (often
120-250 m from the exact camera position), this pass probes a bounded 5-point
street-view cross around the candidate, ranks deduplicated views with the same
VPR + geometric matcher, and optionally takes two +/-45 m micro-steps along the
winning heading. Coordinates are only refined on strong geometric/visual gain,
and CONFIRMED is still granted exclusively by enforce_proof_gate.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import _spot_snap_beam as snap_beam
from . import _spot_snap_stage2 as stage2
from . import geo_math, match, street_api
from ._detective_gate import CONFIRMED, enforce_proof_gate, visual_lock_ok
from ._detective_tools_base import ToolContext
from ._img_dup import detect_same_image
from ._match_mask import prepare_match_query
from ._snap_consensus import consensus_pick
from ._street_render import next_seq, stage_views
from .board import Board, Candidate

logger = logging.getLogger(__name__)

RING_RADIUS_M = 110.0
RING_FETCH_RADIUS_M = 65.0
MICRO_STEP_M = 45.0
MICRO_FETCH_RADIUS_M = 40.0
DEDUP_M = 18.0
CONSENSUS_TOP_K = 12
MAX_SNAP_M = 280.0
RING_BEARINGS = (0.0, 90.0, 180.0, 270.0)
RING_HEADINGS = (0.0, 90.0, 180.0, 270.0)
MICRO_HEADINGS = (0.0, 60.0, 120.0, 180.0, 240.0, 300.0)
FETCH_WORKERS = 3


@dataclass(frozen=True)
class SnapView:
    path: str
    lat: float
    lon: float
    heading: float
    panoid: str | None


@dataclass(frozen=True)
class SnapWinner:
    view: SnapView
    inliers: int
    vpr_sim: float
    score: float
    decision: str

    @property
    def rank_key(self) -> tuple[bool, int, float, float]:
        return (self.decision in {"LOCK", "CONFIRMED"}, self.inliers, self.vpr_sim, self.score)


def _eligible(cand: Candidate) -> bool:
    if not cand.id.startswith("p"):
        return True
    non_prior = any("turn0" not in str(ev).lower() for ev in cand.evidence)
    return non_prior or cand.vpr_sim >= 0.45 or cand.inliers >= 6


def _default_fetch(
    lat: float, lon: float, out_dir: Path, headings: tuple[float, ...],
    radius_m: float, seq: int,
) -> list[dict[str, Any]]:
    return stage_views(
        out_dir, f"_snap{seq:02d}", f"snap{seq:02d}_",
        lambda stage: street_api.fetch_street_views(
            lat, lon, stage, headings=headings, radius_m=radius_m,
            sources=("gsv", "lookaround", "streetside", "panoramax", "kartaview", "commons")),
    )


def _parse_snap_row(row: dict[str, Any]) -> SnapView | None:
    if row.get("status") != "ok":
        return None
    path = str(row.get("path") or "")
    if not path or not Path(path).is_file():
        return None
    raw_lat, raw_lon = row.get("lat"), row.get("lon")
    if isinstance(raw_lat, bool) or isinstance(raw_lon, bool) or raw_lat is None or raw_lon is None:
        return None
    try:
        lat, lon = float(raw_lat), float(raw_lon)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    panoid = str(row["panoid"]) if row.get("panoid") else None
    try:
        heading = float(row.get("heading") or 0.0)
    except (TypeError, ValueError):
        heading = 0.0
    return SnapView(
        path=str(Path(path).resolve()), lat=lat, lon=lon,
        heading=heading if math.isfinite(heading) else 0.0, panoid=panoid,
    )


def _dedupe_batch(
    batch: list[dict[str, Any]],
    seen_panos: set[str],
    seen_coords: list[tuple[float, float]],
) -> list[SnapView]:
    views = [v for row in batch if (v := _parse_snap_row(row)) is not None]
    if not views:
        return []
    first = views[0]
    if first.panoid and first.panoid in seen_panos:
        return []
    if any(geo_math.distance_m(first.lat, first.lon, a, b) < DEDUP_M for a, b in seen_coords):
        return []
    if first.panoid:
        seen_panos.add(first.panoid)
    seen_coords.append((first.lat, first.lon))
    return views


def _collect_views(
    probes: list[tuple[float, float]], out_dir: Path,
    headings: tuple[float, ...], radius_m: float,
    fetch_fn: Callable[..., list[dict[str, Any]]],
    seen_panos: set[str], seen_coords: list[tuple[float, float]],
) -> list[SnapView]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_seq = next_seq(out_dir, "snap")

    def _one(idx: int, pt: tuple[float, float]) -> list[dict[str, Any]]:
        try:
            return fetch_fn(pt[0], pt[1], out_dir, headings, radius_m, base_seq + idx)
        except (OSError, ValueError, RuntimeError, street_api.StreetApiError) as exc:
            logger.debug("spot_snap probe %.5f,%.5f failed: %s", pt[0], pt[1], exc)
            return []

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        raw_batches = [f.result() for f in [pool.submit(_one, i, pt) for i, pt in enumerate(probes)]]
    collected: list[SnapView] = []
    for batch in raw_batches:
        collected.extend(_dedupe_batch(batch, seen_panos, seen_coords))
    return collected


def _winner_row(row: Any, by_path: dict[str, SnapView]) -> SnapWinner | None:
    if not isinstance(row, dict):
        return None
    raw_path = row.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        return None
    view = by_path.get(str(Path(raw_path).resolve()))
    if view is None:
        return None
    try:
        inliers = max(0, int(row.get("inliers") or 0))
        vpr_sim = float(row.get("dinov2_sim") or 0.0)
        score = float(row.get("combined_score") or 0.0)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(vpr_sim) and math.isfinite(score)):
        return None
    decision = str(row.get("decision") or "ABSTAIN")
    return SnapWinner(view, inliers, vpr_sim, score, decision)


def _rank_winners(
    query: Path, views: list[SnapView], timeout: float,
    rank_fn: Callable[..., list[dict[str, Any]]], limit: int = 1,
) -> list[SnapWinner]:
    if not views or limit < 1:
        return []
    by_path = {v.path: v for v in views}
    ranking = rank_fn(query, list(by_path), timeout=timeout)
    if not ranking:
        return []
    return [
        w for row in ranking[:limit] if (w := _winner_row(row, by_path)) is not None
    ]


def _rank_views(
    query: Path, views: list[SnapView], timeout: float,
    rank_fn: Callable[..., list[dict[str, Any]]],
) -> SnapWinner | None:
    winners = _rank_winners(query, views, timeout, rank_fn, CONSENSUS_TOP_K)
    return consensus_pick(winners)


def _should_snap(cand: Candidate, winner: SnapWinner) -> bool:
    dist = geo_math.distance_m(cand.lat, cand.lon, winner.view.lat, winner.view.lon)
    if not math.isfinite(dist) or dist > MAX_SNAP_M:
        return False
    if winner.inliers >= 30 and winner.vpr_sim >= 0.42:
        return True
    if winner.decision == "ABSTAIN":
        return False
    if winner.decision in {"LOCK", "STRONG", "CONFIRMED"} and winner.inliers >= 12:
        return True
    return (
        winner.decision == "PLAUSIBLE"
        and winner.inliers >= 15
        and winner.vpr_sim >= max(0.45, cand.vpr_sim + 0.05)
    )


def _run_micro_step(
    query: Path, winner: SnapWinner, out_dir: Path, timeout: float,
    fetcher: Callable[..., list[dict[str, Any]]],
    ranker: Callable[..., list[dict[str, Any]]],
    seen_panos: set[str], seen_coords: list[tuple[float, float]],
) -> tuple[SnapWinner, int]:
    micro_probes = [
        geo_math.step_along_bearing(winner.view.lat, winner.view.lon, winner.view.heading, MICRO_STEP_M),
        geo_math.step_along_bearing(
            winner.view.lat, winner.view.lon, (winner.view.heading + 180.0) % 360.0, MICRO_STEP_M,
        ),
    ]
    micro_views = _collect_views(
        micro_probes, out_dir, MICRO_HEADINGS, MICRO_FETCH_RADIUS_M,
        fetcher, seen_panos, seen_coords,
    )
    if not micro_views:
        return winner, 0
    try:
        micro_win = _rank_views(query, micro_views, timeout, ranker)
    except (OSError, ValueError, RuntimeError, LookupError) as exc:
        logger.debug("spot_snap micro rank failed: %s", exc)
        return winner, len(micro_views)
    if micro_win is not None and micro_win.rank_key > winner.rank_key:
        return micro_win, len(micro_views)
    return winner, len(micro_views)


def _apply_snap(
    board: Board, trace: list[dict[str, Any]], cand: Candidate,
    query: Path, winner: SnapWinner, total_views: int,
) -> dict[str, Any]:
    shift_m = geo_math.distance_m(cand.lat, cand.lon, winner.view.lat, winner.view.lon)
    dup = detect_same_image(query, winner.view.path, dinov2_sim=winner.vpr_sim)
    same_image = bool(dup["same_image_match"])
    if same_image:
        board.record_evidence(
            cand.id, "same_image_copy", float(winner.inliers), winner.view.path,
            f"spot_snap same_image_copy ({dup['same_image_reason']})",
        )
    else:
        board.refine_location(cand.id, winner.view.lat, winner.view.lon)
        board.record_evidence(
            cand.id, "match_inliers", float(winner.inliers), winner.view.path,
            f"spot_snap {winner.decision}",
        )
        board.record_evidence(
            cand.id, "match_vpr_similarity", float(winner.vpr_sim), winner.view.path,
            "spot_snap VPR",
        )
    trace.append({
        "step": len(trace),
        "thought": "deterministic close-in spot snap",
        "action": "match",
        "args": {"candidate_id": cand.id, "query_image": str(query), "source": "spot_snap"},
        "ok": winner.decision != "ABSTAIN" and not same_image,
        "result": {
            "candidate_id": cand.id,
            "decision": winner.decision,
            "inliers": winner.inliers,
            "score": round(winner.score, 4),
            "vpr_sim": round(winner.vpr_sim, 4),
            "artifact_image": winner.view.path,
            "view_lat": winner.view.lat,
            "view_lon": winner.view.lon,
            "lat": winner.view.lat,
            "lon": winner.view.lon,
            **dup,
        },
    })
    locked = (not same_image) and visual_lock_ok(winner.inliers, winner.decision, winner.vpr_sim)
    return {
        "ran": True, "snapped": not same_image, "candidate_id": cand.id,
        "views": total_views, "shift_m": 0.0 if same_image else round(shift_m, 1),
        "inliers": winner.inliers, "vpr_sim": round(winner.vpr_sim, 4),
        "decision": winner.decision, "locked": locked,
        "lat": cand.lat, "lon": cand.lon,
        **dup,
    }


def maybe_spot_snap(
    board: Board,
    trace: list[dict[str, Any]],
    ctx: ToolContext,
    proposed_id: str | None,
    proposed_tier: str,
    *,
    fetch_fn: Callable[..., list[dict[str, Any]]] | None = None,
    rank_fn: Callable[..., list[dict[str, Any]]] | None = None,
    stage2_fetch_fn: Callable[..., list[dict[str, Any]]] | None = None,
    vlm_fn: Callable[[Path, list[str], float], Any] | None = None,
) -> dict[str, Any]:
    """Run bounded close-in street-view VPR snap if the winner is not yet CONFIRMED."""
    gate = enforce_proof_gate(board, trace, proposed_id, proposed_tier)
    if gate["tier"] == CONFIRMED:
        return {"ran": False, "snapped": False, "reason": "already_confirmed"}
    cand_id = gate.get("candidate_id")
    cand = board.candidates.get(cand_id) if isinstance(cand_id, str) else None
    if cand is None:
        return {"ran": False, "snapped": False, "reason": "no_candidate"}
    if not trace and not _eligible(cand):
        return {"ran": False, "snapped": False, "reason": "uninvestigated_prior"}

    fetcher = fetch_fn or _default_fetch
    ranker = rank_fn or match.rank_candidates
    out_dir = ctx.out_dir / "spot_snap"
    query = prepare_match_query(ctx.query_image, ctx.out_dir, auto_mask=True)
    seen_panos: set[str] = set()
    seen_coords: list[tuple[float, float]] = []

    probes = [(cand.lat, cand.lon)] + [geo_math.step_along_bearing(cand.lat, cand.lon, b, RING_RADIUS_M) for b in RING_BEARINGS]
    hooks = stage2.Stage2Hooks(_collect_views, _rank_winners, _should_snap, _apply_snap)
    def _empty(n: int) -> stage2.Stage2Pass:
        w = SnapWinner(SnapView(str(query), cand.lat, cand.lon, 0.0, None), 0, 0.0, 0.0, "ABSTAIN")
        return stage2.Stage2Pass(board, trace, cand, w, query, out_dir, ctx.timeout, n, fetcher, stage2_fetch_fn, ranker, vlm_fn, seen_panos, seen_coords)
    views = _collect_views(probes, out_dir, RING_HEADINGS, RING_FETCH_RADIUS_M, fetcher, seen_panos, seen_coords)
    if not views:
        beam_or = snap_beam.beam_or_reason(_empty(0), hooks, "no_street_coverage")
        return beam_or if beam_or.get("snapped") else (stage2.try_offstreet_upgrade(_empty(0), hooks) or beam_or)
    try:
        winner = _rank_views(query, views, ctx.timeout, ranker)
    except (OSError, ValueError, RuntimeError, LookupError) as exc:
        logger.warning("spot_snap rank failed: %s: %s", type(exc).__name__, exc)
        return {"ran": True, "snapped": False, "reason": f"rank_error: {type(exc).__name__}"}
    if winner is None:
        return snap_beam.beam_or_reason(_empty(len(views)), hooks, "empty_ranking")
    total_views = len(views)
    if (winner.inliers >= 6 or winner.vpr_sim >= 0.50) and winner.decision not in {"LOCK", "CONFIRMED"} and winner.inliers < 25:
        winner, micro_count = _run_micro_step(query, winner, out_dir, ctx.timeout, fetcher, ranker, seen_panos, seen_coords)
        total_views += micro_count
    winner, total_views = snap_beam.maybe_zoom_lock(
        winner, total_views, query, out_dir, ctx.timeout, _parse_snap_row, ranker, _rank_winners, fetch_fn is None)
    pass_ctx = stage2.Stage2Pass(
        board, trace, cand, winner, query, out_dir, ctx.timeout, total_views,
        fetch_fn=fetch_fn, stage2_fetch_fn=stage2_fetch_fn, rank_fn=ranker,
        vlm_fn=vlm_fn, seen_panos=seen_panos, seen_coords=seen_coords)
    if not _should_snap(cand, winner):
        return stage2.retry_or_below(pass_ctx, hooks)
    snapped = _apply_snap(board, trace, cand, query, winner, total_views)
    return snapped if snapped.get("locked") else (stage2.try_offstreet_upgrade(pass_ctx, hooks, current=snapped) or snapped)
