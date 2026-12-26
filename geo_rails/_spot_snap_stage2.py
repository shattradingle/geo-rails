"""Stage 2 widened Panoramax/KartaView retry for spot-snap near misses.

Stage 1 searches only 65 m around a 110 m cross, so surveyed Panoramax/KartaView
imagery that sits 100-280 m off the candidate is never seen. Stage 2 re-probes
the diagonal ring with a 250 m fetch radius against free sources only and asks
a VLM to break a near-tie in the geometric ranking. The caller still applies
the unchanged inlier gates, so a VLM pick can never confirm a pin by itself.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _spot_snap_beam as beam
from . import geo_math, street_api
from ._street_render import stage_views
from .board import Candidate

if TYPE_CHECKING:
    from ._spot_snap import SnapView, SnapWinner

logger = logging.getLogger(__name__)

MIN_ERROR_M = 100.0
MAX_ERROR_M = 1500.0
MAX_NEAR_MISS_M = 280.0
FETCH_RADIUS_M = 250.0
PROBE_RADIUS_M = 160.0
PROBE_BEARINGS = (45.0, 135.0, 225.0, 315.0)
HEADINGS = (0.0, 90.0, 180.0, 270.0)
SOURCES = ("panoramax", "kartaview")
TIMEOUT_S = 30.0
TOP_K = 3
TIE_INLIER_DELTA = 2
TIE_VPR_DELTA = 0.03

VLM_PROMPT = (
    "Image 1 is the query photo. Images 2..N are street-level frames. Pick the "
    "ONE frame that shows the same physical place as image 1. Reply with JSON "
    'only: {"best_index": <0-based frame index>}; use -1 when none match. '
    "Never guess."
)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def eligible(cand: Candidate, miss_m: float) -> bool:
    """Stage 2 is only justified for a 100 m-1.5 km uncertainty, never wider."""
    radius = _finite(cand.error_radius_m)
    if radius is not None:
        return MIN_ERROR_M <= radius <= MAX_ERROR_M
    # No measured radius: only a near-miss view (100-280 m) can benefit, while
    # already-close and far-warp misses must stay rejected by the inlier gates.
    miss = _finite(miss_m)
    return miss is not None and MIN_ERROR_M <= miss <= MAX_NEAR_MISS_M


def _check_bounds(lat: float, lon: float, radius_m: float) -> None:
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError(f"stage2 lat/lon must be finite: {lat},{lon}")
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise ValueError(f"stage2 lat/lon out of range: {lat},{lon}")
    if not math.isfinite(radius_m) or not 0.0 < radius_m <= FETCH_RADIUS_M:
        raise ValueError(f"stage2 radius must be within 0..{FETCH_RADIUS_M}: {radius_m}")


def bounded_timeout(timeout: float) -> float:
    value = _finite(timeout)
    if value is None or value <= 0.0:
        raise ValueError(f"stage2 timeout must be finite and positive: {timeout}")
    return min(value, TIMEOUT_S)


def default_fetch(
    lat: float, lon: float, out_dir: Path, headings: tuple[float, ...],
    radius_m: float, seq: int,
) -> list[dict[str, Any]]:
    _check_bounds(lat, lon, radius_m)
    return stage_views(
        out_dir, f"_snapw{seq:02d}", f"snapw{seq:02d}_",
        lambda stage: street_api.fetch_street_views(
            lat, lon, stage, headings=headings, radius_m=radius_m, sources=SOURCES),
    )


def _gsv_fetch(
    lat: float, lon: float, out_dir: Path, headings: tuple[float, ...],
    radius_m: float, seq: int,
) -> list[dict[str, Any]]:
    _check_bounds(lat, lon, radius_m)
    return stage_views(
        out_dir, f"_snapg{seq:02d}", f"snapg{seq:02d}_",
        lambda stage: street_api.fetch_street_views(
            lat, lon, stage, headings=headings, radius_m=radius_m),
    )


def default_vlm(
    query: Path,
    view_paths: list[str],
    timeout: float,
    *,
    settings: Any = None,
    free_first: bool = True,
    call_budget: Any = None,
    strict_routing: bool = False,
) -> Any:
    """Vision tie-break reusing caller LLM settings when supplied."""
    from ._detective_llm import LlmSession, load_roles

    session = LlmSession(
        settings or load_roles(),
        "vision",
        free_first=free_first,
        timeout=timeout,
        call_budget=call_budget,
        strict_routing=strict_routing,
    )
    return session.ask_json(
        [{"role": "user", "content": VLM_PROMPT}],
        images=[str(query), *view_paths],
    )


def _is_tie(first: SnapWinner, second: SnapWinner) -> bool:
    return (
        first.decision == second.decision
        and abs(first.inliers - second.inliers) <= TIE_INLIER_DELTA
        and abs(first.vpr_sim - second.vpr_sim) <= TIE_VPR_DELTA
    )


def _vlm_choice(reply: Any, winners: list[SnapWinner]) -> SnapWinner | None:
    """Boundary parse: only a plain in-range int index is trusted."""
    if not isinstance(reply, dict):
        return None
    index = reply.get("best_index")
    if isinstance(index, bool) or not isinstance(index, int):
        return None
    if not 0 <= index < len(winners):
        return None
    return winners[index]


def tiebreak(
    winners: list[SnapWinner], query: Path,
    vlm_fn: Callable[[Path, list[str], float], Any] | None, timeout: float,
) -> list[SnapWinner]:
    """Move a VLM pick to the front only when the top two are geometrically tied."""
    if vlm_fn is None or len(winners) < 2 or not _is_tie(winners[0], winners[1]):
        return winners
    try:
        reply = vlm_fn(query, [w.view.path for w in winners], timeout)
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        logger.warning("spot_snap stage2 VLM failed: %s: %s", type(exc).__name__, exc)
        return winners
    picked = _vlm_choice(reply, winners)
    if picked is None:
        logger.debug("spot_snap stage2 VLM reply unusable: %r", reply)
        return winners
    return [picked, *(w for w in winners if w.view.path != picked.view.path)]


def below_threshold(winner: SnapWinner, total_views: int) -> dict[str, Any]:
    return {
        "ran": True, "snapped": False, "reason": "below_threshold",
        "views": total_views, "best_inliers": winner.inliers,
        "best_vpr_sim": round(winner.vpr_sim, 4), "decision": winner.decision,
    }


@dataclass(frozen=True)
class Stage2Pass:
    """Everything the widened pass needs from the stage-1 run."""

    board: Any
    trace: list[dict[str, Any]]
    cand: Candidate
    winner: SnapWinner
    query: Path
    out_dir: Path
    timeout: float
    total_views: int
    fetch_fn: Callable[..., list[dict[str, Any]]] | None
    stage2_fetch_fn: Callable[..., list[dict[str, Any]]] | None
    rank_fn: Callable[..., list[dict[str, Any]]]
    vlm_fn: Callable[[Path, list[str], float], Any] | None
    seen_panos: set[str]
    seen_coords: list[tuple[float, float]]


@dataclass(frozen=True)
class Stage2Hooks:
    """Stage-1 helpers the widened pass reuses; gates stay untouched."""

    collect_views: Callable[..., list[SnapView]]
    rank_winners: Callable[..., list[SnapWinner]]
    should_snap: Callable[[Candidate, SnapWinner], bool]
    apply_snap: Callable[..., dict[str, Any]]


def _rank_stage2_views(
    run: Stage2Pass, hooks: Stage2Hooks, views: list[SnapView], budget: float,
) -> dict[str, Any] | None:
    if not views:
        return None
    try:
        winners = hooks.rank_winners(run.query, views, budget, run.rank_fn, TOP_K)
    except (OSError, ValueError, RuntimeError, LookupError) as exc:
        logger.warning("spot_snap stage2 rank failed: %s: %s", type(exc).__name__, exc)
        return None
    ordered = tiebreak(winners, run.query, run.vlm_fn, budget)
    for winner in ordered:
        if hooks.should_snap(run.cand, winner):
            result = hooks.apply_snap(
                run.board, run.trace, run.cand, run.query, winner,
                run.total_views + len(views),
            )
            result["stage"] = 2
            return result
    return None


def offstreet_fetch(
    lat: float, lon: float, out_dir: Path, _headings: tuple[float, ...] = (0.0,),
    radius_m: float = 300.0, seq: int = 1,
) -> list[dict[str, Any]]:
    """Fetch Commons + Lookaround frames around an h* anchor when GSV cannot lock."""
    from . import offstreet

    return stage_views(
        out_dir, f"_snapo{seq:02d}", f"snapo{seq:02d}_",
        lambda stage: offstreet.fetch_offstreet_views(
            lat, lon, stage, sources=("commons", "lookaround"),
            radius_m=radius_m, max_per_source=4,
        ).get("views", []),
    )


def try_offstreet_upgrade(
    run: Stage2Pass, hooks: Stage2Hooks, current: dict[str, Any] | None = None,
    offstreet_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any] | None:
    """Check Commons/Lookaround around an h* anchor when GSV failed to LOCK."""
    from ._detective_gate import visual_lock_ok

    if run.cand.id.startswith("p") or (current and current.get("locked")):
        return None
    if offstreet_fn is None and (run.fetch_fn is not None or run.stage2_fetch_fn is not None):
        return None
    try:
        budget = bounded_timeout(run.timeout)
    except ValueError:
        return None
    try:
        views = hooks.collect_views(
            [(run.cand.lat, run.cand.lon)], run.out_dir, (0.0,), 300.0,
            offstreet_fn or offstreet_fetch, run.seen_panos, run.seen_coords,
        )
    except (OSError, ValueError, RuntimeError, LookupError):
        return None
    if not views:
        return None
    try:
        ranked = hooks.rank_winners(run.query, views, budget, run.rank_fn, 1)
    except (OSError, ValueError, RuntimeError, LookupError):
        return None
    if not ranked:
        return None
    winner = ranked[0]
    if not (visual_lock_ok(winner.inliers, winner.decision, winner.vpr_sim)
            or (current is None and hooks.should_snap(run.cand, winner))):
        return None
    result = hooks.apply_snap(
        run.board, run.trace, run.cand, run.query, winner, run.total_views + len(views),
    )
    result["stage"] = "offstreet"
    return result


def attempt(
    run: Stage2Pass, hooks: Stage2Hooks,
) -> tuple[dict[str, Any] | None, int]:
    """Run the widened pass; return (result or None, views fetched)."""
    if not eligible(run.cand, _miss_m(run)):
        return None, 0
    try:
        budget = bounded_timeout(run.timeout)
    except ValueError as exc:
        logger.warning("spot_snap stage2 skipped: %s", exc)
        return None, 0
    probes = [(run.cand.lat, run.cand.lon)] + [
        geo_math.step_along_bearing(run.cand.lat, run.cand.lon, bearing, PROBE_RADIUS_M)
        for bearing in PROBE_BEARINGS
    ]
    try:
        views = hooks.collect_views(
            probes, run.out_dir, HEADINGS, FETCH_RADIUS_M,
            run.stage2_fetch_fn or run.fetch_fn or default_fetch,
            run.seen_panos, run.seen_coords,
        )
    except (OSError, ValueError, RuntimeError, street_api.StreetApiError) as exc:
        logger.warning("spot_snap stage2 fetch failed: %s: %s", type(exc).__name__, exc)
        return None, 0
    res = _rank_stage2_views(run, hooks, views, budget)
    if res is not None:
        return res, len(views)
    total_extra = len(views)
    if run.stage2_fetch_fn is None and run.fetch_fn is None:
        try:
            gsv_views = hooks.collect_views(
                probes, run.out_dir, HEADINGS, FETCH_RADIUS_M,
                _gsv_fetch, run.seen_panos, run.seen_coords,
            )
        except (OSError, ValueError, RuntimeError, street_api.StreetApiError):
            gsv_views = []
        total_extra += len(gsv_views)
        if gsv_res := _rank_stage2_views(
            replace(run, total_views=run.total_views + len(views)), hooks, gsv_views, budget,
        ):
            return gsv_res, total_extra
    return None, total_extra


def _miss_m(run: Stage2Pass) -> float:
    return geo_math.distance_m(
        run.cand.lat, run.cand.lon, run.winner.view.lat, run.winner.view.lon,
    )


def retry_or_below(run: Stage2Pass, hooks: Stage2Hooks) -> dict[str, Any]:
    """Run the widened pass, bounded beam fallback, offstreet upgrade, then below-threshold."""
    vlm = run.vlm_fn
    if vlm is None and run.fetch_fn is None and run.stage2_fetch_fn is None:
        vlm = default_vlm
    widened = replace(run, vlm_fn=vlm)
    result, extra = attempt(widened, hooks)
    if result is not None:
        return result
    beam_res, beam_extra = beam.beam_fallback(replace(run, total_views=run.total_views + extra), hooks)
    if beam_res is not None:
        return beam_res
    if os_res := try_offstreet_upgrade(
        replace(run, total_views=run.total_views + extra + beam_extra), hooks,
    ):
        return os_res
    return below_threshold(run.winner, run.total_views + extra + beam_extra)
