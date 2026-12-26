"""Street-view and visual-match tools, including contact sheets for the LLM."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from . import geo_math, match, street_api
from ._detective_tools_base import (
    QUERY_ALIASES,
    StreetCacheEntry,
    ToolContext,
    ToolResult,
    _integer,
    _number,
    _str_list,
    _text,
    fill_candidate_coords,
    is_query_artifact,
    resolve_image,
)
from ._img_dup import detect_same_image
from ._match_mask import prepare_match_query
from ._sheets import contact_sheet
from ._street_render import next_seq, stage_views
from ._street_walk import StreetWalkArgs, parse_street_walk, run_street_walk
from ._visual_types import (
    MatchArgs,
    MatchOutcome,
    StreetArgs,
    cached_street,
    candidate_near,
    fetch_street_with_fallback,
    maybe_refine_matched_coords,
    resolve_match_candidates,
)

__all__ = ["ACTIONS", "StreetWalkArgs", "parse_street_walk", "run",
           "run_match", "run_street", "run_street_walk"]

logger = logging.getLogger(__name__)
ACTIONS = frozenset({"street", "match", "street_walk"})
STREET_REUSE_M = 25.0
ESCALATION_PITCH, ESCALATION_FOV = -12.0, 60.0
ESCALATION_MIN, ESCALATION_MAX = 3, 20
STREET_NEXT_HINT = (
    "Call match with these candidate_images to verify geometrically before "
    "fetching more street views."
)
STREET_REUSE_HINT = (
    "Street views already fetched here — call match with these candidate_images "
    "(or crop the building/sign background as query_image) instead of "
    "re-fetching street views."
)


def parse_street(raw: dict[str, Any]) -> StreetArgs:
    cand = raw.get("candidate_id")
    if cand is not None and not isinstance(cand, str):
        raise ValueError("candidate_id must be text")
    return StreetArgs(_number(raw, "lat", lo=-90, hi=90),
                      _number(raw, "lon", lo=-180, hi=180),
                      _number(raw, "radius_m", lo=5.0, hi=3000.0, default=120.0),
                      _integer(raw, "max_views", lo=1, hi=12, default=6),
                      cand.strip() if isinstance(cand, str) else "",
                      _number(raw, "pitch", lo=-45.0, hi=45.0, default=0.0),
                      _number(raw, "fov", lo=20.0, hi=120.0, default=90.0))


def parse_match(raw: dict[str, Any]) -> MatchArgs:
    raw_images = raw.get("candidate_images")
    images = () if raw_images is None else tuple(_str_list(raw, "candidate_images"))
    cand_raw = raw.get("candidate_id")
    if cand_raw is not None and not isinstance(cand_raw, str):
        raise ValueError("candidate_id must be text")
    cand_id = cand_raw.strip() if isinstance(cand_raw, str) else ""
    if not images and not cand_id:
        raise ValueError("candidate_images must not be empty")
    timeout = _number(raw, "timeout", lo=1.0, hi=900.0, default=120.0)
    query = _text(raw, "query_image", "query")
    auto_mask = raw.get("auto_mask", _is_query_ref(query))
    if not isinstance(auto_mask, bool):
        raise TypeError("auto_mask must be true or false")
    return MatchArgs(query, images, cand_id, timeout, auto_mask)


def _stage_street_views(args: StreetArgs, out_dir: Path, seq: int,
                        lens: dict[str, float]) -> list[dict[str, Any]]:
    """Fetch into a private stage so repeated calls cannot clobber each other."""
    return stage_views(
        out_dir, f"_s{seq:02d}", f"s{seq:02d}_",
        lambda stage: street_api.fetch_street_views(
            args.lat, args.lon, stage,
            headings=(0, 60, 120, 180, 240, 300), radius_m=args.radius_m,
            **lens))


def _register_locations(ctx: ToolContext, views: list[dict[str, Any]]) -> None:
    for view in views:
        lat, lon = view.get("lat"), view.get("lon")
        if (view.get("status") == "ok" and isinstance(view.get("path"), str)
                and type(lat) in (float, int) and -90 <= lat <= 90
                and type(lon) in (float, int) and -180 <= lon <= 180):
            ctx.view_coords[str(Path(view["path"]).resolve())] = (lat, lon)


def _record_street(args: StreetArgs, ctx: ToolContext, cid: str,
                   views: list[dict[str, Any]], usable: list[Path],
                   used_radius: float) -> ToolResult:
    _register_locations(ctx, views)
    artifact: Path | None = None
    if usable:
        suffix = "" if (args.pitch, args.fov) == (0.0, 90.0) else (
            f"_p{args.pitch:.0f}_f{args.fov:.0f}")
        artifact = contact_sheet(usable[: args.max_views],
                                 ctx.out_dir / f"street_contact_sheet{suffix}.png")
        ctx.street_history.append(StreetCacheEntry(
            args.lat, args.lon, [str(path) for path in usable], args.pitch, args.fov))
    if not cid:
        from . import _wiki_leads
        cid, conflict = _wiki_leads.create_street_candidate(ctx, args.lat, args.lon)
    else:
        conflict = False
    if usable and cid:
        ctx.candidate_views[cid] = [str(path) for path in usable]
    if artifact and cid in ctx.board.candidates:
        ctx.board.record_evidence(cid, "street_views", float(len(usable)),
                                  str(artifact), f"{len(usable)} views inspected")
    slim = [{k: v[k] for k in ("source", "path", "lat", "lon", "heading", "status")}
            for v in views[: args.max_views]]
    payload: dict[str, Any] = {
        "candidate_id": cid, "views": slim, "count": len(views),
        "view_paths": [str(path) for path in usable[: args.max_views]]}
    if used_radius != args.radius_m:
        payload["effective_radius_m"] = used_radius
    if conflict:
        payload["hint"] = (
            f"Warning: {cid} ({args.lat:.3f},{args.lon:.3f}) conflicts with Turn-0 country priors; verify locally before discarding priors."
        )
    elif usable:
        payload["next_hint"] = STREET_NEXT_HINT
    else:
        payload["next_hint"] = "No usable views. Try another location or offstreet before match."
    payload["usable_count"] = len(usable)
    return ToolResult("street", bool(usable), payload,
                      (str(artifact),) if artifact else ())


def run_street(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_street(fill_candidate_coords(raw, ctx))
    cid = args.candidate_id or candidate_near(ctx, args.lat, args.lon)
    cached = cached_street(ctx, args.lat, args.lon, args.pitch, args.fov, STREET_REUSE_M)
    if cached:
        if cid:
            ctx.candidate_views.setdefault(cid, list(cached))
        return ToolResult("street", True, {
            "candidate_id": cid, "view_paths": cached, "count": len(cached),
            "reused_cache": True, "hint": STREET_REUSE_HINT,
            "next_hint": STREET_REUSE_HINT}, (cached[0],))
    out_dir = ctx.out_dir / "street"
    lens = {} if (args.pitch, args.fov) == (0.0, 90.0) else {
        "pitch": args.pitch, "fov": args.fov}
    views, used_radius = fetch_street_with_fallback(
        args, lambda s: _stage_street_views(s, out_dir, next_seq(out_dir, "s"), lens))
    usable = [Path(v["path"]) for v in views
              if v["status"] == "ok" and Path(v["path"]).is_file()]
    return _record_street(args, ctx, cid, views, usable, used_radius)


def _trim_ranking(ranking: list[dict[str, object]]) -> list[dict[str, object]]:
    keep = ("path", "dinov2_sim", "inliers", "combined_score", "decision", "error", "geometry_error")
    return [{key: row.get(key) for key in keep if key in row} for row in ranking[:6]]


SELF_MATCH_ERROR = (
    "query_image must be the original query photo or a crop from crops/, "
    "and candidate_images must be independent reference views"
)


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _query_rejection(query: Path, candidates: list[Path],
                     ctx: ToolContext) -> str | None:
    """Reject a query that is a candidate or a fetched view, which self-matches."""
    query = query.resolve()
    crops = (ctx.out_dir / "crops").resolve()
    fetched = ((ctx.out_dir / "street").resolve(),
               (ctx.out_dir / "street_walk").resolve(),
               (ctx.out_dir / "sat").resolve())
    if any(_under(query, root) for root in fetched):
        return SELF_MATCH_ERROR
    if query in candidates or any(is_query_artifact(path, ctx) for path in candidates):
        return SELF_MATCH_ERROR
    # The original photo is allowed wherever prepare_media stored it.
    if query != ctx.query_image.resolve() and not _under(query, crops):
        return SELF_MATCH_ERROR
    return None


def _outcome(ranking: list[dict[str, object]], fallback: str) -> MatchOutcome:
    top = ranking[0]
    raw_score = top.get("combined_score")
    raw_inliers = top.get("inliers")
    score = float(raw_score) if isinstance(raw_score, int | float) and not isinstance(raw_score, bool) else 0.0
    inliers = int(raw_inliers) if isinstance(raw_inliers, int | float) and not isinstance(raw_inliers, bool) else 0
    return MatchOutcome(
        ranking, inliers,
        str(top.get("decision") or "ABSTAIN"),
        str(top.get("path") or fallback), score,
    )


def _rank_key(outcome: MatchOutcome) -> tuple[bool, int, float]:
    return (outcome.decision == "LOCK", outcome.inliers, outcome.score)


def _best_crop(ctx: ToolContext) -> Path | None:
    root = ctx.out_dir / "crops"
    if not root.is_dir():
        return None
    crops = [path for path in root.iterdir()
             if path.is_file() and path.suffix.lower() == ".png"
             and "masked" not in path.name.lower()]
    return max(crops, key=lambda path: path.stat().st_mtime) if crops else None


def _is_query_ref(raw_image: str) -> bool:
    return Path(raw_image.strip()).name.lower() in QUERY_ALIASES


def _zoomed_views(ctx: ToolContext, cand: Any,
                  winner_path: str | None = None) -> list[Path]:
    coords = (ctx.view_coords.get(str(Path(winner_path).resolve()))
              if winner_path else None)
    if coords is None and cand is None:
        return []
    lat, lon = coords if coords is not None else (cand.lat, cand.lon)
    out_dir = ctx.out_dir / "street"
    seq = next_seq(out_dir, "z")
    try:
        views = stage_views(
            out_dir, f"_z{seq:02d}", f"z{seq:02d}_",
            lambda stage: street_api.fetch_street_views(
                lat, lon, stage,
                headings=(0, 60, 120, 180, 240, 300), radius_m=80.0,
                pitch=ESCALATION_PITCH, fov=ESCALATION_FOV))
    except (street_api.StreetApiError, OSError, ValueError) as exc:
        logger.warning("stage2 street fetch failed: %s: %s",
                       type(exc).__name__, exc)
        return []
    _register_locations(ctx, views)
    return [Path(view["path"]) for view in views
            if view.get("status") == "ok" and Path(view["path"]).is_file()]


def _escalate(args: MatchArgs, ctx: ToolContext, masked_query: Path,
              images: list[str], initial: MatchOutcome
              ) -> tuple[MatchOutcome | None, dict[str, Any]]:
    """Stage 2: zoomed/tilted street views against masked query and best crop."""
    cand = ctx.board.candidates.get(args.candidate_id)
    crop = _best_crop(ctx) if _is_query_ref(args.query_image) else None
    zoomed = _zoomed_views(ctx, cand, initial.artifact)
    if crop is None and not zoomed:
        return None, {}
    esc_images = [str(path) for path in zoomed] or list(images)
    queries: list[tuple[Path, str]] = []
    if crop is not None and crop.resolve() != masked_query.resolve():
        queries.append((crop, "crop"))
    queries.append((masked_query, "masked_query"))
    best: MatchOutcome | None = None
    for query, label in queries:
        try:
            ranking = match.rank_candidates(
                query, esc_images, timeout=args.timeout)
        except (OSError, ValueError, RuntimeError, LookupError) as exc:
            logger.warning("stage2 %s match failed: %s: %s",
                           label, type(exc).__name__, exc)
            continue
        outcome = _outcome(ranking, esc_images[0])
        if best is None or _rank_key(outcome) > _rank_key(best):
            best = outcome
    if best is None:
        return None, {}
    extra: dict[str, Any] = {
        "escalated": True,
        "stage1_inliers": initial.inliers,
        "escalation_note": (
            f"stage2 pitch={ESCALATION_PITCH:.0f} fov={ESCALATION_FOV:.0f} on "
            f"{len(zoomed)} tilted views; crop_query={bool(crop)}"
        ),
    }
    return best, extra


def _record_evidence(ctx: ToolContext, candidate_id: str,
                     outcome: MatchOutcome, *, same_image: bool = False,
                     same_reason: str | None = None) -> None:
    if candidate_id not in ctx.board.candidates:
        return
    if same_image:
        ctx.board.record_evidence(candidate_id, "same_image_copy",
                                  float(outcome.inliers), outcome.artifact,
                                  f"same_image_copy ({same_reason}) — not cross-view proof")
        return
    ctx.board.record_evidence(candidate_id, "match_inliers",
                              float(outcome.inliers), outcome.artifact,
                              f"match decision {outcome.decision}")
    similarity = float(outcome.ranking[0].get("dinov2_sim") or 0.0)
    ctx.board.record_evidence(candidate_id, "match_vpr_similarity", similarity,
                              outcome.artifact, "semantic similarity")
    maybe_refine_matched_coords(ctx, candidate_id, outcome)


def _check_duplicate(query: Path, winner: MatchOutcome, ctx: ToolContext) -> dict[str, Any]:
    top_sim = float(winner.ranking[0].get("dinov2_sim") or 0.0) if winner.ranking else 0.0
    dup = detect_same_image(query, winner.artifact, dinov2_sim=top_sim)
    if query != ctx.query_image.resolve() and not dup["same_image_match"]:
        # A renamed full-size copy can look different from the selected crop.
        original = detect_same_image(ctx.query_image, winner.artifact)
        if original["same_image_match"]:
            dup = original
    return dup


def run_match(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_match(raw)
    query = resolve_image(args.query_image, ctx).resolve()
    images, substituted = resolve_match_candidates(args, ctx)
    rejection = _query_rejection(query, [Path(image) for image in images], ctx)
    if rejection:
        return ToolResult("match", False, {"error": rejection}, ())
    # Mask only after the anti-self-match guard, so fetched views stay rejected.
    masked_query = prepare_match_query(query, ctx.out_dir, args.auto_mask)
    ranking = match.rank_candidates(masked_query, images, timeout=args.timeout)
    winner = _outcome(ranking, images[0])
    extra: dict[str, Any] = {"substituted_views": True} if substituted else {}
    if ESCALATION_MIN <= winner.inliers < ESCALATION_MAX and winner.decision != "LOCK":
        escalated, notes = _escalate(args, ctx, masked_query, images, winner)
        if notes:
            extra.update(notes)
        if escalated is not None and _rank_key(escalated) > _rank_key(winner):
            winner = escalated
        cand = ctx.board.candidates.get(args.candidate_id)
        if cand is not None and winner.decision != "LOCK" and winner.inliers < ESCALATION_MAX:
            extra["next_hint"] = (
                f"Still {winner.decision}/{winner.inliers} inliers: call street_walk "
                f"from {cand.lat:.5f},{cand.lon:.5f} along the road bearing with "
                "step_m about 30 to cover +/-30 m, then match those views."
            )
    coords = ctx.view_coords.get(str(Path(winner.artifact).resolve()))
    if coords is not None:
        extra["view_lat"], extra["view_lon"] = coords
        target = ctx.board.candidates.get(args.candidate_id)
        if target and geo_math.distance_m(target.lat, target.lon, *coords) > 1500:
            return ToolResult("match", False, extra, error="Reference is too far from this candidate")
    dup = _check_duplicate(query, winner, ctx)
    same_image = bool(dup["same_image_match"])
    if coords is not None or same_image:
        _record_evidence(ctx, args.candidate_id, winner,
                         same_image=same_image, same_reason=dup["same_image_reason"])
    else:
        extra["next_hint"] = "Unlocated reference. Compare against a geotagged view before using this pin."
    payload: dict[str, Any] = {
        "candidate_id": args.candidate_id, "decision": winner.decision,
        "inliers": winner.inliers, "score": winner.score,
        "ranking": _trim_ranking(winner.ranking), **extra, **dup,
    }
    if same_image:
        payload["next_hint"] = (
            "Matched reference appears to be an exact/near-duplicate copy of the "
            "query image; treat it as copy provenance, not independent geometric proof."
        )
    return ToolResult("match", winner.decision != "ABSTAIN" and not same_image, payload,
                      (winner.artifact,))


def run(action: str, raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if action == "street":
        return run_street(raw, ctx)
    if action == "match":
        return run_match(raw, ctx)
    if action == "street_walk":
        return run_street_walk(raw, ctx)
    raise ValueError(f"unknown visual action: {action!r}")
