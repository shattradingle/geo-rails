"""Typed argument and outcome shapes shared by the visual detective tools."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import geo_math
from ._detective_tools_base import StreetCacheEntry, ToolContext, resolve_image

RURAL_FALLBACK_RADII = (1000.0, 3000.0)


@dataclass(frozen=True)
class StreetArgs:
    lat: float
    lon: float
    radius_m: float
    max_views: int
    candidate_id: str
    pitch: float = 0.0
    fov: float = 90.0


@dataclass(frozen=True)
class MatchArgs:
    query_image: str
    candidate_images: tuple[str, ...]
    candidate_id: str
    timeout: float
    auto_mask: bool


@dataclass(frozen=True)
class MatchOutcome:
    ranking: list[dict[str, object]]
    inliers: int
    decision: str
    artifact: str
    score: float


def fetch_street_with_fallback(
    args: StreetArgs, stage_fn: Any,
) -> tuple[list[dict[str, Any]], float]:
    """Retry wider rural snap radii only when the initial fetch has no usable views."""
    radii = [args.radius_m] + [r for r in RURAL_FALLBACK_RADII if r > args.radius_m]
    views: list[dict[str, Any]] = []
    used = args.radius_m
    for radius in radii:
        used = radius
        views = stage_fn(replace(args, radius_m=radius))
        if any(v.get("status") == "ok" and Path(str(v.get("path") or "")).is_file()
               for v in views):
            return views, used
    return views, used


def _nearby_staged_views(ctx: ToolContext, candidate_id: str) -> list[str]:
    """Share staged views with a nearby hypothesis created just before match."""
    cand = ctx.board.candidates.get(candidate_id)
    if cand is None:
        return []
    entries = [*ctx.street_history, *ctx.walk_history]
    for entry in entries:
        old_lat = entry.lat if hasattr(entry, "lat") else entry[0]
        old_lon = entry.lon if hasattr(entry, "lon") else entry[1]
        paths = entry.paths if hasattr(entry, "paths") else entry[2]
        if geo_math.distance_m(cand.lat, cand.lon, old_lat, old_lon) <= 400.0:
            existing = [str(Path(p).resolve()) for p in paths if Path(p).is_file()]
            if existing:
                return existing
    return []


def maybe_refine_matched_coords(ctx: ToolContext, candidate_id: str,
                                outcome: MatchOutcome) -> None:
    """Snap a strong/locked match from a noisy prior seed to the matched pano's coords."""
    if outcome.decision not in ("LOCK", "STRONG", "CONFIRMED") and outcome.inliers < 25:
        return
    cand = ctx.board.candidates.get(candidate_id)
    if cand is None:
        return
    coords = ctx.view_coords.get(str(Path(outcome.artifact).resolve()))
    if coords is None:
        return
    if geo_math.distance_m(cand.lat, cand.lon, coords[0], coords[1]) <= 1500.0:
        ctx.board.refine_location(candidate_id, coords[0], coords[1])


def resolve_match_candidates(
    args: MatchArgs, ctx: ToolContext,
) -> tuple[list[str], bool]:
    """Resolve explicit paths or fall back to cached candidate_views for candidate_id."""
    cached = [
        str(Path(path).resolve())
        for path in ctx.candidate_views.get(args.candidate_id, ())
        if Path(path).is_file()
    ] or _nearby_staged_views(ctx, args.candidate_id)
    if not args.candidate_images:
        if not cached:
            target = args.candidate_id or "<id>"
            raise ValueError(
                "candidate_images must not be empty; "
                f"call street(..., candidate_id={target!r}) first or pass explicit candidate_images"
            )
        return cached, True
    try:
        resolved = [str(resolve_image(path, ctx).resolve())
                    for path in args.candidate_images]
    except FileNotFoundError:
        if cached:
            return cached, True
        raise
    else:
        return resolved, False


def candidate_near(ctx: ToolContext, lat: float, lon: float) -> str:
    best = None
    for cand in ctx.board.candidates.values():
        if cand.status == "excluded":
            continue
        distance = abs(cand.lat - lat) + abs(cand.lon - lon)
        if distance < 0.002 and (best is None or distance < best[0]):
            best = (distance, cand.id)
    return best[1] if best else ""


def cached_street(ctx: ToolContext, lat: float, lon: float,
                  pitch: float, fov: float, reuse_m: float) -> list[str] | None:
    """Reuse recent views within reuse_m and identical lens to prevent repeat panos."""
    for entry in ctx.street_history:
        if isinstance(entry, StreetCacheEntry):
            old_lat, old_lon, paths = entry.lat, entry.lon, entry.paths
            old_pitch, old_fov = entry.pitch, entry.fov
        else:  # tolerate pre-v4 tuple entries written by older callers
            old_lat, old_lon, paths = entry
            old_pitch, old_fov = 0.0, 90.0
        lens_match = (old_pitch, old_fov) == (pitch, fov)
        near = geo_math.distance_m(lat, lon, old_lat, old_lon) <= reuse_m
        if paths and lens_match and near:
            return paths
    return None
