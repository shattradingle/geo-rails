"""Walk a short series of Street View stops forward along a bearing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import geo_math, street_api
from ._detective_tools_base import (
    ToolContext,
    ToolResult,
    WalkCacheEntry,
    _number,
    upsert_candidate,
)
from ._sheets import contact_sheet
from ._street_render import next_seq, stage_views

STREET_WALK_RADIUS_M = 60.0
WALK_REUSE_M = 15.0
WALK_REUSE_DEG = 10.0
# Single-step walks stay re-stageable (v5 contract); multi-step repeats burned
# turns on p9_v8 and are the ones worth caching.
WALK_CACHE_MIN_STEPS = 2
STREET_WALK_NEXT_HINT = (
    "Walk stops are on the contact sheet. Call match with the best 1-2 "
    "candidate_images (use crop for the exact storefront) before walking further."
)


@dataclass(frozen=True)
class StreetWalkArgs:
    lat: float
    lon: float
    bearing_deg: float
    steps: int
    step_m: float
    headings: tuple[float, ...] | None
    pitch: float = 0.0
    fov: float = 90.0


@dataclass(frozen=True)
class WalkView:
    source: str
    path: str
    lat: float
    lon: float
    heading: float
    panoid: str | None
    status: str


def _clamped_int(raw: dict[str, Any], key: str, *, lo: int, hi: int,
                 default: int) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} must be an integer")
    return min(max(value, lo), hi)


def _clamped_number(raw: dict[str, Any], key: str, *, lo: float, hi: float,
                    default: float) -> float:
    return min(max(_number(raw, key, default=default), lo), hi)


def _walk_headings(raw: dict[str, Any]) -> tuple[float, ...] | None:
    value = raw.get("headings")
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    ):
        raise ValueError("headings must be a list of integers")
    return tuple(float(v % 360) for v in value) or None


def parse_street_walk(raw: dict[str, Any]) -> StreetWalkArgs:
    return StreetWalkArgs(
        _number(raw, "lat", lo=-90, hi=90),
        _number(raw, "lon", lo=-180, hi=180),
        _number(raw, "bearing_deg", lo=0.0, hi=360.0),
        _clamped_int(raw, "steps", lo=1, hi=5, default=3),
        _clamped_number(raw, "step_m", lo=15.0, hi=100.0, default=30.0),
        _walk_headings(raw),
        _clamped_number(raw, "pitch", lo=-45.0, hi=45.0, default=0.0),
        _clamped_number(raw, "fov", lo=20.0, hi=120.0, default=90.0),
    )


def _walk_view(raw: dict[str, Any]) -> WalkView:
    path, status = raw.get("path"), raw.get("status")
    if not isinstance(path, str) or not isinstance(status, str):
        raise TypeError("street view row needs path and status text")
    panoid = raw.get("panoid")
    return WalkView(
        str(raw.get("source") or ""), path,
        float(raw.get("lat") or 0.0), float(raw.get("lon") or 0.0),
        float(raw.get("heading") or 0.0),
        panoid if isinstance(panoid, str) else None, status)


def _stage_walk_views(args: StreetWalkArgs, lat: float, lon: float,
                      headings: tuple[float, ...], root: Path,
                      walk_idx: int, step: int) -> list[dict[str, Any]]:
    lens = {} if (args.pitch, args.fov) == (0.0, 90.0) else {
        "pitch": args.pitch, "fov": args.fov}
    return stage_views(
        root, f"_w{walk_idx:02d}_s{step}", f"w{walk_idx:02d}_s{step}_",
        lambda stage: street_api.fetch_street_views(
            lat, lon, stage, headings=headings,
            radius_m=STREET_WALK_RADIUS_M, **lens))


def _walk_stop(args: StreetWalkArgs, step: int, headings: tuple[float, ...],
               root: Path, seen: set[str], walk_idx: int,
               view_coords: dict[str, tuple[float, float]]) -> tuple[
                   tuple[float, float], list[Path], list[str]]:
    lat, lon = geo_math.step_along_bearing(
        args.lat, args.lon, args.bearing_deg, args.step_m * step)
    views = _stage_walk_views(args, lat, lon, headings, root, walk_idx, step)
    paths: list[Path] = []
    labels: list[str] = []
    for raw in views:
        view = _walk_view(raw)
        key = view.panoid or view.path
        if key in seen:
            continue
        seen.add(key)
        if view.status == "ok" and Path(view.path).is_file():
            resolved = Path(view.path)
            view_coords[str(resolved.resolve())] = (view.lat, view.lon)
            paths.append(resolved)
            labels.append(
                f"S{step} {lat:.5f},{lon:.5f} h{view.heading:.0f} "
                f"{resolved.name}")
    return (lat, lon), paths, labels


def _walk_cache(ctx: ToolContext, args: StreetWalkArgs) -> WalkCacheEntry | None:
    """A repeat multi-step walk from the same stop must not refetch panoramas."""
    if args.steps < WALK_CACHE_MIN_STEPS:
        return None
    for entry in ctx.walk_history:
        if (entry.steps, entry.step_m, entry.pitch, entry.fov) != (
                args.steps, args.step_m, args.pitch, args.fov):
            continue
        if entry.paths and geo_math.distance_m(
                args.lat, args.lon, entry.lat, entry.lon) <= WALK_REUSE_M:
            turn = abs((args.bearing_deg - entry.bearing_deg + 180.0) % 360.0 - 180.0)
            if turn <= WALK_REUSE_DEG:
                return entry
    return None


def _cache_hint(entry: WalkCacheEntry, cid: str) -> str:
    opposite = (entry.bearing_deg + 180.0) % 360.0
    orthogonal = (entry.bearing_deg + 90.0) % 360.0
    return (
        f"Already walked this exact stop; reused {len(entry.paths)} cached views. "
        f"Try the opposite street axis (bearing {opposite:.0f}) or the orthogonal "
        f"axis (bearing {orthogonal:.0f}). If these views match, call match with "
        f"candidate_id {cid} instead of walking again."
    )


def _reused_walk(entry: WalkCacheEntry, args: StreetWalkArgs,
                 headings: tuple[float, ...], ctx: ToolContext) -> ToolResult:
    cid = upsert_candidate(
        ctx.board, f"street walk {entry.lat:.5f},{entry.lon:.5f}",
        entry.lat, entry.lon, "street walk cache reuse")
    paths = list(entry.paths)
    ctx.candidate_views[cid] = list(paths)
    sheet = entry.sheet
    if sheet is None or not Path(sheet).is_file():
        cols = min(3, len(paths))
        sheet = str(contact_sheet(
            [Path(path) for path in paths],
            ctx.out_dir / "street_walk_reuse.png", cols=cols,
            rows=math.ceil(len(paths) / cols),
            labels=[Path(path).name for path in paths]))
    return ToolResult("street_walk", True, {
        "candidate_id": cid, "bearing_deg": args.bearing_deg,
        "step_m": args.step_m, "headings": list(headings),
        "points": [], "count": len(paths), "view_paths": paths,
        "reused_cache": True, "next_hint": _cache_hint(entry, cid),
    }, (sheet,) if sheet else ())


def run_street_walk(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_street_walk(raw)
    headings = args.headings or (
        args.bearing_deg, (args.bearing_deg + 90) % 360,
        (args.bearing_deg + 270) % 360)
    cached = _walk_cache(ctx, args)
    if cached is not None:
        return _reused_walk(cached, args, headings, ctx)
    root = ctx.out_dir / "street_walk"
    walk_idx = next_seq(root, "w")
    seen: set[str] = set()
    points: list[dict[str, float]] = []
    view_paths: list[Path] = []
    labels: list[str] = []
    errors: list[str] = []
    for step in range(1, args.steps + 1):
        try:
            (lat, lon), paths, step_labels = _walk_stop(
                args, step, headings, root, seen, walk_idx, ctx.view_coords)
        except (street_api.StreetApiError, ValueError, OSError) as exc:
            # One dead pano must not hide the stops that did return.
            errors.append(f"step {step}: {exc}")
            continue
        points.append({"step": step, "lat": lat, "lon": lon})
        view_paths.extend(paths)
        labels.extend(step_labels)
    if not view_paths and errors:
        raise street_api.StreetApiError("; ".join(errors))
    artifact: Path | None = None
    if view_paths:
        cols = min(3, len(view_paths))
        artifact = contact_sheet(
            view_paths, ctx.out_dir / "street_walk_sheet.png", cols=cols,
            rows=math.ceil(len(view_paths) / cols), labels=labels)
    cid = upsert_candidate(
        ctx.board, f"street walk {args.lat:.5f},{args.lon:.5f}",
        args.lat, args.lon, "street walk started")
    if artifact and cid in ctx.board.candidates:
        ctx.board.record_evidence(
            cid, "street_walk_views", float(len(view_paths)), str(artifact),
            f"{args.steps} steps showed {len(view_paths)} unique views")
    if view_paths:
        staged = [str(path) for path in view_paths]
        ctx.candidate_views[cid] = staged
        ctx.walk_history.append(WalkCacheEntry(
            args.lat, args.lon, args.bearing_deg, args.steps, args.step_m,
            args.pitch, args.fov, staged, str(artifact) if artifact else None))
    return ToolResult("street_walk", bool(view_paths), {
        "candidate_id": cid, "bearing_deg": args.bearing_deg,
        "step_m": args.step_m, "headings": list(headings), "points": points,
        "count": len(view_paths),
        "view_paths": [str(path) for path in view_paths],
        "next_hint": STREET_WALK_NEXT_HINT,
        **({"errors": errors} if errors else {}),
    }, (str(artifact),) if artifact else ())
