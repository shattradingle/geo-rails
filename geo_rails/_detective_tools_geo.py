"""Physics / geography tools: Overpass rings, satellite tiles, skyline, sun, pose."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from . import chronoloc, geo_math, overpass, pose, sat_scan, satellite, skyline
from ._detective_tools_base import (
    ToolContext,
    ToolResult,
    _integer,
    _number,
    _str_list,
    upsert_candidate,
)
from ._detective_tools_spatial import (
    run_dish_analyze,
    run_facade_sun,
    run_overpass_intersect,
    run_sat_grid,
    run_wall_shadow,
)

ACTIONS = frozenset({
    "overpass_ring", "overpass_intersect", "sat_grid", "sat_scan", "skyline",
    "sun", "pose", "triangulate", "dish_analyze", "wall_shadow", "facade_sun",
})


@dataclass(frozen=True)
class RingArgs:
    lat: float
    lon: float
    min_km: float
    max_km: float
    tags: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SatArgs:
    lat: float
    lon: float
    radius_m: float
    prompts: tuple[str, ...]
    zoom: int


@dataclass(frozen=True)
class SkyArgs:
    lat: float
    lon: float
    radius_km: float


@dataclass(frozen=True)
class SunArgs:
    lat: float
    lon: float
    timestamp_utc: str
    shadow_azimuth_deg: float | None


@dataclass(frozen=True)
class PoseArgs:
    landmarks: tuple[pose.Landmark, ...]
    width: int
    height: int
    candidate_id: str | None
    init_lat: float | None
    init_lon: float | None


@dataclass(frozen=True)
class TriangulateArgs:
    rays: tuple[object, ...]
    width: int
    height: int
    hfov_deg: float
    candidate_id: str | None


def parse_ring(raw: dict[str, Any]) -> RingArgs:
    tags = []
    for pair in _str_list(raw, "query_tags"):
        key, sep, value = pair.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise ValueError(f"query_tags must be key=value: {pair!r}")
        tags.append((key.strip(), value.strip()))
    if not tags:
        raise ValueError("query_tags must not be empty")
    return RingArgs(_number(raw, "lat", lo=-90, hi=90),
                    _number(raw, "lon", lo=-180, hi=180),
                    _number(raw, "min_km", lo=0.0, default=0.0),
                    _number(raw, "max_km", lo=0.01, hi=500.0),
                    tuple(tags))


def parse_sat(raw: dict[str, Any]) -> SatArgs:
    prompts = tuple(_str_list(raw, "prompts"))
    return SatArgs(_number(raw, "lat", lo=-90, hi=90),
                   _number(raw, "lon", lo=-180, hi=180),
                   _number(raw, "radius_m", lo=50.0, hi=10_000.0, default=1500.0),
                   prompts, _integer(raw, "zoom", lo=10, hi=20, default=17))


def parse_sky(raw: dict[str, Any]) -> SkyArgs:
    return SkyArgs(_number(raw, "lat", lo=-90, hi=90),
                   _number(raw, "lon", lo=-180, hi=180),
                   _number(raw, "radius_km", lo=0.5, hi=100.0, default=30.0))


def parse_sun(raw: dict[str, Any]) -> SunArgs:
    stamp = str(raw.get("timestamp_utc") or datetime.now(UTC).isoformat())
    try:
        when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"timestamp_utc is not ISO-8601: {stamp!r}") from exc
    shadow = raw.get("shadow_azimuth_deg")
    if shadow is not None:
        shadow = _number(raw, "shadow_azimuth_deg", lo=0.0, hi=360.0)
    return SunArgs(_number(raw, "lat", lo=-90, hi=90),
                   _number(raw, "lon", lo=-180, hi=180), when.isoformat(), shadow)


def _landmark(row: Any) -> pose.Landmark:
    if not isinstance(row, dict):
        raise TypeError("landmark must be an object")
    names = ("name", "px", "py", "lat", "lon", "elev_m")
    missing = [name for name in names if name not in row]
    if missing:
        raise ValueError(f"landmark missing {missing}")
    return pose.Landmark(str(row["name"]), float(row["px"]), float(row["py"]),
                         float(row["lat"]), float(row["lon"]), float(row["elev_m"]))


def parse_pose(raw: dict[str, Any], ctx: ToolContext) -> PoseArgs:
    rows = raw.get("landmarks")
    if not isinstance(rows, list) or len(rows) < 4:
        raise ValueError("pose needs >= 4 landmarks")
    width = raw.get("width", ctx.image_size[0])
    height = raw.get("height", ctx.image_size[1])
    if isinstance(width, bool) or isinstance(height, bool):
        raise TypeError("width/height must be integers")
    cand = raw.get("candidate_id")
    if cand is not None and not isinstance(cand, str):
        raise ValueError("candidate_id must be text")
    init_lat = raw.get("init_lat")
    init_lon = raw.get("init_lon")
    return PoseArgs(
        tuple(_landmark(row) for row in rows), int(width), int(height),
        cand.strip() if isinstance(cand, str) else None,
        None if init_lat is None else float(init_lat),
        None if init_lon is None else float(init_lon),
    )


def parse_triangulate(raw: dict[str, Any], ctx: ToolContext) -> TriangulateArgs:
    rows = raw.get("rays", raw.get("landmarks"))
    if not isinstance(rows, list) or not 2 <= len(rows) <= 3:
        raise ValueError("triangulate needs 2 or 3 rays")
    width, height = raw.get("width", ctx.image_size[0]), raw.get("height", ctx.image_size[1])
    if isinstance(width, bool) or isinstance(height, bool):
        raise TypeError("width/height must be integers")
    cand = raw.get("candidate_id")
    if cand is not None and not isinstance(cand, str):
        raise ValueError("candidate_id must be text")
    return TriangulateArgs(
        tuple(rows), int(width), int(height),
        _number(raw, "hfov_deg", lo=5.0, hi=170.0, default=60.0),
        cand.strip() if isinstance(cand, str) else None,
    )


def _bbox_around(lat: float, lon: float, radius_km: float) -> tuple[float, float, float, float]:
    dlat = radius_km / 111.32
    dlon = radius_km / max(1e-6, 111.32 * math.cos(math.radians(lat)))
    return (max(-90.0, lat - dlat), max(-180.0, lon - dlon),
            min(90.0, lat + dlat), min(180.0, lon + dlon))


def run_ring(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_ring(raw)
    if args.min_km >= args.max_km:
        raise ValueError("min_km must be below max_km")
    ctx.attempted_physics.add("overpass_ring")
    found = overpass.fetch_candidates(_bbox_around(args.lat, args.lon, args.max_km),
                                      args.tags, limit=60,
                                      timeout=min(ctx.timeout, 60.0))
    rows = []
    for cand in found:
        distance = geo_math.distance_m(args.lat, args.lon, cand.lat, cand.lon) / 1000.0
        if args.min_km <= distance <= args.max_km:
            rows.append({"label": cand.label, "lat": round(cand.lat, 6),
                         "lon": round(cand.lon, 6), "km": round(distance, 3),
                         "bearing": round(geo_math.bearing_between(
                             args.lat, args.lon, cand.lat, cand.lon), 1)})
    rows.sort(key=lambda row: row["km"])
    return ToolResult("overpass_ring", bool(rows),
                      {"center": [args.lat, args.lon], "rings": rows[:40],
                       "count": len(rows)})


MAX_SCAN_CELLS = 25
MIN_SCAN_ZOOM = 12


def _scan_with_zoom(
    args: SatArgs, ctx: ToolContext
) -> tuple[int, list[dict[str, Any]], str | None]:
    """Step zoom down until the bbox grid fits; tell the model what ran."""
    zoom = args.zoom
    bbox = _bbox_around(args.lat, args.lon, args.radius_m / 1000.0)
    box = sat_scan.BBox.parse(bbox)
    while zoom >= MIN_SCAN_ZOOM:
        try:
            # Check the grid before fetching/scoring so CLIP never sees a huge set.
            sat_scan.cell_specs(box, zoom, max_cells=MAX_SCAN_CELLS)
        except ValueError as exc:
            if "cells" in str(exc) and zoom > MIN_SCAN_ZOOM:
                zoom -= 1
                continue
            return zoom, [], f"scan: {type(exc).__name__}: {exc}"
        try:
            scored = sat_scan.scan_bbox(bbox, zoom=zoom, prompts=args.prompts,
                                        top_k=5, max_cells=MAX_SCAN_CELLS,
                                        timeout=ctx.timeout,
                                        cache_dir=ctx.out_dir / "sat_cache")
            return zoom, [row.to_dict() for row in scored], None
        except (RuntimeError, OSError, TimeoutError) as exc:
            return zoom, [], f"scan: {type(exc).__name__}: {exc}"
    return zoom, [], "scan: grid too large even at minimum zoom"


def run_sat_scan(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_sat(raw)
    artifact = ""
    effective_zoom = args.zoom
    cells: list[dict[str, Any]] = []
    scan_error = None
    if args.prompts:
        effective_zoom, cells, scan_error = _scan_with_zoom(args, ctx)
    try:
        shot = satellite.stitch_satellite(args.lat, args.lon, ctx.out_dir / "sat",
                                          zoom=effective_zoom, timeout=ctx.timeout)
        artifact = shot.path
    except (RuntimeError, OSError, TimeoutError) as exc:
        tile_error = f"tile: {type(exc).__name__}: {exc}"
        scan_error = f"{tile_error} {scan_error or ''}".strip()
    payload = {"center": [args.lat, args.lon], "cells": cells,
               "artifact_image": artifact, "effective_zoom": effective_zoom,
               "scan_error": scan_error}
    return ToolResult("sat_scan", bool(artifact or cells), payload,
                      (artifact,) if artifact else ())


def run_skyline(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_sky(raw)
    grid = skyline.fetch_dem_mosaic(args.lat, args.lon, args.radius_km,
                                    timeout=ctx.timeout)
    horizon = skyline.raycast_horizon(grid, args.lat, args.lon,
                                      max_dist_km=args.radius_km)
    profile = [{"azimuth": az, "elevation_deg": round(float(horizon[az]), 2)}
               for az in range(0, 360, 5)]
    return ToolResult("skyline", True, {
        "center": [args.lat, args.lon],
        "horizon_min_deg": round(float(horizon.min()), 3),
        "horizon_max_deg": round(float(horizon.max()), 3),
        "profile": profile,
    })


def run_sun(raw: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    args = parse_sun(raw)
    when = datetime.fromisoformat(args.timestamp_utc)
    position = chronoloc.solar_position(args.lat, args.lon, when)
    payload: dict[str, Any] = {"center": [args.lat, args.lon],
                               "timestamp_utc": args.timestamp_utc,
                               "sun": position}
    if args.shadow_azimuth_deg is not None:
        expected = (position["azimuth_deg"] + 180.0) % 360.0
        delta = abs((expected - args.shadow_azimuth_deg + 180.0) % 360.0 - 180.0)
        payload["shadow_check"] = {"expected_shadow_azimuth": round(expected, 2),
                                   "observed": args.shadow_azimuth_deg,
                                   "delta_deg": round(delta, 2),
                                   "plausible": delta <= 25.0}
    return ToolResult("sun", True, payload)


def run_pose(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_pose(raw, ctx)
    solved = pose.solve_pose(args.landmarks, args.width, args.height,
                             init_lat=args.init_lat, init_lon=args.init_lon)
    ok = solved["error_radius_m"] <= 50.0
    if args.candidate_id and args.candidate_id in ctx.board.candidates:
        ctx.board.record_evidence(args.candidate_id, "pose_error_m",
                                  float(solved["error_radius_m"]), "pose",
                                  f"pose error {solved['error_radius_m']} m")
    return ToolResult("pose", ok, {"ok": ok, "solved": solved,
                                   "candidate_id": args.candidate_id})


def run_triangulate(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_triangulate(raw, ctx)
    solved = pose.triangulate_bearings(args.rays, args.width, args.height,
                                       hfov_deg=args.hfov_deg)
    radius = float(solved["error_radius_m"])
    label = f"triangulated {solved['lat']:.5f},{solved['lon']:.5f}"
    cid = upsert_candidate(ctx.board, label, solved["lat"], solved["lon"],
                           "triangulate: 2-3 landmark bearing fix",
                           error_radius_m=radius)
    ctx.board.record_evidence(cid, "triangulate_error_m", radius, "triangulate",
                              f"{len(args.rays)}-ray crossing "
                              f"{solved['crossing_deg']} deg")
    ok = radius <= 50.0
    return ToolResult("triangulate", ok, {
        "ok": ok, "solved": solved, "candidate_id": cid,
        "next_hint": (
            f"{len(args.rays)}-ray fix at {solved['lat']:.5f},{solved['lon']:.5f} "
            f"(radius {radius:.0f} m). Pick the exact plot with sat_grid; this "
            "fix cannot grant CONFIRMED (that needs >=4 landmark resection)."
        ),
    })


def run(action: str, raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    handlers = {
        "overpass_ring": run_ring, "overpass_intersect": run_overpass_intersect,
        "sat_grid": run_sat_grid, "sat_scan": run_sat_scan,
        "skyline": run_skyline, "sun": run_sun, "pose": run_pose,
        "triangulate": run_triangulate, "dish_analyze": run_dish_analyze,
        "wall_shadow": run_wall_shadow, "facade_sun": run_facade_sun,
    }
    handler = handlers.get(action)
    if handler is None:
        raise ValueError(f"unknown geo action: {action!r}")
    return handler(raw, ctx)
