"""Spatial handlers: labeled satellite grid and Overpass intersections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import overpass_intersect, sat_grid
from ._detective_tools_base import (
    ToolContext,
    ToolResult,
    _integer,
    _number,
    _str_list,
    upsert_candidate,
)


@dataclass(frozen=True)
class SatGridArgs:
    lat: float
    lon: float
    radius_m: float
    grid_size: int


@dataclass(frozen=True)
class IntersectArgs:
    anchor_lat: float
    anchor_lon: float
    features: tuple[str, ...]
    within_m: float
    min_km: float
    max_km: float
    bearing_deg: float | None
    bearing_tol_deg: float
    limit: int


def parse_sat_grid(raw: dict[str, Any]) -> SatGridArgs:
    return SatGridArgs(
        _number(raw, "lat", lo=-90, hi=90),
        _number(raw, "lon", lo=-180, hi=180),
        _number(raw, "radius_m", lo=100.0, hi=20_000.0, default=2500.0),
        _integer(raw, "grid_size", lo=2, hi=5, default=4),
    )


def parse_intersect(raw: dict[str, Any]) -> IntersectArgs:
    features = tuple(_str_list(raw, "features"))
    if not 2 <= len(features) <= 3:
        raise ValueError("features must contain 2 or 3 tag expressions")
    bearing = raw.get("bearing_deg")
    bearing_value = (
        None if bearing is None
        else _number(raw, "bearing_deg", lo=0.0, hi=360.0)
    )
    return IntersectArgs(
        _number(raw, "anchor_lat", lo=-90, hi=90),
        _number(raw, "anchor_lon", lo=-180, hi=180),
        features,
        _number(raw, "within_m", lo=1.0, hi=5000.0, default=200.0),
        _number(raw, "min_km", lo=0.0, default=0.0),
        _number(raw, "max_km", lo=0.01, hi=500.0, default=15.0),
        bearing_value,
        _number(raw, "bearing_tol_deg", lo=0.0, hi=180.0, default=45.0),
        _integer(raw, "limit", lo=1, hi=200, default=25),
    )


def run_sat_grid(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if ctx.require_physics_before_sat_grid and ctx.executed_actions.isdisjoint(
        {"sun", "overpass_intersect", "overpass_ring", "nominatim"}
    ):
        return ToolResult(
            "sat_grid", False,
            {"hint": "Run sun and/or overpass_intersect before sat_grid on no-text images."},
            error=(
                "no_text_gate: Turn-0 OCR found no text; run sun and/or "
                "overpass_intersect first before calling sat_grid"
            ),
        )
    args = parse_sat_grid(raw)
    grid = sat_grid.build_sat_grid(
        args.lat, args.lon, args.radius_m, ctx.out_dir,
        grid_size=args.grid_size, timeout=ctx.timeout,
    )
    path = str(grid["image_path"])
    return ToolResult(
        "sat_grid", True,
        {"center": [args.lat, args.lon], "cells": grid["cells"],
         "zoom": grid["zoom"], "radius_m": grid["radius_m"],
         "artifact_image": path},
        (path,),
    )


def _register_hits(ctx: ToolContext, hits: list[dict[str, Any]]) -> list[str]:
    ids: list[str] = []
    for index, hit in enumerate(hits[:3]):
        tags = hit.get("tags")
        label = (tags.get("name") if isinstance(tags, dict) else "") or (
            f"overpass hit {index + 1}")
        cid = upsert_candidate(
            ctx.board, str(label), float(hit["lat"]), float(hit["lon"]),
            "overpass_intersect spatial intersection",
        )
        ids.append(cid)
    return ids


def run_overpass_intersect(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_intersect(raw)
    result = overpass_intersect.query_spatial_intersection(
        args.anchor_lat, args.anchor_lon, list(args.features),
        within_m=args.within_m, min_km=args.min_km, max_km=args.max_km,
        bearing_deg=args.bearing_deg, bearing_tol_deg=args.bearing_tol_deg,
        limit=args.limit, timeout=min(ctx.timeout, 60.0),
    )
    raw_hits = result.get("hits")
    if not isinstance(raw_hits, list) or not all(isinstance(h, dict) for h in raw_hits):
        raise ValueError("overpass_intersect hits must be a list of objects")
    hits: list[dict[str, Any]] = raw_hits
    registered = _register_hits(ctx, hits) if 0 < len(hits) <= 15 else []
    return ToolResult("overpass_intersect", True,
                      {"center": [args.anchor_lat, args.anchor_lon],
                       **result, "registered": registered})
