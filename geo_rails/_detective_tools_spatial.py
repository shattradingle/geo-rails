"""Spatial handlers: satellite grid, Overpass intersections and physics rails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import dish_physics, overpass_intersect, sat_grid, wall_shadow
from ._detective_tools_base import (
    ToolContext,
    ToolResult,
    _integer,
    _number,
    _str_list,
    _text,
    upsert_candidate,
)
from ._facade_geom import FacadeQuery
from ._facade_osm import query_facade_sun_candidates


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


@dataclass(frozen=True)
class DishArgs:
    lat: float
    lon: float
    dish_side: str
    wall_normal_deg: float | None
    min_el: float


@dataclass(frozen=True)
class WallShadowArgs:
    lat: float
    lon: float
    date_iso: str
    wall_normal_deg: float | None
    dx_right_ratio: float
    dy_down_ratio: float
    angle_tol_deg: float


@dataclass(frozen=True)
class FacadeSunArgs:
    lat: float
    lon: float
    radius_m: int
    sun_az_deg: float | None
    sun_el_deg: float | None
    min_edge_m: float
    max_results: int
    target_normals: tuple[tuple[float, float], ...] | None


MAX_FACADE_RESULTS = 25


def parse_target_normals(raw: dict[str, Any]) -> tuple[tuple[float, float], ...] | None:
    """Parse ``"175:200"`` or ``[[175, 200], [10, 30]]`` into facing windows."""
    value = raw.get("target_normals")
    if value is None:
        return None
    if isinstance(value, str):
        pairs: list[tuple[float, float]] = []
        for chunk in value.split(","):
            low_text, sep, high_text = chunk.partition(":")
            if not sep or not low_text.strip() or not high_text.strip():
                raise ValueError(f"target_normals window must be low:high: {chunk!r}")
            try:
                low_value, high_value = float(low_text), float(high_text)
            except ValueError as exc:
                raise ValueError(
                    f"target_normals window must be numeric: {chunk!r}"
                ) from exc
            pairs.append(_float_pair(low_value, high_value))
        return tuple(pairs)
    if not isinstance(value, list) or not value:
        raise ValueError("target_normals must be a low:high string or a list of pairs")
    pairs = []
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"target_normals pair must be [low, high]: {pair!r}")
        pairs.append(_float_pair(pair[0], pair[1]))
    return tuple(pairs)


def _float_pair(low: object, high: object) -> tuple[float, float]:
    """One facing window, validated as a numeric 0-360 pair."""
    out: list[float] = []
    for value in (low, high):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"target normal must be numeric: {value!r}")
        number = float(value)
        if not 0.0 <= number <= 360.0:
            raise ValueError(f"target normal out of range: {value!r}")
        out.append(number)
    return out[0], out[1]


def parse_dish(raw: dict[str, Any]) -> DishArgs:
    side = raw.get("dish_side", "any")
    if not isinstance(side, str) or side not in dish_physics.SIDES:
        raise ValueError(f"dish_side must be one of {dish_physics.SIDES}: {side!r}")
    normal = raw.get("wall_normal_deg")
    return DishArgs(
        _number(raw, "lat", lo=-90.0, hi=90.0),
        _number(raw, "lon", lo=-180.0, hi=180.0),
        side,
        None if normal is None else _number(raw, "wall_normal_deg", lo=0.0, hi=360.0),
        _number(raw, "min_el", lo=0.0, hi=90.0, default=5.0),
    )


def parse_wall_shadow(raw: dict[str, Any]) -> WallShadowArgs:
    normal = raw.get("wall_normal_deg")
    return WallShadowArgs(
        _number(raw, "lat", lo=-90.0, hi=90.0),
        _number(raw, "lon", lo=-180.0, hi=180.0),
        _text(raw, "date"),
        None if normal is None else _number(raw, "wall_normal_deg", lo=0.0, hi=360.0),
        _number(raw, "dx_right_ratio", lo=-20.0, hi=20.0),
        _positive_number(raw, "dy_down_ratio", hi=20.0),
        _number(raw, "angle_tol_deg", lo=0.0, hi=90.0, default=12.0),
    )


def _positive_number(raw: dict[str, Any], key: str, *, hi: float) -> float:
    """A ratio that must be strictly greater than zero; mirrors the solver's own rail."""
    value = _number(raw, key, lo=0.0, hi=hi)
    if value <= 0.0:
        raise ValueError(f"{key} must be positive: {value}")
    return value


def parse_facade_sun(raw: dict[str, Any]) -> FacadeSunArgs:
    return FacadeSunArgs(
        _number(raw, "lat", lo=-90.0, hi=90.0),
        _number(raw, "lon", lo=-180.0, hi=180.0),
        _integer(raw, "radius_m", lo=20, hi=2000, default=250),
        None if raw.get("sun_az_deg") is None
        else _number(raw, "sun_az_deg", lo=0.0, hi=360.0),
        None if raw.get("sun_el_deg") is None
        else _number(raw, "sun_el_deg", lo=-90.0, hi=90.0),
        _number(raw, "min_edge_m", lo=1.0, hi=200.0, default=5.0),
        _integer(raw, "max_results", lo=1, hi=MAX_FACADE_RESULTS, default=MAX_FACADE_RESULTS),
        parse_target_normals(raw),
    )


def run_dish_analyze(raw: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    args = parse_dish(raw)
    result = dish_physics.analyze_dish_on_wall(
        args.lat, args.lon, args.dish_side, args.wall_normal_deg, args.min_el)
    compatible = result["compatible_slots"]
    if not compatible:
        hint = ("No geostationary slot fits this wall normal and dish side; "
                "re-read the wall normal or the dish side before locking.")
    else:
        hint = (f"{len(compatible)} geo slots fit this wall; cross-check the dish "
                "azimuth against the visible roof/street direction, then sat_grid.")
    return ToolResult("dish_analyze", True, {
        "ok": bool(compatible),
        "compatible_slots": compatible,
        "ruled_out_slots": result["ruled_out_slots"],
        "best_slot": result.get("best_slot"),
        "next_hint": hint,
    })


def run_wall_shadow(raw: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    args = parse_wall_shadow(raw)
    if args.wall_normal_deg is None:
        # No normal given: sweep every candidate wall instead of inventing one.
        swept = wall_shadow.feasible_wall_normals_from_shadow_slope(
            args.lat, args.lon, args.date_iso, args.dx_right_ratio,
            args.dy_down_ratio, angle_tol_deg=args.angle_tol_deg)
        return ToolResult("wall_shadow", True, {
            "ok": bool(swept["intervals"]),
            "observed_angle_deg": swept["observed_angle_deg"],
            "intervals": swept["intervals"],
            "coverage_deg": swept["coverage_deg"],
            "next_hint": (
                "These wall normals fit the shadow; pick the one the photo's facade "
                "actually faces, then re-run wall_shadow with wall_normal_deg."
                if swept["intervals"] else
                "No wall normal on this date casts that shadow; flip dx_right_ratio "
                "to test the mirror hypothesis."
            ),
        })
    solved = wall_shadow.solve_wall_shadow(
        args.lat, args.lon, args.date_iso, args.wall_normal_deg,
        args.dx_right_ratio, args.dy_down_ratio, args.angle_tol_deg)
    matches = solved["matches"]
    hint = (
        f"{len(matches)} daylight samples fit a {solved['observed_angle_deg']} deg "
        "shadow; flip dx_right_ratio to test the mirror hypothesis."
        if matches else "No time on this date casts that shadow on this wall; flip "
        "dx_right_ratio or re-read the wall normal."
    )
    return ToolResult("wall_shadow", True, {
        "ok": bool(matches),
        "observed_angle_deg": solved["observed_angle_deg"],
        "windows": solved["windows"],
        "best": solved["best"],
        "matches": matches[:8],
        "next_hint": hint,
    })


def run_facade_sun(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_facade_sun(raw)
    result = query_facade_sun_candidates(FacadeQuery(
        args.lat, args.lon, radius_m=args.radius_m, target_normals=args.target_normals,
        sun_az_deg=args.sun_az_deg, sun_el_deg=args.sun_el_deg, min_edge_m=args.min_edge_m,
        max_results=args.max_results, timeout=min(ctx.timeout, 60.0)))
    facades = result["facades"]
    unoccluded = [row for row in facades if not row["occluded"]]
    return ToolResult("facade_sun", True, {
        "ok": bool(unoccluded),
        "source": result["source"],
        "elements": result["elements"],
        "occluded_count": result["occluded_count"],
        "facades": facades[:args.max_results],
        "next_hint": (
            "Facade midpoints already sunlit; sat_grid the strongest one to read the "
            "roof/plot, then street+match that wall."
            if unoccluded else
            "Every matching facade is shaded by a neighbour; drop target normals or "
            "change the assumed sun time."
        ),
    })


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
    min_km = _number(raw, "min_km", lo=0.0, default=0.0)
    max_km = _number(raw, "max_km", lo=0.01, hi=500.0, default=15.0)
    if min_km > max_km:
        raise ValueError(f"min_km must not exceed max_km: {min_km} > {max_km}")
    return IntersectArgs(
        _number(raw, "anchor_lat", lo=-90, hi=90),
        _number(raw, "anchor_lon", lo=-180, hi=180),
        features,
        _number(raw, "within_m", lo=1.0, hi=5000.0, default=200.0),
        min_km,
        max_km,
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
