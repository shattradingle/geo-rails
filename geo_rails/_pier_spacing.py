"""Camera resection from evenly spaced linear structures (viaduct piers, poles, masts)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import geo_math

__all__ = ["solve_camera_from_spacing"]

_M_PER_DEG_LAT = math.radians(1.0) * geo_math.EARTH_RADIUS_M
_M_PER_DEG_LON = math.radians(1.0) * geo_math.EARTH_RADIUS_M


@dataclass(frozen=True)
class _LineContext:
    p0: np.ndarray
    mid: np.ndarray
    u_line: np.ndarray
    n_perp: np.ndarray
    ray_angles: np.ndarray
    spacing_m: float | None
    anchor_s: float | None
    anchor_idx: int


def _enu_line(
    line_latlon: Sequence[tuple[float, float]],
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    if len(line_latlon) < 2:
        raise ValueError("line_latlon needs at least 2 (lat, lon) points")
    lat0 = sum(p[0] for p in line_latlon) / len(line_latlon)
    lon0 = sum(p[1] for p in line_latlon) / len(line_latlon)
    kx = _M_PER_DEG_LON * math.cos(math.radians(lat0))
    pts = np.array(
        [((lon - lon0) * kx, (lat - lat0) * _M_PER_DEG_LAT) for lat, lon in line_latlon],
        dtype=np.float64,
    )
    vec = pts[-1] - pts[0]
    length = float(np.linalg.norm(vec))
    if length < 10.0:
        raise ValueError("line endpoints must be at least 10m apart")
    return lat0, lon0, kx, pts[0], vec / length


def _spacing_score(
    cam_xy: tuple[float, float], ctx: _LineContext, heading_rad: float
) -> tuple[float, float, float]:
    cx, cy = cam_xy
    az = heading_rad + ctx.ray_angles
    rx, ry = np.sin(az), np.cos(az)
    dx, dy = ctx.p0[0] - cx, ctx.p0[1] - cy
    ux, uy = float(ctx.u_line[0]), float(ctx.u_line[1])
    det = rx * uy - ry * ux
    if np.any(np.abs(det) < 1e-4):
        return math.inf, 0.0, math.inf
    t = (dx * uy - dy * ux) / det
    if np.any(t <= 5.0):
        return math.inf, 0.0, math.inf
    s = (dx * ry - dy * rx) / det
    diffs = np.diff(s)
    if not (np.all(diffs > 0.5) or np.all(diffs < -0.5)):
        return math.inf, 0.0, math.inf
    steps = np.abs(diffs)
    mean_s = float(np.mean(steps))
    if mean_s < 1.0:
        return math.inf, 0.0, math.inf
    cv = float(np.std(steps) / mean_s)
    cost = cv
    if ctx.spacing_m is not None:
        cost += 0.75 * abs(mean_s - ctx.spacing_m) / ctx.spacing_m
    if ctx.anchor_s is not None:
        cost += 0.5 * abs(float(s[ctx.anchor_idx]) - ctx.anchor_s) / max(mean_s, 10.0)
    return cost, mean_s, cv


def _best_heading_for_cam(
    cam_xy: tuple[float, float], ctx: _LineContext
) -> tuple[float, float, float, float]:
    cx, cy = cam_xy
    if ctx.anchor_s is not None:
        anchor_xy = ctx.p0 + ctx.anchor_s * ctx.u_line
        bearing = math.atan2(float(anchor_xy[0]) - cx, float(anchor_xy[1]) - cy)
        hdg = bearing - float(ctx.ray_angles[ctx.anchor_idx])
        cost, mean_s, cv = _spacing_score(cam_xy, ctx, hdg)
        return (cost, hdg, mean_s, cv)

    dx, dy = ctx.p0[0] - cx, ctx.p0[1] - cy
    proj = dx * float(ctx.u_line[0]) + dy * float(ctx.u_line[1])
    foot_x = ctx.p0[0] - proj * float(ctx.u_line[0])
    foot_y = ctx.p0[1] - proj * float(ctx.u_line[1])
    base_az = math.atan2(foot_x - cx, foot_y - cy)

    best = (math.inf, 0.0, 0.0, math.inf)
    for delta_deg in np.linspace(-70.0, 70.0, 57):
        hdg = base_az + math.radians(float(delta_deg))
        cost, mean_s, cv = _spacing_score(cam_xy, ctx, hdg)
        if cost < best[0]:
            best = (cost, hdg, mean_s, cv)
    if not math.isfinite(best[0]):
        return best
    center_h = best[1]
    for delta_deg in np.linspace(-2.5, 2.5, 21):
        hdg = center_h + math.radians(float(delta_deg))
        cost, mean_s, cv = _spacing_score(cam_xy, ctx, hdg)
        if cost < best[0]:
            best = (cost, hdg, mean_s, cv)
    return best


def _eval_grid_topk(
    alongs: np.ndarray,
    perps: np.ndarray,
    ctx: _LineContext,
    min_perp: float,
    top_k: int = 1,
) -> list[tuple[float, float, float, float, float, float]]:
    rows: list[tuple[float, float, float, float, float, float]] = []
    for a in alongs:
        for p_off in perps:
            if abs(float(p_off)) < min_perp:
                continue
            xy = ctx.mid + float(a) * ctx.u_line + float(p_off) * ctx.n_perp
            cost, hdg, mean_s, cv = _best_heading_for_cam((float(xy[0]), float(xy[1])), ctx)
            if math.isfinite(cost):
                rows.append((cost, float(a), float(p_off), hdg, mean_s, cv))
    rows.sort(key=lambda r: r[0])
    return rows[:top_k]


def _refine_spacing_fov(
    ctx: _LineContext,
    alongs: np.ndarray,
    perps: np.ndarray,
    coarse_step_m: float,
    refine_step_m: float,
) -> tuple[float, float, float, float, float, float] | None:
    seeds = _eval_grid_topk(alongs, perps, ctx, 10.0, top_k=6)
    if not seeds:
        return None
    best = seeds[0]
    min_step = max(0.5, refine_step_m * 0.25)
    for seed in seeds:
        cur = seed
        step = max(coarse_step_m * 0.5, min_step)
        while step >= min_step:
            _, ba, bp, _, _, _ = cur
            fa = (
                np.arange(ba - 2.0 * step, ba + 2.0 * step + 1e-6, step)
                if ctx.anchor_s is not None
                else np.array([0.0])
            )
            fp = np.arange(bp - 2.0 * step, bp + 2.0 * step + 1e-6, step)
            cand = _eval_grid_topk(fa, fp, ctx, 5.0, top_k=1)
            if cand and cand[0][0] < cur[0]:
                cur = cand[0]
            step *= 0.5
        if cur[0] < best[0]:
            best = cur
    return best


def solve_camera_from_spacing(
    line_latlon: Sequence[tuple[float, float]],
    pier_cols_px: Sequence[float],
    img_width_px: int,
    *,
    hfov_candidates: Sequence[float] = (60.0,),
    spacing_m: float | None = None,
    anchor_latlon: tuple[float, float] | None = None,
    anchor_index: int = 0,
    along_range_m: tuple[float, float] = (-500.0, 500.0),
    perp_range_m: tuple[float, float] = (-600.0, 600.0),
    coarse_step_m: float = 40.0,
    refine_step_m: float = 4.0,
) -> dict[str, Any]:
    """Solve camera (lat, lon, heading, hfov) from N>=4 evenly spaced piers on a line."""
    from .photogrammetry import _finite_pos, focal_px

    cols = np.asarray(pier_cols_px, dtype=np.float64).ravel()
    if cols.size < 4 or not np.all(np.isfinite(cols)):
        raise ValueError("pier_cols_px needs at least 4 finite pixel columns")
    if img_width_px <= 0 or not 0 <= anchor_index < cols.size:
        raise ValueError("img_width_px must be positive and anchor_index in range")
    if spacing_m is not None:
        _finite_pos(spacing_m, "spacing_m")

    lat0, lon0, kx, p0, u_line = _enu_line(line_latlon)
    n_perp = np.array([-u_line[1], u_line[0]], dtype=np.float64)
    end_xy = np.array(
        [(line_latlon[-1][1] - lon0) * kx, (line_latlon[-1][0] - lat0) * _M_PER_DEG_LAT]
    )
    mid = 0.5 * (p0 + end_xy)
    anchor_s: float | None = None
    if anchor_latlon is not None:
        geo_math._validate_latlon(*anchor_latlon)
        axy = np.array(
            [(anchor_latlon[1] - lon0) * kx, (anchor_latlon[0] - lat0) * _M_PER_DEG_LAT]
        )
        anchor_s = float(np.dot(axy - p0, u_line))

    alongs = (
        np.arange(along_range_m[0], along_range_m[1] + 1e-6, coarse_step_m)
        if anchor_s is not None
        else np.array([0.0])
    )
    perps = np.arange(perp_range_m[0], perp_range_m[1] + 1e-6, coarse_step_m)
    best: dict[str, Any] | None = None

    for fov in hfov_candidates:
        f = focal_px(float(img_width_px), float(fov))
        ctx = _LineContext(
            p0, mid, u_line, n_perp, np.arctan2(cols - img_width_px * 0.5, f),
            spacing_m, anchor_s, anchor_index,
        )
        found = _refine_spacing_fov(ctx, alongs, perps, coarse_step_m, refine_step_m)
        if found is None:
            continue
        cost, ba, bp, hdg, mean_s, cv = found
        if best is None or cost < best["cost"]:
            xy = mid + ba * u_line + bp * n_perp
            best = {
                "lat": round(float(lat0 + xy[1] / _M_PER_DEG_LAT), 7),
                "lon": round(float(lon0 + xy[0] / kx), 7),
                "heading_deg": round(math.degrees(hdg) % 360.0, 2),
                "hfov_deg": float(fov),
                "perp_distance_m": round(abs(bp), 2),
                "estimated_spacing_m": round(mean_s, 3),
                "spacing_cv": round(cv, 5),
                "along_line_ambiguous": anchor_s is None,
                "cost": round(cost, 6),
                "pier_count": int(cols.size),
            }

    if best is None:
        raise ValueError("no valid camera pose satisfies forward monotonic pier spacing")
    return best
