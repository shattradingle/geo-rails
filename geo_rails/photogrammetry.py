"""Photogrammetry, China datum transforms, occlusion checks and pier-spacing resection.

Provides deterministic geometry primitives adapted from top OSINT tooling:
- WGS84 <-> GCJ-02 <-> BD-09 coordinate conversion (eliminates 300-700m China offset)
- Pinhole size/distance photogrammetry and camera distance rings
- Landmark frame projection and foreground occlusion detection
- Camera resection from evenly spaced structures (viaduct piers, poles, masts)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import geo_math

__all__ = [
    "FramePrediction",
    "bd09_to_gcj02",
    "bd09_to_wgs84",
    "convert_datum",
    "distance_from_size",
    "distance_ring_points",
    "focal_px",
    "fov_from_equiv_focal",
    "gcj02_to_bd09",
    "gcj02_to_wgs84",
    "predict_landmarks_in_frame",
    "size_from_distance",
    "solve_camera_from_spacing",
    "wgs84_to_bd09",
    "wgs84_to_gcj02",
]

_A_ELLIP = 6_378_245.0
_EE = 0.00669342162296594323
_BD_PI = math.pi * 3000.0 / 180.0
_VALID_DATUMS = frozenset({"wgs84", "gcj02", "bd09"})
_M_PER_DEG_LAT = math.radians(1.0) * geo_math.EARTH_RADIUS_M
_M_PER_DEG_LON = math.radians(1.0) * geo_math.EARTH_RADIUS_M


@dataclass(frozen=True)
class FramePrediction:
    name: str
    px: float
    py: float
    bearing_deg: float
    dist_m: float
    elev_deg: float
    in_frame: bool
    occluded_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "px": round(self.px, 2),
            "py": round(self.py, 2),
            "bearing_deg": round(self.bearing_deg, 2),
            "dist_m": round(self.dist_m, 1),
            "elev_deg": round(self.elev_deg, 3),
            "in_frame": self.in_frame,
            "occluded_by": self.occluded_by,
        }


def _finite_pos(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be numeric")
    num = float(value)
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"{name} must be finite and positive: {value!r}")
    return num


def _out_of_china(lat: float, lon: float) -> bool:
    return not (0.8293 <= lat <= 55.8271 and 72.004 <= lon <= 137.8347)


def _gcj_offset(lat: float, lon: float) -> tuple[float, float]:
    x, y = lon - 105.0, lat - 35.0
    dlat = (
        -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y
        + 0.2 * math.sqrt(abs(x))
        + (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        + (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
        + (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    )
    dlon = (
        300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y
        + 0.1 * math.sqrt(abs(x))
        + (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        + (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
        + (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
    )
    rad_lat = math.radians(lat)
    magic = 1.0 - _EE * (math.sin(rad_lat) ** 2)
    sqrt_magic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A_ELLIP * (1.0 - _EE)) / (magic * sqrt_magic) * math.pi)
    dlon = (dlon * 180.0) / (_A_ELLIP / sqrt_magic * math.cos(rad_lat) * math.pi)
    return dlat, dlon


def wgs84_to_gcj02(lat: float, lon: float) -> tuple[float, float]:
    """Convert WGS84 coordinates to GCJ-02 (China Mars coordinates)."""
    geo_math._validate_latlon(lat, lon)
    if _out_of_china(lat, lon):
        return float(lat), float(lon)
    dlat, dlon = _gcj_offset(lat, lon)
    return float(lat + dlat), float(lon + dlon)


def gcj02_to_wgs84(lat: float, lon: float) -> tuple[float, float]:
    """Invert GCJ-02 to WGS84 via fixed-point iteration (<1mm residual)."""
    geo_math._validate_latlon(lat, lon)
    if _out_of_china(lat, lon):
        return float(lat), float(lon)
    wlat, wlon = float(lat), float(lon)
    for _ in range(8):
        glat, glon = wgs84_to_gcj02(wlat, wlon)
        err_lat, err_lon = glat - lat, glon - lon
        wlat -= err_lat
        wlon -= err_lon
        if abs(err_lat) < 1e-10 and abs(err_lon) < 1e-10:
            break
    return wlat, wlon


def gcj02_to_bd09(lat: float, lon: float) -> tuple[float, float]:
    """Convert GCJ-02 coordinates to Baidu BD-09."""
    geo_math._validate_latlon(lat, lon)
    z = math.hypot(lon, lat) + 0.00002 * math.sin(lat * _BD_PI)
    theta = math.atan2(lat, lon) + 0.000003 * math.cos(lon * _BD_PI)
    return float(z * math.sin(theta) + 0.006), float(z * math.cos(theta) + 0.0065)


def bd09_to_gcj02(lat: float, lon: float) -> tuple[float, float]:
    """Convert Baidu BD-09 coordinates to GCJ-02."""
    geo_math._validate_latlon(lat, lon)
    x, y = lon - 0.0065, lat - 0.006
    z = math.hypot(x, y) - 0.00002 * math.sin(y * _BD_PI)
    theta = math.atan2(y, x) - 0.000003 * math.cos(x * _BD_PI)
    return float(z * math.sin(theta)), float(z * math.cos(theta))


def wgs84_to_bd09(lat: float, lon: float) -> tuple[float, float]:
    return gcj02_to_bd09(*wgs84_to_gcj02(lat, lon))


def bd09_to_wgs84(lat: float, lon: float) -> tuple[float, float]:
    return gcj02_to_wgs84(*bd09_to_gcj02(lat, lon))


def convert_datum(lat: float, lon: float, src: str, dst: str) -> tuple[float, float]:
    """Convert (lat, lon) between wgs84, gcj02 and bd09."""
    s, d = src.strip().lower(), dst.strip().lower()
    if s not in _VALID_DATUMS or d not in _VALID_DATUMS:
        raise ValueError(f"datum must be in {sorted(_VALID_DATUMS)}: {src!r}->{dst!r}")
    geo_math._validate_latlon(lat, lon)
    if s == d:
        return float(lat), float(lon)
    wlat, wlon = (lat, lon) if s == "wgs84" else (
        gcj02_to_wgs84(lat, lon) if s == "gcj02" else bd09_to_wgs84(lat, lon)
    )
    if d == "wgs84":
        return wlat, wlon
    return wgs84_to_gcj02(wlat, wlon) if d == "gcj02" else wgs84_to_bd09(wlat, wlon)


def fov_from_equiv_focal(
    focal_35mm: float, aspect: tuple[float, float] = (4.0, 3.0)
) -> tuple[float, float]:
    """Return (hfov_deg, vfov_deg) from 35mm-equivalent focal length and aspect."""
    f35 = _finite_pos(focal_35mm, "focal_35mm")
    aw, ah = _finite_pos(aspect[0], "aspect_w"), _finite_pos(aspect[1], "aspect_h")
    diag_35 = math.hypot(36.0, 24.0)
    scale = diag_35 / math.hypot(aw, ah)
    sensor_w, sensor_h = aw * scale, ah * scale
    hfov = math.degrees(2.0 * math.atan(sensor_w / (2.0 * f35)))
    vfov = math.degrees(2.0 * math.atan(sensor_h / (2.0 * f35)))
    return round(hfov, 3), round(vfov, 3)


def focal_px(width_px: float, hfov_deg: float) -> float:
    """Horizontal focal length in pixels for a pinhole camera."""
    w = _finite_pos(width_px, "width_px")
    fov = _finite_pos(hfov_deg, "hfov_deg")
    if fov >= 179.0:
        raise ValueError(f"hfov_deg must be < 179: {fov}")
    return (w * 0.5) / math.tan(math.radians(fov * 0.5))


def size_from_distance(
    span_px: float, distance_m: float, width_px: float, hfov_deg: float
) -> float:
    """Estimate physical object size (m) from pixel span and known distance."""
    span = _finite_pos(span_px, "span_px")
    dist = _finite_pos(distance_m, "distance_m")
    return dist * span / focal_px(width_px, hfov_deg)


def distance_from_size(
    real_size_m: float,
    span_px: float,
    width_px: float,
    hfov_deg: float,
    *,
    size_tol_frac: float = 0.10,
) -> dict[str, float]:
    """Estimate camera distance (m) and uncertainty band from a known object size."""
    size = _finite_pos(real_size_m, "real_size_m")
    span = _finite_pos(span_px, "span_px")
    if not math.isfinite(size_tol_frac) or not 0.0 <= size_tol_frac < 0.9:
        raise ValueError("size_tol_frac must be in [0, 0.9)")
    f = focal_px(width_px, hfov_deg)
    dist = size * f / span
    return {
        "distance_m": round(dist, 2),
        "min_distance_m": round(dist * (1.0 - size_tol_frac), 2),
        "max_distance_m": round(dist * (1.0 + size_tol_frac), 2),
        "focal_px": round(f, 2),
    }


def distance_ring_points(
    obj_lat: float, obj_lon: float, distance_m: float, n_points: int = 72
) -> list[tuple[float, float]]:
    """Sample a closed circle of possible camera positions around a known object."""
    geo_math._validate_latlon(obj_lat, obj_lon)
    dist = _finite_pos(distance_m, "distance_m")
    if dist > 100_000.0:
        raise ValueError("distance_m exceeds 100 km ring limit")
    if n_points < 8:
        raise ValueError("n_points must be >= 8")
    return [
        geo_math.step_along_bearing(obj_lat, obj_lon, i * 360.0 / n_points, dist)
        for i in range(n_points)
    ]


def predict_landmarks_in_frame(
    cam_lat: float,
    cam_lon: float,
    cam_elev_m: float,
    heading_deg: float,
    hfov_deg: float,
    width_px: int,
    height_px: int,
    landmarks: Sequence[dict[str, Any]],
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    refraction_k: float = 0.13,
    occlude_az_tol_deg: float = 1.5,
) -> list[FramePrediction]:
    """Project 3D landmarks into camera pixels and flag foreground occluders."""
    geo_math._validate_latlon(cam_lat, cam_lon)
    f = focal_px(float(width_px), hfov_deg)
    cx, cy = width_px * 0.5, height_px * 0.5
    cos_r, sin_r = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    raw_items: list[tuple[str, float, float, float, float, float, bool]] = []

    for row in landmarks:
        name = str(row["name"])
        lat, lon = float(row["lat"]), float(row["lon"])
        elev = float(row.get("elev_m", cam_elev_m))
        dist = max(1e-3, geo_math.distance_m(cam_lat, cam_lon, lat, lon))
        brg = geo_math.bearing_between(cam_lat, cam_lon, lat, lon)
        drop = (1.0 - refraction_k) * (dist * dist) / (2.0 * geo_math.EARTH_RADIUS_M)
        elev_ang = math.degrees(math.atan2(elev - drop - cam_elev_m, dist))
        d_az = (brg - heading_deg + 180.0) % 360.0 - 180.0
        in_front = abs(d_az) < 89.0
        if in_front:
            dx = f * math.tan(math.radians(d_az))
            dy = -f * math.tan(math.radians(elev_ang - pitch_deg)) / max(
                math.cos(math.radians(d_az)), 1e-4
            )
            px = cx + dx * cos_r - dy * sin_r
            py = cy + dx * sin_r + dy * cos_r
            in_frame = 0.0 <= px <= width_px and 0.0 <= py <= height_px
        else:
            px, py, in_frame = float("nan"), float("nan"), False
        raw_items.append((name, px, py, brg, dist, elev_ang, in_frame))

    predictions: list[FramePrediction] = []
    for name, px, py, brg, dist, elev_ang, in_frame in raw_items:
        blocker: str | None = None
        for o_name, _opx, _opy, o_brg, o_dist, o_elev, _ in raw_items:
            if o_name == name or o_dist >= dist:
                continue
            az_gap = abs((o_brg - brg + 180.0) % 360.0 - 180.0)
            if az_gap <= occlude_az_tol_deg and o_elev >= elev_ang:
                blocker = o_name
                break
        predictions.append(
            FramePrediction(name, px, py, brg, dist, elev_ang, in_frame, blocker)
        )
    return predictions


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
    p0, p1 = pts[0], pts[-1]
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 10.0:
        raise ValueError("line endpoints must be at least 10m apart")
    return lat0, lon0, kx, p0, vec / length


def _spacing_score(
    cam_xy: tuple[float, float],
    p0: np.ndarray,
    u_line: np.ndarray,
    ray_angles: np.ndarray,
    heading_rad: float,
    spacing_m: float | None,
    anchor_s: float | None = None,
    anchor_idx: int = 0,
) -> tuple[float, float, float]:
    """Evaluate how evenly rays from cam_xy intersect the line along u_line."""
    cx, cy = cam_xy
    az = heading_rad + ray_angles
    rx, ry = np.sin(az), np.cos(az)
    dx, dy = p0[0] - cx, p0[1] - cy
    ux, uy = float(u_line[0]), float(u_line[1])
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
    if spacing_m is not None:
        cost += 0.75 * abs(mean_s - spacing_m) / spacing_m
    if anchor_s is not None:
        cost += 0.5 * abs(float(s[anchor_idx]) - anchor_s) / max(mean_s, 10.0)
    return cost, mean_s, cv


def _best_heading_for_cam(
    cam_xy: tuple[float, float],
    p0: np.ndarray,
    u_line: np.ndarray,
    ray_angles: np.ndarray,
    spacing_m: float | None,
    anchor_s: float | None = None,
    anchor_idx: int = 0,
) -> tuple[float, float, float, float]:
    """Find best viewing heading toward the line for a single camera candidate."""
    cx, cy = cam_xy
    if anchor_s is not None:
        anchor_xy = p0 + anchor_s * u_line
        bearing_to_anchor = math.atan2(float(anchor_xy[0]) - cx, float(anchor_xy[1]) - cy)
        hdg = bearing_to_anchor - float(ray_angles[anchor_idx])
        cost, mean_s, cv = _spacing_score(
            cam_xy, p0, u_line, ray_angles, hdg, spacing_m, anchor_s, anchor_idx
        )
        return (cost, hdg, mean_s, cv)

    dx, dy = p0[0] - cx, p0[1] - cy
    proj = dx * float(u_line[0]) + dy * float(u_line[1])
    foot_x = p0[0] - proj * float(u_line[0])
    foot_y = p0[1] - proj * float(u_line[1])
    base_az = math.atan2(foot_x - cx, foot_y - cy)

    best = (math.inf, 0.0, 0.0, math.inf)
    for delta_deg in np.linspace(-70.0, 70.0, 57):
        hdg = base_az + math.radians(float(delta_deg))
        cost, mean_s, cv = _spacing_score(
            cam_xy, p0, u_line, ray_angles, hdg, spacing_m
        )
        if cost < best[0]:
            best = (cost, hdg, mean_s, cv)
    if not math.isfinite(best[0]):
        return best
    center_h = best[1]
    for delta_deg in np.linspace(-2.5, 2.5, 21):
        hdg = center_h + math.radians(float(delta_deg))
        cost, mean_s, cv = _spacing_score(
            cam_xy, p0, u_line, ray_angles, hdg, spacing_m
        )
        if cost < best[0]:
            best = (cost, hdg, mean_s, cv)
    return best


def _eval_grid_topk(
    alongs: np.ndarray,
    perps: np.ndarray,
    mid: np.ndarray,
    u_line: np.ndarray,
    n_perp: np.ndarray,
    p0: np.ndarray,
    ray_angles: np.ndarray,
    spacing_m: float | None,
    anchor_s: float | None,
    anchor_idx: int,
    min_perp: float,
    top_k: int = 1,
) -> list[tuple[float, float, float, float, float, float]]:
    rows: list[tuple[float, float, float, float, float, float]] = []
    for a in alongs:
        for p_off in perps:
            if abs(float(p_off)) < min_perp:
                continue
            xy = mid + float(a) * u_line + float(p_off) * n_perp
            cost, hdg, mean_s, cv = _best_heading_for_cam(
                (float(xy[0]), float(xy[1])),
                p0, u_line, ray_angles, spacing_m, anchor_s, anchor_idx,
            )
            if math.isfinite(cost):
                rows.append((cost, float(a), float(p_off), hdg, mean_s, cv))
    rows.sort(key=lambda r: r[0])
    return rows[:top_k]


def _refine_spacing_fov(
    fov: float,
    cols: np.ndarray,
    img_width_px: int,
    alongs: np.ndarray,
    perps: np.ndarray,
    mid: np.ndarray,
    u_line: np.ndarray,
    n_perp: np.ndarray,
    p0: np.ndarray,
    spacing_m: float | None,
    anchor_s: float | None,
    anchor_index: int,
    coarse_step_m: float,
    refine_step_m: float,
) -> tuple[float, float, float, float, float, float] | None:
    f = focal_px(float(img_width_px), float(fov))
    ray_angles = np.arctan2(cols - img_width_px * 0.5, f)
    seeds = _eval_grid_topk(
        alongs, perps, mid, u_line, n_perp, p0, ray_angles,
        spacing_m, anchor_s, anchor_index, 10.0, top_k=6,
    )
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
                if anchor_s is not None
                else np.array([0.0])
            )
            fp = np.arange(bp - 2.0 * step, bp + 2.0 * step + 1e-6, step)
            cand = _eval_grid_topk(
                fa, fp, mid, u_line, n_perp, p0, ray_angles,
                spacing_m, anchor_s, anchor_index, 5.0, top_k=1,
            )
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
    cols = np.asarray(pier_cols_px, dtype=np.float64).ravel()
    if cols.size < 4 or not np.all(np.isfinite(cols)):
        raise ValueError("pier_cols_px needs at least 4 finite pixel columns")
    if img_width_px <= 0:
        raise ValueError("img_width_px must be positive")
    if not 0 <= anchor_index < cols.size:
        raise ValueError("anchor_index out of range")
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
        found = _refine_spacing_fov(
            float(fov), cols, img_width_px, alongs, perps, mid, u_line, n_perp, p0,
            spacing_m, anchor_s, anchor_index, coarse_step_m, refine_step_m,
        )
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
