"""Photogrammetry, China datum transforms, occlusion checks and pier-spacing resection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import geo_math
from ._pier_spacing import solve_camera_from_spacing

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
    scale = math.hypot(36.0, 24.0) / math.hypot(aw, ah)
    hfov = math.degrees(2.0 * math.atan((aw * scale) / (2.0 * f35)))
    vfov = math.degrees(2.0 * math.atan((ah * scale) / (2.0 * f35)))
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
    if dist > 100_000.0 or n_points < 8:
        raise ValueError("distance_m <= 100 km and n_points >= 8 required")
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
        if abs(d_az) < 89.0:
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
