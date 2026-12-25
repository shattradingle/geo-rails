"""Multi-ray geometric resection with 2-point alignments and confidence error ellipses.

Extends classic surveying resection by intersection (TracePoint / Bellingcat):
- 2-point vertical photo alignment rays (foreground + background map points; zero
  focal-length or heading calibration required!)
- Explicit sighting bearing rays (2..12 rays)
- Weighted least-squares camera origin in local ENU coordinates
- Gaussian-approximation 80% and 95% confidence error ellipses from normal-equation covariance
- Leave-one-out outlier detection for >=4 rays
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import geo_math

__all__ = [
    "AlignmentRay",
    "SightingRay",
    "ellipse_polygon",
    "intersect_alignment_rays",
]

_M_PER_DEG_LAT = math.radians(1.0) * geo_math.EARTH_RADIUS_M
_M_PER_DEG_LON = math.radians(1.0) * geo_math.EARTH_RADIUS_M
_CHI2_80_DF2 = 3.2188758248682006  # -2 * ln(1 - 0.80)
_CHI2_95_DF2 = 5.991464547107979   # -2 * ln(1 - 0.95)
MIN_CROSSING_DEG = 1.0


@dataclass(frozen=True)
class AlignmentRay:
    """Line-of-sight defined by two map landmarks aligned vertically in the photo."""

    name: str
    near_lat: float
    near_lon: float
    far_lat: float
    far_lon: float
    weight: float = 1.0

    def bearing_deg(self) -> float:
        """Compass bearing from the camera looking through near toward far."""
        return geo_math.bearing_between(
            self.near_lat, self.near_lon, self.far_lat, self.far_lon
        )


@dataclass(frozen=True)
class SightingRay:
    """Line-of-sight defined by a single map landmark and known camera-to-landmark bearing."""

    name: str
    lat: float
    lon: float
    bearing_deg_val: float
    weight: float = 1.0

    def bearing_deg(self) -> float:
        return self.bearing_deg_val % 360.0


RayInput = AlignmentRay | SightingRay | dict[str, Any]


def _coerce_ray(raw: RayInput) -> AlignmentRay | SightingRay:
    if isinstance(raw, (AlignmentRay, SightingRay)):
        return raw
    if not isinstance(raw, dict):
        raise TypeError("ray must be AlignmentRay, SightingRay or dict")
    name = str(raw.get("name") or "").strip()
    if not name:
        raise ValueError("ray name must be non-blank")
    weight = float(raw.get("weight", 1.0))
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError(f"ray weight must be positive: {weight!r}")
    if "near_lat" in raw and "far_lat" in raw:
        nlat, nlon = float(raw["near_lat"]), float(raw["near_lon"])
        flat, flon = float(raw["far_lat"]), float(raw["far_lon"])
        geo_math._validate_latlon(nlat, nlon)
        geo_math._validate_latlon(flat, flon)
        if geo_math.distance_m(nlat, nlon, flat, flon) < 2.0:
            raise ValueError(f"alignment ray {name!r} near/far points are too close (<2m)")
        return AlignmentRay(name, nlat, nlon, flat, flon, weight)
    if "lat" in raw and "bearing_deg" in raw:
        lat, lon = float(raw["lat"]), float(raw["lon"])
        brg = float(raw["bearing_deg"])
        geo_math._validate_latlon(lat, lon)
        if not math.isfinite(brg):
            raise ValueError("bearing_deg must be finite")
        return SightingRay(name, lat, lon, brg % 360.0, weight)
    raise ValueError("ray dict needs either (near_lat,near_lon,far_lat,far_lon) or (lat,lon,bearing_deg)")


def _ray_anchor(ray: AlignmentRay | SightingRay) -> tuple[float, float]:
    return (ray.near_lat, ray.near_lon) if isinstance(ray, AlignmentRay) else (ray.lat, ray.lon)


def _max_crossing(bearings: Sequence[float]) -> float:
    best = 0.0
    for i, a in enumerate(bearings):
        for b in bearings[i + 1 :]:
            diff = abs(a - b) % 180.0
            best = max(best, min(diff, 180.0 - diff))
    return best


def _solve_enu(
    anchors_xy: Sequence[tuple[float, float]],
    bearings: Sequence[float],
    weights: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted least-squares line intersection returning (xy, residuals_m, A_weighted)."""
    rows: list[list[float]] = []
    rhs: list[float] = []
    unit_normals: list[tuple[float, float, float, float]] = []
    for (ex, ny), brg, w in zip(anchors_xy, bearings, weights, strict=True):
        de, dn = math.sin(math.radians(brg)), math.cos(math.radians(brg))
        sw = math.sqrt(w)
        # Line normal is (dn, -de); perpendicular distance = dn*(x - ex) - de*(y - ny).
        rows.append([sw * dn, -sw * de])
        rhs.append(sw * (dn * ex - de * ny))
        unit_normals.append((ex, ny, de, dn))
    mat = np.asarray(rows, dtype=np.float64)
    vec = np.asarray(rhs, dtype=np.float64)
    sol, _res, rank, _sv = np.linalg.lstsq(mat, vec, rcond=None)
    if rank < 2 or not np.all(np.isfinite(sol)):
        raise ValueError("rays are degenerate or parallel; cannot intersect")
    gaps = np.array(
        [abs(dn * (sol[0] - ex) - de * (sol[1] - ny)) for ex, ny, de, dn in unit_normals],
        dtype=np.float64,
    )
    return sol, gaps, mat


def _error_ellipse(
    mat: np.ndarray,
    gaps: np.ndarray,
    anchors_xy: Sequence[tuple[float, float]],
    sol: np.ndarray,
    sigma_bearing_deg: float,
) -> dict[str, float]:
    """Compute Gaussian-approximation 80% and 95% confidence ellipses from normal matrix covariance."""
    normal = mat.T @ mat
    try:
        inv_normal = np.linalg.inv(normal)
    except np.linalg.LinAlgError:
        inv_normal = np.linalg.pinv(normal)

    # Combine empirical residual variance (when df > 0) with angular sighting noise floor.
    dists = [math.hypot(ex - float(sol[0]), ny - float(sol[1])) for ex, ny in anchors_xy]
    mean_dist = max(10.0, float(np.mean(dists)))
    floor_sigma = mean_dist * math.tan(math.radians(sigma_bearing_deg))
    n_rays = int(gaps.size)
    emp_sigma = (
        math.sqrt(float(np.sum(gaps * gaps)) / (n_rays - 2)) if n_rays >= 3 else 0.0
    )
    sigma_m = max(floor_sigma, emp_sigma)

    cov = (sigma_m * sigma_m) * inv_normal
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    l1 = max(1e-6, float(eigvals[order[0]]))
    l2 = max(1e-6, float(eigvals[order[1]]))
    v1 = eigvecs[:, order[0]]
    # Angle clockwise from North (ENU: east=v1[0], north=v1[1]).
    major_az = math.degrees(math.atan2(float(v1[0]), float(v1[1]))) % 180.0
    return {
        "sigma_m": round(sigma_m, 2),
        "semi_major_80_m": round(math.sqrt(l1 * _CHI2_80_DF2), 2),
        "semi_minor_80_m": round(math.sqrt(l2 * _CHI2_80_DF2), 2),
        "semi_major_95_m": round(math.sqrt(l1 * _CHI2_95_DF2), 2),
        "semi_minor_95_m": round(math.sqrt(l2 * _CHI2_95_DF2), 2),
        "major_axis_bearing_deg": round(major_az, 2),
    }


def ellipse_polygon(
    center_lat: float,
    center_lon: float,
    semi_major_m: float,
    semi_minor_m: float,
    major_bearing_deg: float,
    n_points: int = 48,
) -> list[tuple[float, float]]:
    """Sample a closed (lat, lon) polygon tracing an oriented ENU error ellipse."""
    geo_math._validate_latlon(center_lat, center_lon)
    if n_points < 8:
        raise ValueError("n_points must be >= 8")
    kx = _M_PER_DEG_LON * max(math.cos(math.radians(center_lat)), 1e-4)
    theta = math.radians(major_bearing_deg)
    sin_t, cos_t = math.sin(theta), math.cos(theta)
    pts: list[tuple[float, float]] = []
    for k in range(n_points):
        phi = 2.0 * math.pi * k / n_points
        u = semi_major_m * math.cos(phi)
        v = semi_minor_m * math.sin(phi)
        # Rotate major axis to compass bearing theta (sin_t east, cos_t north).
        east = u * sin_t + v * cos_t
        north = u * cos_t - v * sin_t
        pts.append(
            (
                round(center_lat + north / _M_PER_DEG_LAT, 7),
                round(center_lon + east / kx, 7),
            )
        )
    return pts


def _leave_one_out(
    rays: Sequence[AlignmentRay | SightingRay],
    anchors_xy: Sequence[tuple[float, float]],
    bearings: Sequence[float],
    weights: Sequence[float],
) -> list[dict[str, Any]]:
    if len(rays) < 4:
        return []
    out: list[dict[str, Any]] = []
    for drop_i, ray in enumerate(rays):
        sub_xy = [p for i, p in enumerate(anchors_xy) if i != drop_i]
        sub_b = [b for i, b in enumerate(bearings) if i != drop_i]
        sub_w = [w for i, w in enumerate(weights) if i != drop_i]
        try:
            _, gaps, _ = _solve_enu(sub_xy, sub_b, sub_w)
            rms = float(np.sqrt(np.mean(gaps * gaps)))
        except ValueError:
            continue
        out.append({"dropped": ray.name, "rms_without_m": round(rms, 2)})
    out.sort(key=lambda row: row["rms_without_m"])
    return out


def intersect_alignment_rays(
    rays: Sequence[RayInput],
    *,
    sigma_bearing_deg: float = 0.5,
    min_crossing_deg: float = MIN_CROSSING_DEG,
) -> dict[str, Any]:
    """Solve camera (lat, lon) and 80%/95% error ellipses from 2..12 alignment/sighting rays."""
    if not 2 <= len(rays) <= 12:
        raise ValueError("intersect_alignment_rays requires between 2 and 12 rays")
    if not math.isfinite(sigma_bearing_deg) or not 0.01 <= sigma_bearing_deg <= 15.0:
        raise ValueError("sigma_bearing_deg must be in [0.01, 15.0]")

    parsed = [_coerce_ray(r) for r in rays]
    anchors = [_ray_anchor(r) for r in parsed]
    bearings = [r.bearing_deg() for r in parsed]
    weights = [r.weight for r in parsed]

    crossing = _max_crossing(bearings)
    if crossing < min_crossing_deg:
        raise ValueError(f"rays too collinear: max crossing {crossing:.2f} deg < {min_crossing_deg}")

    lat0 = sum(a[0] for a in anchors) / len(anchors)
    lon0 = sum(a[1] for a in anchors) / len(anchors)
    kx = _M_PER_DEG_LON * max(math.cos(math.radians(lat0)), 1e-4)
    anchors_xy = [((lon - lon0) * kx, (lat - lat0) * _M_PER_DEG_LAT) for lat, lon in anchors]

    sol, gaps, mat = _solve_enu(anchors_xy, bearings, weights)
    cam_lat = float(lat0 + sol[1] / _M_PER_DEG_LAT)
    cam_lon = float(lon0 + sol[0] / kx)
    rms_m = float(np.sqrt(np.mean(gaps * gaps)))

    # Check whether the solved camera sits in front of each anchor along the viewing ray.
    behind_rays: list[str] = []
    for ray, (ex, ny), brg in zip(parsed, anchors_xy, bearings, strict=True):
        de, dn = math.sin(math.radians(brg)), math.cos(math.radians(brg))
        along = (ex - float(sol[0])) * de + (ny - float(sol[1])) * dn
        if along < 0.0:
            behind_rays.append(ray.name)

    ellipse = _error_ellipse(mat, gaps, anchors_xy, sol, sigma_bearing_deg)
    return {
        "lat": round(cam_lat, 7),
        "lon": round(cam_lon, 7),
        "ray_count": len(parsed),
        "crossing_deg": round(crossing, 2),
        "rms_residual_m": round(rms_m, 2),
        "error_radius_80_m": ellipse["semi_major_80_m"],
        "error_radius_95_m": ellipse["semi_major_95_m"],
        "error_ellipse": ellipse,
        "residuals_m": {
            ray.name: round(float(g), 2) for ray, g in zip(parsed, gaps, strict=True)
        },
        "behind_rays": behind_rays,
        "leave_one_out": _leave_one_out(parsed, anchors_xy, bearings, weights),
    }
