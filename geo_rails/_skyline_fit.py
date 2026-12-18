"""Roll-aware skyline matching, DEM corridor scanning and proof overlays.

Solves camera roll jointly with vertical pitch offset in closed form across all
360 headings in vectorized NumPy, eliminating the 1-degree phone-tilt failure
mode where a level-camera skyline matcher buries the true site.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw

from . import geo_math

if TYPE_CHECKING:
    from .skyline import DEMGrid

__all__ = [
    "CorridorCluster",
    "match_skyline_roll",
    "rank_skyline_sites",
    "render_skyline_overlay",
    "scan_terrain_corridor",
]


@dataclass(frozen=True)
class CorridorCluster:
    """Cluster of DEM corridor points matching terrain relief criteria."""

    lat: float
    lon: float
    hit_count: int
    extent_m: float
    relief_deg: float
    max_elev_deg: float
    flat_frac: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "lat": round(self.lat, 6),
            "lon": round(self.lon, 6),
            "hit_count": self.hit_count,
            "extent_m": round(self.extent_m, 1),
            "relief_deg": round(self.relief_deg, 3),
            "max_elev_deg": round(self.max_elev_deg, 3),
            "flat_frac": round(self.flat_frac, 3),
        }


def _validate_roll_inputs(
    photo: np.ndarray,
    horizon: np.ndarray,
    fov_candidates: Sequence[float],
    roll_max_deg: float,
    aspect_ratio: float,
    heading_step_deg: float,
) -> None:
    if photo.size < 4 or horizon.size < 4:
        raise ValueError("ridge and horizon need at least four samples")
    if not np.all(np.isfinite(photo)) or not np.all(np.isfinite(horizon)):
        raise ValueError("ridge and horizon must be finite")
    if not fov_candidates or any(
        not math.isfinite(f) or not 1.0 <= f <= 170.0 for f in fov_candidates
    ):
        raise ValueError("fov_candidates must be finite degrees in [1, 170]")
    if not math.isfinite(roll_max_deg) or not 0.0 <= roll_max_deg <= 15.0:
        raise ValueError("roll_max_deg must be in [0, 15]")
    if not math.isfinite(aspect_ratio) or not 0.2 <= aspect_ratio <= 5.0:
        raise ValueError("aspect_ratio must be in [0.2, 5.0]")
    if not math.isfinite(heading_step_deg) or not 0.1 <= heading_step_deg <= 15.0:
        raise ValueError("heading_step_deg must be in [0.1, 15.0]")


def _photo_to_deg(
    photo: np.ndarray, fov_deg: float, aspect_ratio: float, photo_is_deg: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return horizontal angular offsets and vertical elevation angles (deg)."""
    half_hfov = math.radians(fov_deg * 0.5)
    focal_norm = 0.5 / math.tan(half_hfov)
    u = np.linspace(-0.5, 0.5, photo.size, dtype=np.float64)
    x_deg = np.degrees(np.arctan2(u, focal_norm))
    if photo_is_deg:
        return x_deg, photo.astype(np.float64)
    v = (photo - 0.5) / aspect_ratio
    y_deg = np.degrees(np.arctan2(v, focal_norm))
    return x_deg, y_deg


def _sample_windows(
    horizon: np.ndarray, headings: np.ndarray, x_deg: np.ndarray
) -> np.ndarray:
    """Interpolate DEM horizon for every (heading, sample) in one matrix."""
    bearings = (headings[:, None] + x_deg[None, :]) % 360.0
    base = np.arange(horizon.size, dtype=np.float64) * 360.0 / horizon.size
    ext_x = np.append(base, 360.0)
    ext_y = np.concatenate([horizon, horizon[:1]])
    return np.interp(bearings, ext_x, ext_y)


def _solve_fov_batch(
    photo_deg: np.ndarray,
    x_deg: np.ndarray,
    windows: np.ndarray,
    headings: np.ndarray,
    fov_deg: float,
    roll_max_deg: float,
) -> dict[str, float]:
    """Vectorized closed-form pitch + clamped-roll fit over all headings."""
    diff = photo_deg[None, :] - windows  # (H, N)
    mean_diff = np.mean(diff, axis=1)
    resid0 = diff - mean_diff[:, None]
    rms0 = np.sqrt(np.mean(resid0 * resid0, axis=1))

    xc = x_deg - float(np.mean(x_deg))
    denom = float(np.dot(xc, xc))
    if roll_max_deg > 0.0 and denom > 1e-12:
        slope_raw = (resid0 @ xc) / denom
        slope_lim = math.tan(math.radians(roll_max_deg))
        slope = np.clip(slope_raw, -slope_lim, slope_lim)
    else:
        slope = np.zeros(headings.size, dtype=np.float64)

    resid = resid0 - slope[:, None] * xc[None, :]
    rms = np.sqrt(np.mean(resid * resid, axis=1))

    # Pearson correlation between derolled photo profile and DEM window.
    derolled = photo_deg[None, :] - slope[:, None] * xc[None, :]
    dc = derolled - np.mean(derolled, axis=1, keepdims=True)
    wc = windows - np.mean(windows, axis=1, keepdims=True)
    num = np.sum(dc * wc, axis=1)
    den = np.linalg.norm(dc, axis=1) * np.linalg.norm(wc, axis=1)
    corr = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    scores = np.maximum(0.0, corr) * np.exp(-rms / 2.5)

    idx = int(np.argmax(scores))
    roll_deg = math.degrees(math.atan(float(slope[idx])))
    return {
        "best_heading_deg": round(float(headings[idx]), 3),
        "best_fov_deg": float(fov_deg),
        "roll_deg": round(roll_deg, 4),
        "pitch_offset_deg": round(float(-mean_diff[idx]), 4),
        "rms_deg": round(float(rms[idx]), 4),
        "zero_roll_rms_deg": round(float(rms0[idx]), 4),
        "corr": round(float(corr[idx]), 5),
        "score": round(float(scores[idx]), 5),
    }


def match_skyline_roll(
    photo_ridge: np.ndarray,
    horizon_360: np.ndarray,
    *,
    fov_candidates: Sequence[float] = (45.0, 60.0, 75.0),
    roll_max_deg: float = 2.0,
    aspect_ratio: float = 4.0 / 3.0,
    heading_step_deg: float = 1.0,
    photo_is_deg: bool = False,
) -> dict[str, float]:
    """Fit heading, FOV, vertical pitch offset and bounded camera roll."""
    photo = np.asarray(photo_ridge, dtype=np.float64).ravel()
    horizon = np.asarray(horizon_360, dtype=np.float64).ravel()
    _validate_roll_inputs(
        photo, horizon, fov_candidates, roll_max_deg, aspect_ratio, heading_step_deg
    )
    headings = np.arange(0.0, 360.0, heading_step_deg, dtype=np.float64)
    best: dict[str, float] | None = None
    for fov in fov_candidates:
        x_deg, photo_deg = _photo_to_deg(photo, float(fov), aspect_ratio, photo_is_deg)
        windows = _sample_windows(horizon, headings, x_deg)
        cand = _solve_fov_batch(
            photo_deg, x_deg, windows, headings, float(fov), roll_max_deg
        )
        if best is None or cand["score"] > best["score"]:
            best = cand
    assert best is not None
    return best


def _cluster_hits(
    hits: list[dict[str, float]], cluster_km: float
) -> list[CorridorCluster]:
    """Greedy spatial clustering recording cluster extent_m for fit-radius checks."""
    ordered = sorted(hits, key=lambda h: -h["relief_deg"])
    used = [False] * len(ordered)
    clusters: list[CorridorCluster] = []
    thresh_m = cluster_km * 1000.0
    for i, seed in enumerate(ordered):
        if used[i]:
            continue
        used[i] = True
        members = [seed]
        for j in range(i + 1, len(ordered)):
            if used[j]:
                continue
            d = geo_math.distance_m(
                seed["lat"], seed["lon"], ordered[j]["lat"], ordered[j]["lon"]
            )
            if d <= thresh_m:
                used[j] = True
                members.append(ordered[j])
        extent = max(
            (
                geo_math.distance_m(seed["lat"], seed["lon"], m["lat"], m["lon"])
                for m in members
            ),
            default=0.0,
        )
        clusters.append(
            CorridorCluster(
                lat=seed["lat"],
                lon=seed["lon"],
                hit_count=len(members),
                extent_m=extent,
                relief_deg=seed["relief_deg"],
                max_elev_deg=seed["max_elev_deg"],
                flat_frac=seed["flat_frac"],
            )
        )
    return clusters


def scan_terrain_corridor(
    dem_grid: DEMGrid,
    points: Sequence[tuple[float, float]],
    *,
    max_dist_km: float = 15.0,
    min_relief_deg: float = 2.5,
    max_relief_deg: float = 45.0,
    min_flat_frac: float = 0.0,
    flat_thresh_deg: float = 2.0,
    cluster_km: float = 3.5,
    n_az: int = 180,
) -> list[CorridorCluster]:
    """Filter candidate corridor coordinates by DEM horizon shape and cluster hits."""
    from .skyline import SkylineError, raycast_horizon

    if not math.isfinite(cluster_km) or cluster_km <= 0.0:
        raise ValueError("cluster_km must be positive")
    if not 0.0 <= min_flat_frac <= 1.0:
        raise ValueError("min_flat_frac must be in [0, 1]")
    hits: list[dict[str, float]] = []
    for lat, lon in points:
        geo_math._validate_latlon(lat, lon)
        try:
            hor = raycast_horizon(
                dem_grid, lat, lon, n_az=n_az, max_dist_km=max_dist_km
            )
        except SkylineError:
            continue
        relief = float(np.max(hor) - np.min(hor))
        max_el = float(np.max(hor))
        flat_frac = float(np.mean(hor <= flat_thresh_deg))
        if min_relief_deg <= relief <= max_relief_deg and flat_frac >= min_flat_frac:
            hits.append(
                {
                    "lat": float(lat),
                    "lon": float(lon),
                    "relief_deg": relief,
                    "max_elev_deg": max_el,
                    "flat_frac": flat_frac,
                }
            )
    return _cluster_hits(hits, cluster_km)


def rank_skyline_sites(
    photo_ridge: np.ndarray,
    sites: Sequence[tuple[float, float]],
    dem_grid: DEMGrid,
    *,
    fov_candidates: Sequence[float] = (45.0, 60.0, 75.0),
    roll_max_deg: float = 2.0,
    max_dist_km: float = 15.0,
    aspect_ratio: float = 4.0 / 3.0,
    n_az: int = 360,
    top_k: int = 10,
    photo_is_deg: bool = False,
) -> list[dict[str, Any]]:
    """Batch-rank candidate camera coordinates by roll-aware skyline match."""
    from .skyline import SkylineError, raycast_horizon

    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    ranked: list[dict[str, Any]] = []
    for lat, lon in sites:
        geo_math._validate_latlon(lat, lon)
        try:
            horizon = raycast_horizon(
                dem_grid, lat, lon, n_az=n_az, max_dist_km=max_dist_km
            )
        except SkylineError:
            continue
        fit = match_skyline_roll(
            photo_ridge,
            horizon,
            fov_candidates=fov_candidates,
            roll_max_deg=roll_max_deg,
            aspect_ratio=aspect_ratio,
            photo_is_deg=photo_is_deg,
        )
        ranked.append({"lat": float(lat), "lon": float(lon), **fit})
    ranked.sort(key=lambda row: (-row["score"], row["rms_deg"]))
    return ranked[:top_k]


def render_skyline_overlay(
    image_path: str | Path,
    photo_ridge: np.ndarray,
    horizon_360: np.ndarray,
    match_result: dict[str, float],
    out_path: str | Path,
    *,
    title: str = "",
) -> Path:
    """Draw the extracted photo ridge (cyan) and fitted DEM ridge (amber) on photo."""
    src = Path(image_path)
    with Image.open(src) as raw:
        im = raw.convert("RGB")
    w, h = im.size
    aspect = w / max(1.0, float(h))
    photo = np.asarray(photo_ridge, dtype=np.float64).ravel()
    horizon = np.asarray(horizon_360, dtype=np.float64).ravel()

    fov = float(match_result["best_fov_deg"])
    heading = float(match_result["best_heading_deg"])
    roll = float(match_result.get("roll_deg", 0.0))
    pitch = float(match_result.get("pitch_offset_deg", 0.0))

    x_deg, _ = _photo_to_deg(photo, fov, aspect, photo_is_deg=False)
    xc = x_deg - float(np.mean(x_deg))
    dem_win = _sample_windows(horizon, np.array([heading]), x_deg)[0]
    predicted_deg = dem_win - pitch + math.tan(math.radians(roll)) * xc
    focal_norm = 0.5 / math.tan(math.radians(fov * 0.5))
    pred_norm = 0.5 + aspect * focal_norm * np.tan(np.radians(predicted_deg))

    xs = np.linspace(0.0, w - 1.0, photo.size)
    photo_pts = [(float(x), float((1.0 - y) * (h - 1))) for x, y in zip(xs, photo, strict=True)]
    dem_pts = [
        (float(x), float(np.clip((1.0 - y) * (h - 1), 0.0, h - 1.0)))
        for x, y in zip(xs, pred_norm, strict=True)
    ]

    draw = ImageDraw.Draw(im)
    if len(photo_pts) >= 2:
        draw.line(photo_pts, fill=(0, 230, 255), width=2)
        draw.line(dem_pts, fill=(255, 165, 0), width=3)
    banner = title or (
        f"hdg={heading:.1f}deg fov={fov:.0f}deg roll={roll:+.2f}deg "
        f"rms={match_result.get('rms_deg', 0.0):.2f}deg"
    )
    draw.rectangle((0, 0, w, 28), fill=(18, 18, 22))
    draw.text((8, 6), banner[:120], fill=(245, 245, 245))
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, format="PNG")
    return dest
