"""Single-image Manhattan-world camera auto-calibration from orthogonal vanishing points.

Recovers focal length (f_px / HFOV / VFOV), horizon line, camera roll and pitch
from a single EXIF-stripped photo using the Image of the Absolute Conic (IAC)
orthogonality constraint: (v1 - c) . (v2 - c) + f^2 = 0.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

__all__ = [
    "calibrate_from_image",
    "calibrate_from_vps",
    "intersect_segments",
]


def intersect_segments(
    seg_a: Sequence[float], seg_b: Sequence[float]
) -> tuple[float, float]:
    """Compute exact 2D intersection of two line segments (x1, y1, x2, y2)."""
    if len(seg_a) != 4 or len(seg_b) != 4:
        raise ValueError("each segment must be (x1, y1, x2, y2)")
    l1 = np.cross([seg_a[0], seg_a[1], 1.0], [seg_a[2], seg_a[3], 1.0])
    l2 = np.cross([seg_b[0], seg_b[1], 1.0], [seg_b[2], seg_b[3], 1.0])
    pt = np.cross(l1, l2)
    if abs(float(pt[2])) < 1e-9:
        raise ValueError("segments are parallel; vanishing point is at infinity")
    vx, vy = float(pt[0] / pt[2]), float(pt[1] / pt[2])
    if not (math.isfinite(vx) and math.isfinite(vy)):
        raise ValueError("non-finite vanishing point")
    return vx, vy


def calibrate_from_vps(
    vp1: tuple[float, float],
    vp2: tuple[float, float],
    width_px: int,
    height_px: int,
) -> dict[str, Any]:
    """Recover focal length, HFOV, VFOV, roll and pitch from 2 orthogonal horizontal VPs."""
    if width_px <= 0 or height_px <= 0:
        raise ValueError("width_px and height_px must be positive")
    x1, y1 = float(vp1[0]), float(vp1[1])
    x2, y2 = float(vp2[0]), float(vp2[1])
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("vanishing points must be finite")
    if math.hypot(x2 - x1, y2 - y1) < 10.0:
        raise ValueError("vanishing points are too close to define a horizon line")

    cx, cy = width_px * 0.5, height_px * 0.5
    # IAC orthogonality: (vp1 - c) . (vp2 - c) + f^2 = 0
    f2 = -((x1 - cx) * (x2 - cx) + (y1 - cy) * (y2 - cy))
    if f2 <= 1.0:
        raise ValueError(
            "vanishing points violate Manhattan orthogonality (f^2 <= 0); "
            "ensure vp1 and vp2 lie on opposite sides of the image center"
        )
    f_px = math.sqrt(f2)
    hfov = math.degrees(2.0 * math.atan((width_px * 0.5) / f_px))
    vfov = math.degrees(2.0 * math.atan((height_px * 0.5) / f_px))
    if not (5.0 <= hfov <= 165.0):
        raise ValueError(f"implied HFOV out of physical range: {hfov:.1f} deg")

    # Horizon line passing through vp1 and vp2.
    if x2 < x1:
        x1, y1, x2, y2 = x2, y2, x1, y1
    dx, dy = x2 - x1, y2 - y1
    roll_deg = math.degrees(math.atan2(dy, dx))
    # Signed perpendicular distance from principal point (cx, cy) to horizon line.
    line_len = math.hypot(dx, dy)
    # Positive pitch = camera tilted upward (horizon lies below image center cy).
    signed_y_offset = ((x2 - x1) * (y1 - cy) - (y2 - y1) * (x1 - cx)) / line_len
    pitch_deg = math.degrees(math.atan2(signed_y_offset, f_px))
    horizon_y_at_cx = y1 + (dy / dx) * (cx - x1) if abs(dx) > 1e-6 else cy

    return {
        "focal_px": round(f_px, 2),
        "hfov_deg": round(hfov, 2),
        "vfov_deg": round(vfov, 2),
        "roll_deg": round(roll_deg, 3),
        "pitch_deg": round(pitch_deg, 3),
        "horizon_y_px": round(horizon_y_at_cx, 2),
        "vp1": [round(x1, 2), round(y1, 2)],
        "vp2": [round(x2, 2), round(y2, 2)],
    }


def _detect_oblique_segments(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    min_len = max(20.0, 0.05 * min(h, w))
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    raw, _, _, _ = lsd.detect(gray)
    if raw is None or len(raw) == 0:
        return np.empty((0, 4), dtype=np.float64)
    segs = raw.reshape(-1, 4).astype(np.float64)
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    lengths = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(np.abs(dy), np.maximum(np.abs(dx), 1e-6)))
    # Exclude near-vertical lines (>65 deg from horizontal) and tiny noisy fragments.
    keep = (lengths >= min_len) & (ang <= 65.0)
    kept = segs[keep]
    if len(kept) > 90:
        kept = kept[np.argsort(-lengths[keep])[:90]]
    return kept


def _vp_inlier_weight(vp: tuple[float, float], segs: np.ndarray, tol_deg: float = 2.5) -> float:
    mx = 0.5 * (segs[:, 0] + segs[:, 2])
    my = 0.5 * (segs[:, 1] + segs[:, 3])
    sx = segs[:, 2] - segs[:, 0]
    sy = segs[:, 3] - segs[:, 1]
    slen = np.hypot(sx, sy)
    rx, ry = vp[0] - mx, vp[1] - my
    rlen = np.hypot(rx, ry)
    cos_a = np.abs(sx * rx + sy * ry) / np.maximum(slen * rlen, 1e-6)
    ang = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
    return float(np.sum(slen[ang <= tol_deg]))


def _refine_vp_lsq(
    vp: tuple[float, float], segs: np.ndarray, tol_deg: float = 2.5
) -> tuple[float, float]:
    """Length-weighted least-squares refit over all segments supporting vp."""
    mx = 0.5 * (segs[:, 0] + segs[:, 2])
    my = 0.5 * (segs[:, 1] + segs[:, 3])
    sx = segs[:, 2] - segs[:, 0]
    sy = segs[:, 3] - segs[:, 1]
    slen = np.hypot(sx, sy)
    rx, ry = vp[0] - mx, vp[1] - my
    rlen = np.hypot(rx, ry)
    cos_a = np.abs(sx * rx + sy * ry) / np.maximum(slen * rlen, 1e-6)
    ang = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
    inliers = segs[ang <= tol_deg]
    weights = slen[ang <= tol_deg]
    if len(inliers) < 2:
        return vp
    # Normalized line equation: nx * x + ny * y = nx * x1 + ny * y1
    dx = inliers[:, 2] - inliers[:, 0]
    dy = inliers[:, 3] - inliers[:, 1]
    ln = np.maximum(np.hypot(dx, dy), 1e-6)
    nx, ny = -dy / ln, dx / ln
    sw = np.sqrt(weights)
    mat = np.column_stack([sw * nx, sw * ny])
    rhs = sw * (nx * inliers[:, 0] + ny * inliers[:, 1])
    sol, _res, rank, _sv = np.linalg.lstsq(mat, rhs, rcond=None)
    if rank < 2 or not np.all(np.isfinite(sol)):
        return vp
    return float(sol[0]), float(sol[1])


def _best_vp_for_side(
    segs: np.ndarray, side: str, cx: float, cy: float, w: int, h: int
) -> tuple[tuple[float, float], float] | None:
    n = min(len(segs), 35)
    if n < 2:
        return None
    p1 = np.column_stack([segs[:n, 0], segs[:n, 1], np.ones(n)])
    p2 = np.column_stack([segs[:n, 2], segs[:n, 3], np.ones(n)])
    lines = np.cross(p1, p2)
    cands: list[tuple[float, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            cross = np.cross(lines[i], lines[j])
            if abs(cross[2]) < 1e-6:
                continue
            vx, vy = float(cross[0] / cross[2]), float(cross[1] / cross[2])
            if not (math.isfinite(vx) and math.isfinite(vy)):
                continue
            if abs(vy - cy) > 1.2 * h or abs(vx - cx) > 6.0 * w:
                continue
            if side == "left" and vx >= cx - 0.1 * w:
                continue
            if side == "right" and vx <= cx + 0.1 * w:
                continue
            cands.append((vx, vy))
    if not cands:
        return None
    step = max(1, len(cands) // 120)
    raw_vp = max(cands[::step], key=lambda vp: _vp_inlier_weight(vp, segs))
    refined = _refine_vp_lsq(raw_vp, segs)
    w_raw = _vp_inlier_weight(raw_vp, segs)
    w_ref = _vp_inlier_weight(refined, segs)
    return (refined, w_ref) if w_ref >= w_raw * 0.9 else (raw_vp, w_raw)


def calibrate_from_image(image_path: str | Path) -> dict[str, Any]:
    """Automatically estimate focal length, HFOV, roll and pitch from a single image."""
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"cannot read image: {image_path}")
    h, w = gray.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    segs = _detect_oblique_segments(gray)
    if len(segs) < 4:
        return {"ok": False, "reason": "insufficient_oblique_lines", "segment_count": int(len(segs))}
    left = _best_vp_for_side(segs, "left", cx, cy, w, h)
    right = _best_vp_for_side(segs, "right", cx, cy, w, h)
    if left is None or right is None:
        return {"ok": False, "reason": "missing_orthogonal_vp_pair", "segment_count": int(len(segs))}
    total_len = float(np.sum(np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])))
    support_ratio = min(1.0, (left[1] + right[1]) / max(total_len, 1e-6))
    try:
        calib = calibrate_from_vps(left[0], right[0], w, h)
    except ValueError as exc:
        return {"ok": False, "reason": str(exc), "segment_count": int(len(segs))}
    return {
        "ok": True,
        "segment_count": int(len(segs)),
        "support_ratio": round(support_ratio, 3),
        **calib,
    }
