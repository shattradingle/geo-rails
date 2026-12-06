"""Vanishing-point vertical facade rectification for upward-tilted urban queries."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _vertical_segments(gray: np.ndarray, max_dev_deg: float = 30.0) -> np.ndarray:
    """Detect strong near-vertical line segments via OpenCV LSD."""
    h, w = gray.shape[:2]
    min_len = max(24.0, 0.08 * min(h, w))
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    raw, _, _, _ = lsd.detect(gray)
    if raw is None or len(raw) == 0:
        return np.empty((0, 4), dtype=np.float64)
    segs = raw.reshape(-1, 4).astype(np.float64)
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    lengths = np.hypot(dx, dy)
    dev_deg = np.degrees(np.arctan2(np.abs(dx), np.maximum(np.abs(dy), 1e-6)))
    keep = (lengths >= min_len) & (dev_deg <= max_dev_deg)
    kept = segs[keep]
    if len(kept) > 80:
        order = np.argsort(-lengths[keep])[:80]
        kept = kept[order]
    return kept


def vertical_deviation_deg(gray: np.ndarray) -> float:
    """Length-weighted mean deviation of near-vertical edges from true 90 degrees."""
    segs = _vertical_segments(gray)
    if len(segs) == 0:
        return 0.0
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    lengths = np.hypot(dx, dy)
    dev = np.degrees(np.arctan2(np.abs(dx), np.maximum(np.abs(dy), 1e-6)))
    return float(np.sum(dev * lengths) / max(float(np.sum(lengths)), 1e-6))


def _line_equations(segs: np.ndarray) -> np.ndarray:
    p1 = np.column_stack([segs[:, 0], segs[:, 1], np.ones(len(segs))])
    p2 = np.column_stack([segs[:, 2], segs[:, 3], np.ones(len(segs))])
    return np.cross(p1, p2)


def _vp_consensus_score(
    vp: tuple[float, float], segs: np.ndarray, tol_deg: float = 2.5
) -> float:
    mx = 0.5 * (segs[:, 0] + segs[:, 2])
    my = 0.5 * (segs[:, 1] + segs[:, 3])
    sx = segs[:, 2] - segs[:, 0]
    sy = segs[:, 3] - segs[:, 1]
    slen = np.hypot(sx, sy)
    rx = vp[0] - mx
    ry = vp[1] - my
    rlen = np.hypot(rx, ry)
    cos_a = np.abs(sx * rx + sy * ry) / np.maximum(slen * rlen, 1e-6)
    ang = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
    return float(np.sum(slen[ang <= tol_deg]))


def estimate_vertical_vp(gray: np.ndarray) -> tuple[float, float, float] | None:
    """Estimate the vertical vanishing point (vx, vy, tilt_deg) from converging lines."""
    h, w = gray.shape[:2]
    segs = _vertical_segments(gray)
    if len(segs) < 4:
        return None
    lines = _line_equations(segs)
    candidates: list[tuple[float, float]] = []
    n = min(len(lines), 40)
    for i in range(n):
        for j in range(i + 1, n):
            cross = np.cross(lines[i], lines[j])
            if abs(cross[2]) < 1e-6:
                continue
            vx, vy = float(cross[0] / cross[2]), float(cross[1] / cross[2])
            if not (math.isfinite(vx) and math.isfinite(vy)):
                continue
            if abs(vy - h / 2.0) < 0.45 * h or abs(vy) > 12.0 * h or abs(vx - w / 2.0) > 4.0 * w:
                continue
            candidates.append((vx, vy))
    if not candidates:
        return None
    step = max(1, len(candidates) // 160)
    sampled = candidates[::step]
    best_vp = max(sampled, key=lambda vp: _vp_consensus_score(vp, segs))
    total_len = float(np.sum(np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])))
    score = _vp_consensus_score(best_vp, segs)
    if score < 0.35 * total_len:
        return None
    focal = max(h, w) * 0.9
    dist_y = math.hypot(best_vp[0] - w / 2.0, best_vp[1] - h / 2.0)
    tilt_deg = math.degrees(math.atan2(focal, max(dist_y, 1.0)))
    return best_vp[0], best_vp[1], tilt_deg


def _rectify_homography(vx: float, vy: float, w: int, h: int) -> np.ndarray:
    cx, cy = w / 2.0, h / 2.0
    dx, dy = vx - cx, vy - cy
    d = math.hypot(dx, dy)
    if not math.isfinite(d) or d < 1e-3:
        raise ValueError("vanishing point coincides with image center")
    sign = -1.0 if dy < 0.0 else 1.0
    # Rotate centered coordinates so VP lies on (0, sign * d)
    angle = math.atan2(dx, dy) if sign > 0 else math.atan2(-dx, -dy)
    ca, sa = math.cos(angle), math.sin(angle)
    t_center = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
    rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    proj = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0 / (sign * d), 1.0]])
    h_raw = np.linalg.inv(t_center) @ proj @ rot @ t_center
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, h_raw).reshape(-1, 2)
    min_x, min_y = float(warped[:, 0].min()), float(warped[:, 1].min())
    max_x, max_y = float(warped[:, 0].max()), float(warped[:, 1].max())
    span_x, span_y = max(max_x - min_x, 1.0), max(max_y - min_y, 1.0)
    scale = min(w / span_x, h / span_y)
    tx = (w - span_x * scale) / 2.0 - min_x * scale
    ty = (h - span_y * scale) / 2.0 - min_y * scale
    fit = np.array([[scale, 0.0, tx], [0.0, scale, ty], [0.0, 0.0, 1.0]])
    return fit @ h_raw


def rectify_facade(
    image_path: str | Path,
    out_path: str | Path,
    *,
    min_tilt_deg: float = 4.0,
    max_tilt_deg: float = 45.0,
) -> dict[str, Any]:
    """Straighten converging verticals on an upward/downward-tilted architectural photo."""
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"image missing: {src}")
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot decode image: {src}")
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    before_dev = vertical_deviation_deg(gray)
    vp = estimate_vertical_vp(gray)
    if vp is None or before_dev < min_tilt_deg:
        return {"rectified": False, "path": str(src), "before_dev_deg": round(before_dev, 2), "reason": "no_strong_tilt"}
    vx, vy, tilt_deg = vp
    if not (min_tilt_deg <= tilt_deg <= max_tilt_deg):
        return {"rectified": False, "path": str(src), "tilt_deg": round(tilt_deg, 2), "reason": "tilt_out_of_bounds"}
    homography = _rectify_homography(vx, vy, w, h)
    warped = cv2.warpPerspective(bgr, homography, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((h, w), 255, dtype=np.uint8), homography, (w, h))
    valid_frac = float(np.mean(mask > 128))
    after_dev = vertical_deviation_deg(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
    if valid_frac < 0.55 or after_dev >= before_dev * 0.85:
        return {
            "rectified": False, "path": str(src), "tilt_deg": round(tilt_deg, 2),
            "before_dev_deg": round(before_dev, 2), "after_dev_deg": round(after_dev, 2),
            "valid_frac": round(valid_frac, 3), "reason": "warp_not_better",
        }
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), warped, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        return {"rectified": False, "path": str(src), "reason": "write_failed"}
    return {
        "rectified": True, "path": str(dst), "tilt_deg": round(tilt_deg, 2),
        "before_dev_deg": round(before_dev, 2), "after_dev_deg": round(after_dev, 2),
        "valid_frac": round(valid_frac, 3),
    }
