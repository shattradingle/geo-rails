"""Multi-landmark pinhole camera resection in local ENU coordinates.

Six or more landmarks get an algebraic DLT initialisation; fewer fall back to a
multi-start search.  The final pose is refined by Levenberg-Marquardt, then
checked by leave-one-out (a misidentified building shows up as a bad drop) and
Monte Carlo pixel jitter.

Two-to-three ray bearing triangulation lives in ``_triangulate`` and is
re-exported here so callers only need the pose module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._triangulate import BearingRay, triangulate_bearings

__all__ = ["BearingRay", "triangulate_bearings"]

_M_PER_DEG_LAT = 110_574.0
_M_PER_DEG_LON = 111_320.0
_HUGE = 1.0e7


@dataclass(frozen=True)
class Landmark:
    name: str
    px: float
    py: float
    lat: float
    lon: float
    elev_m: float


def _coerce(landmarks: Sequence[Landmark]) -> list[Landmark]:
    rows: list[Landmark] = []
    for item in landmarks:
        if isinstance(item, Landmark):
            rows.append(item)
        else:
            rows.append(Landmark(*item))
    if len(rows) < 4:
        raise ValueError("at least 4 landmarks are required")
    for row in rows:
        if not all(math.isfinite(v) for v in (row.px, row.py, row.lat, row.lon, row.elev_m)):
            raise ValueError(f"landmark {row.name!r} has non-finite values")
    return rows


def _scene(landmarks: list[Landmark], init_lat: float | None, init_lon: float | None):
    lat0 = init_lat if init_lat is not None else sum(m.lat for m in landmarks) / len(landmarks)
    lon0 = init_lon if init_lon is not None else sum(m.lon for m in landmarks) / len(landmarks)
    kx = _M_PER_DEG_LON * math.cos(math.radians(lat0))
    points = np.array(
        [((m.lon - lon0) * kx, (m.lat - lat0) * _M_PER_DEG_LAT, m.elev_m) for m in landmarks]
    )
    obs = np.array([(m.px, m.py) for m in landmarks], dtype=float)
    return lat0, lon0, kx, points, obs


def _project(params: np.ndarray, pts: np.ndarray, width: int, height: int):
    e, n, u, yaw, pitch, roll, hfov = params
    ps, ts, rs = map(math.radians, (yaw, pitch, roll))
    focal = (width / 2) / math.tan(math.radians(min(max(abs(hfov), 5.0), 170.0)) / 2)
    fwd = np.array([math.sin(ps) * math.cos(ts), math.cos(ps) * math.cos(ts), math.sin(ts)])
    r0 = np.array([math.cos(ps), -math.sin(ps), 0.0])
    u0 = np.cross(r0, fwd)
    right = r0 * math.cos(rs) + u0 * math.sin(rs)
    up = -r0 * math.sin(rs) + u0 * math.cos(rs)
    v = pts - np.array([e, n, u])
    depth = v @ fwd
    safe = np.where(depth > 1e-3, depth, 1.0)
    uv = np.stack(
        [width / 2 + focal * (v @ right) / safe, height / 2 - focal * (v @ up) / safe], axis=1
    )
    return uv, depth > 1e-3


def _residuals(params, pts, obs, width, height) -> np.ndarray:
    uv, visible = _project(params, pts, width, height)
    res = (uv - obs).ravel()
    # Behind the camera is impossible, but a finite penalty keeps LM gradients sane.
    res[~np.repeat(visible, 2)] = _HUGE
    return res


def _lm(p0, pts, obs, width, height, iters=140):
    p = np.asarray(p0, dtype=float).copy()
    steps = np.array([0.5, 0.5, 0.5, 0.05, 0.05, 0.05, 0.05])
    lam = 1e-2
    r = _residuals(p, pts, obs, width, height)
    cost = float(r @ r)
    jac = None
    for _ in range(iters):
        jac = np.empty((r.size, 7))
        for k in range(7):
            probe = p.copy()
            probe[k] += steps[k]
            jac[:, k] = (_residuals(probe, pts, obs, width, height) - r) / steps[k]
        normal = jac.T @ jac
        grad = jac.T @ r
        delta = None
        for _ in range(8):
            try:
                delta = -np.linalg.solve(
                    normal + lam * np.diag(np.diag(normal) + 1e-9), grad
                )
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            cand = p + delta
            rc = _residuals(cand, pts, obs, width, height)
            cc = float(rc @ rc)
            if cc < cost:
                p, r, cost, lam = cand, rc, cc, max(lam / 3.0, 1e-7)
                break
            lam *= 4
        if delta is None or float(np.abs(delta).max()) < 1e-5:
            break
    return p, cost, jac


def _dlt_start(pts, obs, width, height, fallback_hfov):
    """Algebraic camera centre + Kabsch orientation, used as a global multi-start."""
    if len(pts) < 6:
        return None
    u = (obs[:, 0] - width / 2) / width
    v = (obs[:, 1] - height / 2) / width
    rows = []
    for (x, y, z), uu, vv in zip(pts, u, v, strict=True):
        rows.append([x, y, z, 1, 0, 0, 0, 0, -uu * x, -uu * y, -uu * z, -uu])
        rows.append([0, 0, 0, 0, x, y, z, 1, -vv * x, -vv * y, -vv * z, -vv])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
    proj = vt[-1].reshape(3, 4)
    centre, *_ = np.linalg.lstsq(proj[:, :3], -proj[:, 3], rcond=None)
    if not np.all(np.isfinite(centre)):
        return None
    focal = (width / 2) / math.tan(math.radians(fallback_hfov) / 2)
    cam = np.stack(
        [(obs[:, 0] - width / 2) / focal, -(obs[:, 1] - height / 2) / focal, np.ones(len(pts))],
        axis=1,
    )
    world = pts - centre
    cam /= np.linalg.norm(cam, axis=1, keepdims=True)
    world /= np.linalg.norm(world, axis=1, keepdims=True)
    hmat = cam.T @ world
    uu, _, vt2 = np.linalg.svd(hmat)
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt2.T @ uu.T))])
    rot = vt2.T @ flip @ uu.T
    fwd, right = rot[:, 2], rot[:, 0]
    heading = math.degrees(math.atan2(fwd[0], fwd[1])) % 360.0
    pitch = math.degrees(math.asin(float(np.clip(fwd[2], -1.0, 1.0))))
    r0 = np.array([math.cos(math.radians(heading)), -math.sin(math.radians(heading)), 0.0])
    roll = math.degrees(math.atan2(right @ np.cross(r0, fwd), right @ r0))
    return np.array([*centre, heading, pitch, roll, fallback_hfov])


def _start_poses(pts, obs, width, height, init, fallback_hfov):
    n = len(pts)
    base_h = float(np.median(pts[:, 2]))
    heights = [base_h, base_h + 35.0, base_h + 120.0]
    dlt = _dlt_start(pts, obs, width, height, fallback_hfov)
    starts = []
    if dlt is not None:
        for dh in (0.0, -25.0, 25.0, -70.0, 70.0, 180.0):
            for dp in (-12.0, 0.0, 12.0):
                starts.append(dlt + np.array([0, 0, 0, dh, dp, 0, 0]))
        if n >= 6:
            return starts
    centre = pts.mean(axis=0)
    span = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 200.0)
    positions = [(0.0, 0.0), (init[0], init[1])]
    for k in range(8):
        angle = 2 * math.pi * k / 8
        positions.append((span * math.cos(angle), span * math.sin(angle)))
    for e, nn in positions:
        for up in heights:
            for hd in range(0, 360, 30):
                starts.append(np.array([centre[0] + e, centre[1] + nn, up, hd, 0.0, 0.0, fallback_hfov]))
    return starts


def _solve_from(p0, pts, obs, width, height):
    p, cost, jac = _lm(p0, pts, obs, width, height)
    p[3] %= 360.0
    return p, cost, jac


def _monte_carlo(p, pts, obs, width, height, pixel_sigma, trials, seed):
    rng = np.random.default_rng(seed)
    offsets = []
    for _ in range(trials):
        noisy = obs + rng.normal(0.0, pixel_sigma, obs.shape)
        q, _, _ = _lm(p.copy(), pts, noisy, width, height, iters=45)
        offsets.append((q[0] - p[0], q[1] - p[1], q[2] - p[2]))
    arr = np.asarray(offsets)
    radius = float(np.percentile(np.hypot(arr[:, 0], arr[:, 1]), 95))
    return radius, float(np.std(arr[:, 2])), arr


def _leave_one_out(p, pts, obs, width, height, landmarks):
    if len(landmarks) < 5:
        return 0.0, {}, []
    rows, errors, shifts = {}, [], []
    for i in range(len(landmarks)):
        keep = [j for j in range(len(landmarks)) if j != i]
        q, cost, _ = _lm(p.copy(), pts[keep], obs[keep], width, height, iters=80)
        uv, visible = _project(q, pts[i : i + 1], width, height)
        pred = float(np.hypot(*(uv[0] - obs[i]))) if visible[0] else math.inf
        rest = math.sqrt(cost / len(keep))
        shift = math.hypot(q[0] - p[0], q[1] - p[1])
        rows[landmarks[i].name] = {
            "pred_err_px": round(pred, 1),
            "rest_rms_px": round(rest, 2),
            "shift_m": round(shift, 1),
        }
        errors.append((pred, rest, landmarks[i].name))
        shifts.append(shift)
    pred, rest, name = min(errors, key=lambda item: item[1])
    median_rest = float(np.median([item[1] for item in errors]))
    suspect = [name] if rest < 0.4 * median_rest and pred > 3 * max(rest, 2.0) else []
    return max(shifts), rows, suspect


def solve_pose(
    landmarks: Sequence[Landmark],
    img_w: int,
    img_h: int,
    init_lat: float | None = None,
    init_lon: float | None = None,
    init_elev_m: float | None = None,
    init_hfov_deg: float = 60.0,
    pixel_sigma: float = 2.0,
    mc_trials: int = 30,
    seed: int = 0,
) -> dict:
    """Resolve a camera pose from >=4 landmark pixel/world correspondences."""
    rows = _coerce(landmarks)
    if img_w <= 0 or img_h <= 0:
        raise ValueError("image dimensions must be positive")
    if not (5.0 <= init_hfov_deg <= 170.0) or pixel_sigma <= 0.0 or mc_trials < 1:
        raise ValueError("bad hfov, pixel_sigma or mc_trials")
    lat0, lon0, kx, pts, obs = _scene(rows, init_lat, init_lon)
    init_e = (init_lon - lon0) * kx if init_lon is not None else 0.0
    init_n = (init_lat - lat0) * _M_PER_DEG_LAT if init_lat is not None else 0.0
    init_up = init_elev_m if init_elev_m is not None else float(np.median(pts[:, 2]))
    starts = _start_poses(pts, obs, img_w, img_h, (init_e, init_n), init_hfov_deg)
    best_any, best_ok = None, None
    for p0 in starts:
        p0 = p0.copy()
        if init_elev_m is not None and init_e != 0.0:
            p0[2] = init_up
        p, cost, jac = _solve_from(p0, pts, obs, img_w, img_h)
        if best_any is None or cost < best_any[1]:
            best_any = (p, cost, jac)
        sane = abs(p[4]) < 89.0 and abs(p[5]) < 60.0
        if sane and (best_ok is None or cost < best_ok[1]):
            best_ok = (p, cost, jac)
    p, cost, jac = best_ok or best_any
    uv, _ = _project(p, pts, img_w, img_h)
    residuals = {
        m.name: [round(float(dx), 2), round(float(dy), 2)]
        for m, (dx, dy) in zip(rows, uv - obs, strict=True)
    }
    radius, height_sigma, _ = _monte_carlo(
        p, pts, obs, img_w, img_h, pixel_sigma, mc_trials, seed
    )
    loo_shift, loo_rows, suspect = _leave_one_out(p, pts, obs, img_w, img_h, rows)
    return {
        "lat": round(lat0 + p[1] / _M_PER_DEG_LAT, 7),
        "lon": round(lon0 + p[0] / kx, 7),
        "height_m": round(float(p[2]), 2),
        "heading_deg": round(float(p[3] % 360.0), 2),
        "pitch_deg": round(float(p[4]), 2),
        "roll_deg": round(float(p[5]), 2),
        "hfov_deg": round(float(abs(p[6])), 2),
        "reproj_rms_px": round(math.sqrt(cost / len(rows)), 2),
        "loo_max_shift_m": round(loo_shift, 2),
        "error_radius_m": round(radius, 2),
        "height_sigma_m": round(height_sigma, 2),
        "residuals": residuals,
        "leave_one_out": loo_rows,
        "loo_suspect": suspect,
    }
