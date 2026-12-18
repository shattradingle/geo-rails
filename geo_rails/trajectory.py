"""Kinematic Viterbi trajectory solver for multi-photo / video sequences.

Unlike static multi-frame intersection (which assumes one camera location),
this solver jointly disambiguates ambiguous candidates across ordered/timestamped
frames from a walk, drive, dashcam clip, or travel reel using speed feasibility
and transition smoothness.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from . import geo_math
from .geo_ranker import haversine_km

__all__ = ["solve_trajectory"]


def _validate_frames(frames: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if len(frames) < 2:
        raise ValueError("solve_trajectory requires at least 2 frames")
    parsed: list[dict[str, Any]] = []
    for idx, frame in enumerate(frames):
        cands = frame.get("candidates")
        if not isinstance(cands, Sequence) or not cands:
            raise ValueError(f"frame {idx} must have a non-empty candidates list")
        ts_raw = frame.get("timestamp_s")
        ts = None if ts_raw is None else float(ts_raw)
        if ts is not None and not math.isfinite(ts):
            raise ValueError(f"frame {idx} timestamp_s must be finite")
        clean_cands: list[dict[str, Any]] = []
        for c in cands:
            lat, lon = float(c["lat"]), float(c["lon"])
            score = float(c.get("score", 0.5))
            geo_math._validate_latlon(lat, lon)
            if not math.isfinite(score):
                raise ValueError("candidate score must be finite")
            clean_cands.append({**dict(c), "lat": lat, "lon": lon, "score": score})
        parsed.append(
            {
                "frame_id": str(frame.get("frame_id") or f"frame_{idx}"),
                "timestamp_s": ts,
                "candidates": clean_cands,
            }
        )
    return parsed


def _transition_score(
    prev_c: Mapping[str, Any],
    cur_c: Mapping[str, Any],
    dt_s: float | None,
    max_speed_mps: float,
    max_jump_km: float,
    smooth_weight: float,
) -> tuple[float, float, bool]:
    dist_m = haversine_km(prev_c["lat"], prev_c["lon"], cur_c["lat"], cur_c["lon"]) * 1000.0
    if dt_s is not None and dt_s > 0.0:
        max_dist_m = max(150.0, dt_s * max_speed_mps)
        feasible = dist_m <= max_dist_m
    else:
        max_dist_m = max_jump_km * 1000.0
        feasible = dist_m <= max_dist_m
    if not feasible:
        return -1e6 - dist_m / 1000.0, dist_m, False
    # Prefer kinematically tight transitions without over-penalizing normal movement.
    norm_d = dist_m / max(max_dist_m, 1.0)
    bonus = smooth_weight * math.exp(-2.0 * norm_d)
    return bonus, dist_m, True


def _viterbi_step(
    prev_dp: list[float],
    prev_f: dict[str, Any],
    cur_f: dict[str, Any],
    max_speed_mps: float,
    max_jump_km: float,
    smooth_weight: float,
) -> tuple[list[float], list[int], list[tuple[float, bool]]]:
    dt_s = (
        cur_f["timestamp_s"] - prev_f["timestamp_s"]
        if prev_f["timestamp_s"] is not None and cur_f["timestamp_s"] is not None
        else None
    )
    cur_dp: list[float] = []
    cur_back: list[int] = []
    cur_meta: list[tuple[float, bool]] = []
    for cur_c in cur_f["candidates"]:
        best_val, best_i, best_m = -math.inf, 0, (0.0, False)
        for i, prev_c in enumerate(prev_f["candidates"]):
            trans, dist_m, ok = _transition_score(
                prev_c, cur_c, dt_s, max_speed_mps, max_jump_km, smooth_weight
            )
            val = prev_dp[i] + cur_c["score"] + trans
            if val > best_val:
                best_val, best_i, best_m = val, i, (dist_m, ok)
        cur_dp.append(best_val)
        cur_back.append(best_i)
        cur_meta.append(best_m)
    return cur_dp, cur_back, cur_meta


def solve_trajectory(
    frames: Sequence[Mapping[str, Any]],
    *,
    max_speed_mps: float = 25.0,
    max_jump_km: float = 5.0,
    smooth_weight: float = 0.5,
) -> dict[str, Any]:
    """Find the highest-scoring kinematically feasible path across ordered frames."""
    if not math.isfinite(max_speed_mps) or max_speed_mps <= 0.0:
        raise ValueError("max_speed_mps must be positive")
    if not math.isfinite(max_jump_km) or max_jump_km <= 0.0:
        raise ValueError("max_jump_km must be positive")
    parsed = _validate_frames(frames)

    first_cands = parsed[0]["candidates"]
    dp: list[list[float]] = [[c["score"] for c in first_cands]]
    back: list[list[int]] = [[-1] * len(first_cands)]
    edge_meta: list[list[tuple[float, bool]]] = [[(0.0, True)] * len(first_cands)]

    for t in range(1, len(parsed)):
        cur_dp, cur_back, cur_meta = _viterbi_step(
            dp[t - 1], parsed[t - 1], parsed[t], max_speed_mps, max_jump_km, smooth_weight
        )
        dp.append(cur_dp)
        back.append(cur_back)
        edge_meta.append(cur_meta)

    idx = max(range(len(dp[-1])), key=lambda k: dp[-1][k])
    chosen_idx = [0] * len(parsed)
    for t in range(len(parsed) - 1, -1, -1):
        chosen_idx[t] = idx
        idx = back[t][idx]

    path: list[dict[str, Any]] = []
    total_dist_m = 0.0
    infeasible_hops = 0
    for t, ci in enumerate(chosen_idx):
        cand = parsed[t]["candidates"][ci]
        hop_m, hop_ok = edge_meta[t][ci]
        if t > 0:
            total_dist_m += hop_m
            infeasible_hops += int(not hop_ok)
        path.append(
            {
                "frame_id": parsed[t]["frame_id"],
                "timestamp_s": parsed[t]["timestamp_s"],
                "candidate_id": cand.get("id"),
                "lat": cand["lat"],
                "lon": cand["lon"],
                "score": cand["score"],
                "hop_distance_m": round(hop_m, 1) if t > 0 else 0.0,
                "hop_feasible": hop_ok,
            }
        )
    return {
        "frame_count": len(parsed),
        "feasible": infeasible_hops == 0,
        "infeasible_hops": infeasible_hops,
        "total_distance_m": round(total_dist_m, 1),
        "path_score": round(dp[-1][chosen_idx[-1]], 4),
        "path": path,
    }
