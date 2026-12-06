"""Multi-frame / story-chain spatial intersection across multiple photos or video frames."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ._offstreet_safe import safe_float
from .geo_math import distance_m


@dataclass(frozen=True)
class FrameHypotheses:
    """Candidate locations produced independently for one photo or video frame."""

    frame_id: str
    timestamp_s: float | None
    candidates: tuple[dict[str, Any], ...]


def _clean_candidate(raw: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    lat, lon = safe_float(raw.get("lat")), safe_float(raw.get("lon"))
    if lat is None or lon is None or not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    score = safe_float(raw.get("score"))
    return {
        "label": str(raw.get("label") or f"{lat:.5f},{lon:.5f}"),
        "lat": lat, "lon": lon,
        "score": max(0.05, score if score is not None else 0.5),
    }


def _max_pair_dist_m(
    t1: float | None, t2: float | None, max_speed_mps: float, default_radius_m: float, buffer_m: float
) -> float:
    f1, f2 = safe_float(t1), safe_float(t2)
    if f1 is not None and f2 is not None:
        return min(25_000.0, abs(f1 - f2) * max_speed_mps + buffer_m)
    return default_radius_m


def _cluster_from_seed(
    seed_idx: int, seed_cand: dict[str, Any],
    cleaned: list[tuple[str, float | None, list[dict[str, Any]]]],
    max_speed_mps: float, default_radius_m: float, buffer_m: float,
) -> dict[str, Any] | None:
    seed_id, seed_t, _ = cleaned[seed_idx]
    members: list[tuple[str, dict[str, Any], float]] = [(seed_id, seed_cand, 0.0)]
    for other_idx, (oid, ot, ocands) in enumerate(cleaned):
        if other_idx == seed_idx:
            continue
        limit = _max_pair_dist_m(seed_t, ot, max_speed_mps, default_radius_m, buffer_m)
        best: tuple[float, dict[str, Any]] | None = None
        for cand in ocands:
            dist = distance_m(seed_cand["lat"], seed_cand["lon"], cand["lat"], cand["lon"])
            if dist <= limit and (best is None or dist < best[0]):
                best = (dist, cand)
        if best is not None:
            members.append((oid, best[1], best[0]))
    if len(members) < 2:
        return None
    wsum = sum(m[1]["score"] for m in members)
    clat = sum(m[1]["lat"] * m[1]["score"] for m in members) / wsum
    clon = sum(m[1]["lon"] * m[1]["score"] for m in members) / wsum
    spread = max(distance_m(clat, clon, m[1]["lat"], m[1]["lon"]) for m in members)
    combined = len(members) * wsum / (1.0 + spread / 200.0)
    return {
        "lat": round(clat, 6), "lon": round(clon, 6),
        "frame_count": len(members), "total_frames": len(cleaned),
        "spread_m": round(spread, 2), "score": round(combined, 4),
        "matched_frames": [
            {"frame_id": fid, "label": c["label"], "lat": c["lat"], "lon": c["lon"], "dist_m": round(d, 1)}
            for fid, c, d in members
        ],
    }


def _dedupe_clusters(raw: list[dict[str, Any]], max_clusters: int) -> list[dict[str, Any]]:
    if max_clusters <= 0:
        return []
    raw.sort(key=lambda c: (-int(c["frame_count"]), -float(c["score"]), float(c["spread_m"])))
    deduped: list[dict[str, Any]] = []
    for cluster in raw:
        if any(distance_m(cluster["lat"], cluster["lon"], prev["lat"], prev["lon"]) < 120.0 for prev in deduped):
            continue
        deduped.append(cluster)
        if len(deduped) >= max_clusters:
            break
    return deduped


def intersect_frame_candidates(
    frames: Sequence[FrameHypotheses],
    *,
    max_speed_mps: float = 1.8,
    default_radius_m: float = 400.0,
    buffer_m: float = 80.0,
    max_clusters: int = 10,
) -> dict[str, Any]:
    """Intersect independent frame candidate lists by travel-time/walking radius."""
    if len(frames) < 2:
        raise ValueError("multi-frame intersection requires at least 2 frames")
    spd, rad, buf = safe_float(max_speed_mps), safe_float(default_radius_m), safe_float(buffer_m)
    if spd is None or rad is None or buf is None or spd <= 0 or rad <= 0 or buf < 0:
        raise ValueError("speed/radius/buffer must be finite and positive")
    if isinstance(max_clusters, bool) or max_clusters <= 0:
        return {"clusters": [], "count": 0}
    cleaned = [
        (f.frame_id, safe_float(f.timestamp_s), cands)
        for f in frames
        if (cands := [c for raw in f.candidates if (c := _clean_candidate(raw)) is not None])
    ]
    if len(cleaned) < 2:
        return {"clusters": [], "count": 0}
    raw_clusters = [
        cl
        for idx, (_, _, cands) in enumerate(cleaned)
        for cand in cands
        if (cl := _cluster_from_seed(idx, cand, cleaned, spd, rad, buf)) is not None
    ]
    deduped = _dedupe_clusters(raw_clusters, max_clusters)
    return {"clusters": deduped, "count": len(deduped)}
