"""Deterministic cross-model spatial consensus ordering for Turn-0 global priors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from . import geo_math, meta
from ._country_geo import country_plausibility, eliminated_country_at
from ._detective_tools_base import next_id, upsert_candidate
from .board import Board

CLUSTER_SCALE_KM = 250.0
DEDUPE_M = 25_000.0
MAX_PRIORS = 10
# PLONK raw top-1 probabilities are ~2x sharper than GeoCLIP (p50 ~0.6 vs ~0.2-0.3).
# Downweighting PLONK balances effective voting power across both splits.
SOURCE_WEIGHT = {"plonk": 0.5, "geoclip": 1.5}


@dataclass(frozen=True)
class PriorSpot:
    source: str
    lat: float
    lon: float
    prob: float
    score: float


def _finite(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, int | float):
        return None
    num = float(val)
    return num if math.isfinite(num) else None


def _collect_spots(
    plonk_res: dict[str, Any], geoclip_res: dict[str, Any],
) -> list[tuple[str, float, float, float]]:
    spots: list[tuple[str, float, float, float]] = []
    for source, payload in (("plonk", plonk_res), ("geoclip", geoclip_res)):
        if not isinstance(payload, dict) or not payload.get("ok"):
            continue
        rows = payload.get("hotspots")
        if not isinstance(rows, list):
            continue
        for idx, row in enumerate(rows[:MAX_PRIORS]):
            if not isinstance(row, dict):
                continue
            lat, lon = _finite(row.get("lat")), _finite(row.get("lon"))
            if lat is None or lon is None or not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                continue
            raw_prob = _finite(row.get("probability"))
            prob = max(0.0, raw_prob) if raw_prob is not None else max(0.05, 0.5 - 0.1 * idx)
            spots.append((source, lat, lon, prob))
    return spots


def _meta_country_scores(meta_res: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(meta_res, dict) or not meta_res.get("ok"):
        return {}
    out: dict[str, float] = {}
    for row in (meta_res.get("countries") or ())[:4]:
        if isinstance(row, dict) and isinstance(row.get("label"), str):
            val = _finite(row.get("score"))
            if val is not None and val > 0.0:
                out[row["label"]] = val
    return out


def _eliminated_countries(cues_res: dict[str, Any] | None) -> set[str]:
    if not isinstance(cues_res, dict) or not cues_res.get("ok"):
        return set()
    hard = [str(c) for c in (cues_res.get("hard_cues") or ()) if isinstance(c, str)]
    if not hard:
        return set()
    try:
        return {item.country for item in meta.filter_regions(hard).eliminated}
    except ValueError:
        return set()


def rank_consensus_spots(
    plonk_res: dict[str, Any], geoclip_res: dict[str, Any],
    meta_res: dict[str, Any] | None = None, cues_res: dict[str, Any] | None = None,
) -> list[PriorSpot]:
    """Score PLONK + GeoCLIP hotspots by self weight, cross-model agreement, and meta plausibility."""
    raw = _collect_spots(plonk_res, geoclip_res)
    meta_scores = _meta_country_scores(meta_res)
    eliminated = _eliminated_countries(cues_res)
    scored: list[PriorSpot] = []
    for src, lat, lon, prob in raw:
        base = prob * SOURCE_WEIGHT.get(src, 1.0)
        cross = 0.0
        for other_src, olat, olon, oprob in raw:
            if other_src == src:
                continue
            dist_km = geo_math.distance_m(lat, lon, olat, olon) / 1000.0
            if not math.isfinite(dist_km):
                continue
            kernel = math.exp(-dist_km / CLUSTER_SCALE_KM)
            cross = max(cross, 0.75 * oprob * SOURCE_WEIGHT.get(other_src, 1.0) * kernel)
        weight = 1.0 + 0.8 * country_plausibility(lat, lon, meta_scores)
        if eliminated_country_at(lat, lon, eliminated) is not None:
            weight *= 0.25
        scored.append(PriorSpot(src, lat, lon, prob, (base + cross) * weight))
    scored.sort(key=lambda s: (s.score, s.source == "plonk", s.prob), reverse=True)
    return scored


def _diverse(ranked: list[PriorSpot]) -> list[PriorSpot]:
    """Reserve broad coverage before revisiting distinct local alternatives."""
    selected: list[PriorSpot] = []
    for radius, cap in ((DEDUPE_M, 8), (250.0, MAX_PRIORS)):
        for spot in ranked:
            if any(geo_math.distance_m(spot.lat, spot.lon, s.lat, s.lon) < radius for s in selected):
                continue
            selected.append(spot)
            if len(selected) >= cap:
                break
    return selected


def register_consensus_priors(
    board: Board, plonk_res: dict[str, Any], geoclip_res: dict[str, Any],
    *, meta_res: dict[str, Any] | None = None, cues_res: dict[str, Any] | None = None,
) -> list[str]:
    """Deterministically insert up to 10 deduplicated Turn-0 priors by consensus rank."""
    ranked = rank_consensus_spots(plonk_res, geoclip_res, meta_res=meta_res, cues_res=cues_res)
    if not ranked:
        return []
    ids: list[str] = []
    by_source: dict[str, list[str]] = {"plonk": [], "geoclip": []}
    with board.lock:
        for spot in _diverse(ranked):
            label = f"{spot.source} hotspot {spot.lat:.4f},{spot.lon:.4f}"
            cid = upsert_candidate(
                board, label, spot.lat, spot.lon, f"turn0 {spot.source} prior",
                next_id(board, "p"))
            if cid in board.candidates:
                board.candidates[cid].probability_share = round(spot.score, 6)
            ids.append(cid)
            by_source.setdefault(spot.source, []).append(cid)
        board.save()
    for src, payload in (("plonk", plonk_res), ("geoclip", geoclip_res)):
        if isinstance(payload, dict) and payload.get("ok"):
            payload["registered"] = by_source.get(src, [])
    return ids


def register_geoclip_points(board: Board, result: dict[str, Any]) -> None:
    """Retain distinct gallery predictions that a broad hotspot centroid can hide.

    These are correlated alternatives, never extra votes for the parent cluster.
    Run after all primary registrations to preserve their IDs and weights.
    """
    predictions = result.pop("predictions", ())
    if not result.get("ok") or not isinstance(predictions, (list, tuple)):
        return
    points = []
    with board.lock:
        for row in predictions[:MAX_PRIORS]:
            if not isinstance(row, dict):
                continue
            lat, lon, prob = (_finite(row.get(k)) for k in ("lat", "lon", "probability"))
            if (lat is None or lon is None or prob is None or not 0 < prob <= 1
                    or abs(lat) > 90 or abs(lon) > 180):
                continue
            if any(geo_math.distance_m(lat, lon, c.lat, c.lon) < 250
                   for c in board.candidates.values()):
                continue
            cid = upsert_candidate(
                board, f"GeoCLIP gallery point {lat:.4f},{lon:.4f}", lat, lon,
                "turn0 geoclip gallery prior", next_id(board, "p"),
                probability_share=min(prob, 0.05),
            )
            points.append({"candidate_id": cid, "lat": lat, "lon": lon})
            if len(points) == 5:
                break
    if points:
        result["gallery_points"] = points
