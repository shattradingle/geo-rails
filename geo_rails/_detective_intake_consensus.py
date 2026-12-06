"""Deterministic cross-model spatial consensus ordering for Turn-0 global priors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from . import geo_math
from ._detective_tools_base import next_id, upsert_candidate
from .board import Board

CLUSTER_SCALE_KM = 250.0
DEDUPE_M = 25_000.0
MAX_PRIORS = 6
SOURCE_WEIGHT = {"plonk": 1.25, "geoclip": 1.0}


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
        for idx, row in enumerate(rows[:5]):
            if not isinstance(row, dict):
                continue
            lat, lon = _finite(row.get("lat")), _finite(row.get("lon"))
            if lat is None or lon is None or not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                continue
            raw_prob = _finite(row.get("probability"))
            prob = max(0.0, raw_prob) if raw_prob is not None else max(0.05, 0.5 - 0.1 * idx)
            spots.append((source, lat, lon, prob))
    return spots


def rank_consensus_spots(
    plonk_res: dict[str, Any], geoclip_res: dict[str, Any],
) -> list[PriorSpot]:
    """Score PLONK + GeoCLIP hotspots by self weight + cross-model 250km agreement."""
    raw = _collect_spots(plonk_res, geoclip_res)
    scored: list[PriorSpot] = []
    for idx, (src, lat, lon, prob) in enumerate(raw):
        base = prob * SOURCE_WEIGHT.get(src, 1.0)
        cross = 0.0
        for jdx, (other_src, olat, olon, oprob) in enumerate(raw):
            if idx == jdx:
                continue
            dist_km = geo_math.distance_m(lat, lon, olat, olon) / 1000.0
            if not math.isfinite(dist_km):
                continue
            kernel = math.exp(-dist_km / CLUSTER_SCALE_KM)
            mult = 0.75 if other_src != src else 0.25
            cross += mult * oprob * SOURCE_WEIGHT.get(other_src, 1.0) * kernel
        scored.append(PriorSpot(src, lat, lon, prob, base + cross))
    scored.sort(key=lambda s: (s.score, s.source == "plonk", s.prob), reverse=True)
    return scored


def register_consensus_priors(
    board: Board, plonk_res: dict[str, Any], geoclip_res: dict[str, Any],
) -> list[str]:
    """Deterministically insert up to 6 deduplicated Turn-0 priors by consensus rank."""
    ranked = rank_consensus_spots(plonk_res, geoclip_res)
    if not ranked:
        return []
    ids: list[str] = []
    by_source: dict[str, list[str]] = {"plonk": [], "geoclip": []}
    chosen: list[tuple[float, float]] = []
    with board.lock:
        for spot in ranked:
            if any(geo_math.distance_m(spot.lat, spot.lon, a, b) < DEDUPE_M for a, b in chosen):
                continue
            label = f"{spot.source} hotspot {spot.lat:.4f},{spot.lon:.4f}"
            cid = upsert_candidate(
                board, label, spot.lat, spot.lon, f"turn0 {spot.source} prior",
                next_id(board, "p"))
            if cid in board.candidates:
                board.candidates[cid].probability_share = round(spot.score, 6)
            ids.append(cid)
            by_source.setdefault(spot.source, []).append(cid)
            chosen.append((spot.lat, spot.lon))
            if len(chosen) >= MAX_PRIORS:
                break
    for src, payload in (("plonk", plonk_res), ("geoclip", geoclip_res)):
        if isinstance(payload, dict) and payload.get("ok"):
            payload["registered"] = by_source.get(src, [])
    return ids
