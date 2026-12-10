"""Spatial-consensus pick for spot-snap winners (Netryx Astra V2 trick).

A single street-view frame can match a chain-store or repeated facade far from
the true spot. The real spot usually has several nearby panoramas that all
match. Score each candidate by ``sum(sqrt(inliers))`` over distinct panoramas
within ``cell_m`` and prefer the best-supported cluster, unless the raw top-1
already holds a hard geometric lock.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from . import geo_math

CELL_M = 50.0
MIN_INLIERS = 6
HARD_LOCK_INLIERS = 25
OVERRIDE_MARGIN = 1.25
LOCK_DECISIONS = frozenset({"LOCK", "CONFIRMED"})


class _View(Protocol):
    lat: float
    lon: float
    panoid: str | None


class _Winner(Protocol):
    @property
    def view(self) -> _View: ...
    @property
    def inliers(self) -> int: ...
    @property
    def decision(self) -> str: ...


def _loc_key(view: _View) -> str:
    return view.panoid or f"{view.lat:.5f},{view.lon:.5f}"


def _location_best(winners: Sequence[_Winner]) -> dict[str, tuple[_View, int]]:
    """Max inliers per distinct panorama, so headings of one pano count once."""
    best: dict[str, tuple[_View, int]] = {}
    for w in winners:
        if w.inliers < MIN_INLIERS:
            continue
        key = _loc_key(w.view)
        if key not in best or w.inliers > best[key][1]:
            best[key] = (w.view, w.inliers)
    return best


def _support(view: _View, locs: dict[str, tuple[_View, int]], cell_m: float) -> float:
    total = 0.0
    for other, inl in locs.values():
        dist = geo_math.distance_m(view.lat, view.lon, other.lat, other.lon)
        if math.isfinite(dist) and dist <= cell_m:
            total += math.sqrt(inl)
    return total


def consensus_pick[W: _Winner](winners: Sequence[W], cell_m: float = CELL_M) -> W | None:
    """Return the best-supported winner; keep top-1 on hard locks or thin margins."""
    if not winners:
        return None
    top = winners[0]
    if top.decision in LOCK_DECISIONS and top.inliers >= HARD_LOCK_INLIERS:
        return top
    locs = _location_best(winners)
    if len(locs) < 2:
        return top
    top_support = _support(top.view, locs, cell_m) if top.inliers >= MIN_INLIERS else 0.0
    scored = [(w, _support(w.view, locs, cell_m)) for w in winners if w.inliers >= MIN_INLIERS]
    best, best_support = max(scored, key=lambda pair: (pair[1], pair[0].inliers))
    if best is top or best_support <= top_support * OVERRIDE_MARGIN:
        return top
    return best
