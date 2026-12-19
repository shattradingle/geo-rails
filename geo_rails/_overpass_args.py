"""Boundary parse for the overpass_intersect tool call.

Kept beside the exclusion builder rather than in the handler module: the tool
schema grows here, so the spatial handler stays a thin call into Overpass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ._detective_tools_base import _integer, _number, _str_list
from ._overpass_excl import MAX_EXCLUSIONS


@dataclass(frozen=True)
class IntersectArgs:
    anchor_lat: float
    anchor_lon: float
    features: tuple[str, ...]
    within_m: float
    min_km: float
    max_km: float
    bearing_deg: float | None
    bearing_tol_deg: float
    limit: int
    exclude: tuple[str, ...] = ()
    exclude_m: float | None = None


def _exclusions(raw: dict[str, Any]) -> tuple[str, ...]:
    if raw.get("exclude") is None:
        return ()
    exclude = tuple(_str_list(raw, "exclude"))
    if len(exclude) > MAX_EXCLUSIONS:
        raise ValueError(f"exclude takes at most {MAX_EXCLUSIONS} tag expressions")
    return exclude


def parse_intersect(raw: dict[str, Any]) -> IntersectArgs:
    value = raw.get("features")
    if isinstance(value, dict) and all(isinstance(v, str) for v in value.values()):
        raw = {**raw, "features": [f"{k}={v}" for k, v in value.items()]}
    elif isinstance(value, str) and "," in value:
        raw = {**raw, "features": [v.strip() for v in value.split(",")]}
    features = tuple(_str_list(raw, "features"))
    if not 2 <= len(features) <= 3:
        raise ValueError(
            "features must contain 2 or 3 tag expressions "
            f"(got {len(features)}; drop one or merge alternatives with '|')"
        )
    bearing = raw.get("bearing_deg")
    bearing_value = (
        None if bearing is None
        else _number(raw, "bearing_deg", lo=0.0, hi=360.0)
    )
    min_km = _number(raw, "min_km", lo=0.0, default=0.0)
    max_km = _number(raw, "max_km", lo=0.01, hi=500.0, default=15.0)
    if min_km > max_km:
        raise ValueError(f"min_km must not exceed max_km: {min_km} > {max_km}")
    exclude_m = raw.get("exclude_m")
    return IntersectArgs(
        _number(raw, "anchor_lat", lo=-90, hi=90),
        _number(raw, "anchor_lon", lo=-180, hi=180),
        features,
        _number(raw, "within_m", lo=1.0, hi=5000.0, default=200.0),
        min_km,
        max_km,
        bearing_value,
        _number(raw, "bearing_tol_deg", lo=0.0, hi=180.0, default=45.0),
        _integer(raw, "limit", lo=1, hi=200, default=25),
        _exclusions(raw),
        None if exclude_m is None else _number(raw, "exclude_m", lo=1.0, hi=5000.0),
    )
