"""Margin-gated G3 calibration: when may a GeoCLIP similarity move the pin?

G3's coordinate encoder is a coarse global prior.  It separates country-sized
mistakes but cannot rank two pins a few km apart, so feeding it to the gate
unconditionally trades real proof for noise.  These gates admit a score map
only when all three conditions hold:

* ``priors_only`` — both competing pins are unproven, so a similarity may break
  a prior tie but can never outrank a decided visual match;
* ``min_sep_km`` — the two pins are far enough apart for a global prior to mean
  anything;
* ``min_margin`` — G3 prefers the challenger by a real, non-noise margin.

Anything else returns an empty map, which keeps the deterministic gate order
byte-for-byte identical to the pre-G3 behaviour.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from . import geo_math
from ._detective_gate import _has_positive_match, _pick
from .board import Board, Candidate

DEFAULT_MIN_MARGIN = 0.03
DEFAULT_MIN_SEP_KM = 500.0


def _finite_score(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _validate(min_margin: float, min_sep_km: float) -> None:
    for label, value in (("min_margin", min_margin), ("min_sep_km", min_sep_km)):
        number = _finite_score(value)
        if number is None or number < 0.0:
            raise ValueError(f"{label} must be finite and >= 0: {value!r}")


def _unproven(cand: Candidate) -> bool:
    """A pin no decided match supports, so it is only held by prior weight."""
    return cand.status != "confirmed" and not _has_positive_match(cand)


def allow_g3_override(
    top: Candidate,
    alt: Candidate,
    scores: Mapping[str, float],
    *,
    priors_only: bool = True,
    min_margin: float = DEFAULT_MIN_MARGIN,
    min_sep_km: float = DEFAULT_MIN_SEP_KM,
) -> bool:
    """True when G3 may replace ``top`` with ``alt`` on the board's pin."""
    _validate(min_margin, min_sep_km)
    if top.id == alt.id:
        return False
    if priors_only and not (_unproven(top) and _unproven(alt)):
        return False
    separation_m = geo_math.distance_m(top.lat, top.lon, alt.lat, alt.lon)
    if not math.isfinite(separation_m) or separation_m < min_sep_km * 1000.0:
        return False
    top_score = _finite_score(scores.get(top.id))
    alt_score = _finite_score(scores.get(alt.id))
    if top_score is None or alt_score is None:
        return False
    return alt_score - top_score >= min_margin


def gated_g3_scores(
    board: Board,
    raw_scores: Mapping[str, float],
    *,
    priors_only: bool = True,
    min_margin: float = DEFAULT_MIN_MARGIN,
    min_sep_km: float = DEFAULT_MIN_SEP_KM,
) -> dict[str, float]:
    """Score map the gate may use: the whole map, or nothing at all."""
    _validate(min_margin, min_sep_km)
    scores = {
        cand_id: number
        for cand_id, raw in raw_scores.items()
        if isinstance(cand_id, str) and (number := _finite_score(raw)) is not None
    }
    if not scores:
        return {}
    baseline = _pick(board, None)
    if baseline is None:
        return {}
    challenger = _pick(board, None, scores)
    if challenger is None or challenger.id == baseline.id:
        return {}
    allowed = allow_g3_override(
        baseline, challenger, scores,
        priors_only=priors_only, min_margin=min_margin, min_sep_km=min_sep_km,
    )
    return scores if allowed else {}
