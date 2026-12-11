"""Margin-gated G3 calibration: when may a GeoCLIP similarity move the pin?

G3's coordinate encoder is a coarse global prior.  It separates country-sized
mistakes but cannot rank two pins a few km apart, so feeding it to the gate
unconditionally trades real proof for noise.  These gates admit a score map
only when all three conditions hold:

* ``priors_only`` — both competing pins are unproven, so a similarity may break
  a prior tie but can never outrank a decided visual match;
* ``min_sep_km`` — the two pins are far enough apart for a global prior to mean
  anything (0.0 by default: at a 0.10 margin it only refused real wins);
* ``min_margin`` — G3 prefers the challenger by a real, non-noise margin.

The defaults are the calibrated ones (70 cached boards: +4 pins moved closer, 0
regressions).  ``min_sep_km = 0.0`` is deliberate: with ``priors_only`` and a
0.10 margin the separation gate only cost real wins, so it is gone by default.

Anything else returns an empty map, which keeps the deterministic gate order
byte-for-byte identical to the pre-G3 behaviour.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from . import geo_math
from ._detective_gate import _has_positive_match, _pick
from .board import Board, Candidate

logger = logging.getLogger(__name__)

DEFAULT_PRIORS_ONLY = True
DEFAULT_MIN_MARGIN = 0.10
DEFAULT_MIN_SEP_KM = 0.0
MIN_OPEN_PRIORS = 2
G3_TIMEOUT_S = 30.0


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
    priors_only: bool = DEFAULT_PRIORS_ONLY,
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
    priors_only: bool = DEFAULT_PRIORS_ONLY,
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


def open_priors(board: Board) -> tuple[Candidate, ...]:
    """Turn-0 prior pins still holding the board: open, proven by nothing."""
    rows = [
        cand for cand in board.candidates.values()
        if cand.id.startswith("p") and cand.status != "excluded" and _unproven(cand)
    ]
    rows.sort(key=lambda cand: cand.probability_share, reverse=True)
    return tuple(rows)


def _score_coords(
    image_path: str | Path, coords: Sequence[tuple[float, float]],
    *, timeout: float,
) -> list[float] | None:
    """G3 similarities for these pins, or None when the warm daemon is absent."""
    from . import geoclip

    return geoclip.score_coords(image_path, coords, timeout=timeout)


def _guarded_scores(
    scorer: Callable[..., list[float] | None],
    image_path: str | Path,
    coords: Sequence[tuple[float, float]],
    *,
    timeout: float,
) -> list[float] | None:
    """A tie-break must never kill a run: a failed scoring pass just abstains."""
    try:
        return scorer(image_path, coords, timeout=timeout)
    except (OSError, RuntimeError, ValueError, TimeoutError, LookupError) as exc:
        logger.warning("G3 score pass skipped: %s: %s", type(exc).__name__, exc)
        return None


def g3_scores_for_board(
    board: Board,
    image_path: str | Path,
    *,
    timeout: float = G3_TIMEOUT_S,
    scorer: Callable[..., list[float] | None] | None = None,
) -> dict[str, float]:
    """Gated G3 map for an undecided board, or ``{}`` when it must not vote.

    Paying for coordinate scoring is only worth it while the pin is still held by
    priors: with a confirmed candidate, or fewer than two open priors, there is
    no tie for a global similarity to break, so this never calls the model.
    """
    if any(cand.status == "confirmed" for cand in board.candidates.values()):
        return {}
    priors = open_priors(board)
    if len(priors) < MIN_OPEN_PRIORS:
        return {}
    coords = [(cand.lat, cand.lon) for cand in priors]
    raw = _guarded_scores(scorer or _score_coords, image_path, coords, timeout=timeout)
    if not raw or len(raw) != len(priors):
        return {}
    scores = {
        cand.id: float(value)
        for cand, value in zip(priors, raw, strict=True)
        if _finite_score(value) is not None
    }
    return gated_g3_scores(
        board, scores,
        priors_only=DEFAULT_PRIORS_ONLY,
        min_margin=DEFAULT_MIN_MARGIN,
        min_sep_km=DEFAULT_MIN_SEP_KM,
    )
