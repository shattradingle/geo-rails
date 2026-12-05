"""Single-number Rainbolt Index scoring and precision-veto gating for geo-rails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

W_100M = 0.40
W_1KM = 0.30
W_25KM = 0.30
MIN_CONFIRMED_PRECISION_PCT = 90.0


@dataclass(frozen=True)
class GateVerdict:
    accepted: bool
    before_index: float
    after_index: float
    delta: float
    precision_ok: bool
    reason: str


def rainbolt_index(metrics: dict[str, Any]) -> float:
    """Weighted accuracy index (0..100): 40% <100m + 30% <1km + 30% <25km."""
    u100 = float(metrics.get("under_100m_pct") or 0.0)
    u1k = float(metrics.get("under_1km_pct") or 0.0)
    u25k = float(metrics.get("under_25km_pct") or 0.0)
    return round(W_100M * u100 + W_1KM * u1k + W_25KM * u25k, 2)


def precision_ok(
    metrics: dict[str, Any],
    min_precision_pct: float = MIN_CONFIRMED_PRECISION_PCT,
) -> bool:
    """Pass unless confirmed locks drop below the minimum precision floor."""
    confirmed_pct = float(metrics.get("confirmed_pct") or 0.0)
    if confirmed_pct <= 0.0:
        return True
    prec = float(metrics.get("confirmed_precision_pct") or 0.0)
    return prec >= min_precision_pct


def compare_scores(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    min_delta: float = 0.01,
    min_precision_pct: float = MIN_CONFIRMED_PRECISION_PCT,
) -> GateVerdict:
    """Accept only a strict Rainbolt Index gain with confirmed precision intact."""
    before_idx = rainbolt_index(before)
    after_idx = rainbolt_index(after)
    delta = round(after_idx - before_idx, 2)
    prec_ok = precision_ok(after, min_precision_pct)
    if not prec_ok:
        prec = float(after.get("confirmed_precision_pct") or 0.0)
        return GateVerdict(
            False, before_idx, after_idx, delta, False,
            f"precision veto: {prec:.1f}% < {min_precision_pct:.1f}%",
        )
    if delta < min_delta:
        return GateVerdict(
            False, before_idx, after_idx, delta, True,
            f"no gain: Rainbolt Index delta {delta:+.2f} < {min_delta:+.2f}",
        )
    return GateVerdict(
        True, before_idx, after_idx, delta, True,
        f"Rainbolt Index {before_idx:.2f} -> {after_idx:.2f} ({delta:+.2f})",
    )
