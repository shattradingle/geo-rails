"""PLONK localizability fast-exit: stop paying for turns on a signal-free photo.

A food plate, a pet, or a UI screenshot comes back with a PLONK prior scattered
over several continents and no text and no reverse hits. Every geolocation tool
is a coin flip in that state, so the loop starts on a soft turn budget instead
of spending the whole run on noise.

The gate is one-sided on purpose: it fires only when *all* of the negative
evidence is present at once, because a missing or failed rail has to read as
"unknown", never as "hopeless". The cap is also soft — the first turn that
produces a real anchor lifts it straight back to the full budget.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .geoclip import haversine_km

SOFT_MAX_TURNS = 6
MIN_TOP_PROBABILITY = 0.04
MAX_SPREAD_KM = 4000.0
SPREAD_TOP_N = 3
MIN_MATCH_INLIERS = 6
ANCHOR_ACTIONS = frozenset({"nominatim", "match", "ocr", "reverse"})


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _count(value: object) -> int:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        return 0
    return len(value)


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class Hotspot:
    """One PLONK hotspot row, parsed once at the intake boundary."""

    lat: float
    lon: float
    probability: float

    @classmethod
    def parse(cls, raw: object) -> Hotspot | None:
        row = _mapping(raw)
        lat, lon = _number(row.get("lat")), _number(row.get("lon"))
        probability = _number(row.get("probability"))
        if lat is None or lon is None or probability is None:
            return None
        return cls(lat, lon, probability)


@dataclass(frozen=True)
class IntakeSignals:
    """The three negative signals the fast exit needs, read once."""

    ocr_lines: int
    reverse_hits: int
    hotspots: tuple[Hotspot, ...]

    @classmethod
    def parse(cls, intake: object) -> IntakeSignals:
        doc = _mapping(intake)
        ocr = _mapping(doc.get("ocr"))
        reverse = _mapping(doc.get("reverse"))
        plonk = _mapping(doc.get("plonk"))
        hits = _count(reverse.get("hits")) or _count(reverse.get("results"))
        rows = plonk.get("hotspots")
        parsed = [Hotspot.parse(row) for row in rows] if isinstance(rows, list) else []
        spots = tuple(
            sorted(
                (spot for spot in parsed if spot is not None),
                key=lambda spot: spot.probability,
                reverse=True,
            )
        )
        return cls(_count(ocr.get("lines")), hits, spots)

    @property
    def top_probability(self) -> float | None:
        return self.hotspots[0].probability if self.hotspots else None

    def spread_km(self) -> float | None:
        """Widest pairwise gap between the top hotspots; None if unmeasurable."""
        top = self.hotspots[:SPREAD_TOP_N]
        if len(top) < 2:
            return None
        gaps = [
            haversine_km(a.lat, a.lon, b.lat, b.lon)
            for index, a in enumerate(top)
            for b in top[index + 1:]
        ]
        return max(gaps) if gaps else None


def _blocking_signal(signals: IntakeSignals) -> str | None:
    """The first real localizing signal, or None when the photo has none."""
    if signals.ocr_lines:
        return f"ocr text present ({signals.ocr_lines} lines)"
    if signals.reverse_hits:
        return f"reverse hits present ({signals.reverse_hits})"
    top = signals.top_probability
    if top is None:
        return "no plonk hotspots to judge"
    if top >= MIN_TOP_PROBABILITY:
        return f"plonk prior is peaked (top {top:.3f})"
    spread = signals.spread_km()
    if spread is None:
        return "plonk prior had too few hotspots to measure spread"
    if spread <= MAX_SPREAD_KM:
        return f"plonk hotspots cluster within {spread:.0f} km"
    return None


def assess_localizability(intake: dict[str, Any]) -> dict[str, Any]:
    """Should this run start on the soft turn budget?

    ``low_localizability`` is True only for a genuinely signal-free frame: no
    readable OCR, no reverse hits, a flat PLONK prior, and that prior spread
    across continents.
    """
    signals = IntakeSignals.parse(intake)
    blocking = _blocking_signal(signals)
    if blocking is not None:
        return {
            "low_localizability": False,
            "soft_max_turns": None,
            "reason": blocking,
        }
    spread = signals.spread_km() or 0.0
    top = signals.top_probability or 0.0
    return {
        "low_localizability": True,
        "soft_max_turns": SOFT_MAX_TURNS,
        "reason": (
            f"no text, no reverse hits, flat plonk prior (top {top:.3f}) "
            f"spread over {spread:.0f} km"
        ),
    }


def soft_turn_cap(max_steps: int, intake: Mapping[str, Any] | None) -> int:
    """Turn budget for the loop; low localizability only ever shortens it."""
    block = _mapping(_mapping(intake).get("localizability"))
    if block.get("low_localizability") is not True:
        return max_steps
    soft = block.get("soft_max_turns")
    if isinstance(soft, bool) or not isinstance(soft, int):
        return max_steps
    return soft if 0 < soft < max_steps else max_steps


def _anchor_hit(action: object, payload: Mapping[str, Any]) -> bool:
    name = getattr(action, "action", action)
    if name not in ANCHOR_ACTIONS:
        return False
    if name == "match":
        inliers = _number(payload.get("inliers"))
        return inliers is not None and inliers >= MIN_MATCH_INLIERS
    if name == "ocr":
        return _count(payload.get("lines")) > 0
    if name == "reverse":
        return _count(payload.get("hits")) + _count(payload.get("results")) > 0
    return _count(payload.get("candidates")) > 0


def lift_turn_cap(
    cap: int, max_steps: int, actions: Sequence[object], payloads: Sequence[object],
) -> int:
    """Restore the full budget the first time a turn finds a real anchor."""
    if cap >= max_steps:
        return cap
    if len(actions) != len(payloads):
        return cap
    for action, payload in zip(actions, payloads, strict=True):
        if _anchor_hit(action, _mapping(payload)):
            return max_steps
    return cap
