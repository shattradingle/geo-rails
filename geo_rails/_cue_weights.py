"""Soft-cue weighting and hard-cue elimination over candidate countries.

Hard cues may eliminate a country, but only on an exact vocabulary mismatch; soft
cues (guardrails, road surface, camera era) only reweight, because a guardrail or
a patched road is evidence, never proof.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from . import meta

SOFT_WEIGHT = 0.5
SOFT_VOCABULARY = {
    "guardrails": ("w_beam", "box_beam", "wire_rope"),
    "surface": ("smooth_asphalt", "patched_asphalt", "concrete", "gravel",
                "cobblestone"),
    "camera_era": ("clear_day", "golden_hour", "overcast", "night"),
}
SOFT_TRAITS = frozenset(SOFT_VOCABULARY)


class CueError(ValueError):
    """The image, cue vocabulary, or a cue record is not usable."""


@dataclass(frozen=True)
class SoftCueResult:
    scores: Mapping[str, float]
    ranked: tuple[str, ...]
    eliminated: tuple[str, ...]


@dataclass(frozen=True)
class CueWeight:
    trait: str
    value: str
    weight: float


def _from_fields(trait: object, value: object, weight: object, explicit: bool) -> CueWeight:
    if not isinstance(trait, str) or not trait.strip():
        raise CueError(f"cue trait is empty: {trait!r}")
    if not isinstance(value, str) or not value.strip():
        raise CueError(f"cue value is empty: {value!r}")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise CueError(f"cue weight invalid: {weight!r}")
    if not math.isfinite(weight):
        raise CueError(f"cue weight invalid: {weight!r}")
    clean_trait = trait.strip()
    if not explicit and clean_trait in SOFT_TRAITS:
        weight = SOFT_WEIGHT
    return CueWeight(clean_trait, value.strip(), float(weight))


def _as_weight(cue: object) -> CueWeight:
    """Coerce a string, dict, or Detection-like object into a weighted cue."""
    if isinstance(cue, str):
        trait, value = meta.parse_cue(cue)
        return _from_fields(trait, value, SOFT_WEIGHT, explicit=False)
    if isinstance(cue, Mapping):
        return _from_fields(
            cue.get("trait"), cue.get("value"), cue.get("weight", 1.0),
            explicit="weight" in cue,
        )
    trait, value = getattr(cue, "trait", None), getattr(cue, "value", None)
    if isinstance(trait, str) and isinstance(value, str):
        return _from_fields(trait, value, getattr(cue, "weight", 1.0), explicit=True)
    raise CueError(f"unsupported cue record: {cue!r}")


def _coerce_many(cues: Sequence[object] | None) -> tuple[CueWeight, ...]:
    return tuple(_as_weight(cue) for cue in (cues or ()))


def _base_scores(countries: Mapping[str, float] | Sequence[str]) -> dict[str, float]:
    base = dict(countries) if isinstance(countries, Mapping) else {
        str(country): 0.0 for country in countries
    }
    if not base:
        raise CueError("at least one candidate country is required")
    for country, score in base.items():
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise CueError(f"score for {country!r} is not numeric: {score!r}")
        if not math.isfinite(score):
            raise CueError(f"score for {country!r} is not finite")
    return base


def _adjust_country(
    profile: Mapping[str, tuple[str, ...]] | None,
    hard: Sequence[CueWeight],
    soft: Sequence[CueWeight],
    soft_weight: float,
) -> tuple[bool, float]:
    if profile is None:
        return False, 0.0
    if any(cue.trait in profile and cue.value not in profile[cue.trait] for cue in hard):
        return True, 0.0
    delta = 0.0
    for cue in soft:
        if cue.trait not in profile:
            continue
        sign = 1.0 if cue.value in profile[cue.trait] else -1.0
        delta += sign * cue.weight * soft_weight
    return False, delta


def apply_soft_cues(
    countries: Mapping[str, float] | Sequence[str],
    soft_cues: Sequence[object] | None = None,
    hard_cues: Sequence[object] | None = None,
    *,
    book: meta.MetaBook | None = None,
    soft_weight: float = SOFT_WEIGHT,
) -> SoftCueResult:
    """Hard cues eliminate only exact incompatibilities; soft cues only reweight."""
    if not math.isfinite(soft_weight) or soft_weight < 0.0:
        raise ValueError("soft_weight must be finite and >= 0")
    base = _base_scores(countries)
    rules = book or meta.load_meta()
    hard = _coerce_many(hard_cues)
    soft = _coerce_many(soft_cues)
    adjusted: dict[str, float] = {}
    eliminated: list[str] = []
    for country, score in base.items():
        blocked, delta = _adjust_country(
            rules.countries.get(country), hard, soft, soft_weight
        )
        if blocked:
            eliminated.append(country)
        else:
            adjusted[country] = float(score) + delta
    ranked = tuple(sorted(adjusted, key=lambda name: (-adjusted[name], name)))
    return SoftCueResult(dict(adjusted), ranked, tuple(sorted(eliminated)))
