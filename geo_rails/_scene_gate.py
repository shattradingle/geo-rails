"""Scene-context and rare-typology gates for zero-shot visual cues.

Water glare, forest trails and bare facades all score "road-like" on street
furniture prompts (kerbs, lines, bollards).  A cheap batched scene probe decides
whether the frame is actually a road before road traits are allowed to vote.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

SCENE_PROMPTS: tuple[str, ...] = (
    "a photo taken from a public road or street with vehicles and kerbs",
    "a photo dominated by open water: a sea, lake or wide river",
    "a photo of a nature trail, forest path or wild terrain",
    "a photo of an indoor room with walls, ceiling and furniture",
    "a photo of a bare building facade with no road in the frame",
)
SCENE_CONTEXTS: tuple[str, ...] = (
    "road_street", "open_water", "nature_trail", "indoor", "bare_facade",
)
ROAD_STREET = "road_street"
ROAD_TRAITS: tuple[str, ...] = (
    "driving_side", "guardrails", "road_lines", "bollards", "surface",
)
DOMINANCE_SCORE = 0.50
DOMINANCE_MARGIN = 0.08
# Road traits stay muzzled when the road prompt holds under a third of the frame's
# softmax mass, or when the non-road corners of the vocabulary own 70% of it.
ROAD_MIN_SHARE = 0.35
NON_ROAD_GATE_SHARE = 0.70
# A rare morphology must own over half the batched mass *and* beat the ordinary
# baseline by a wide margin: CLIP hands a lone rare prompt 0.9 for free because
# the softmax has nothing ordinary to spend the rest of the mass on.
TYPOLOGY_MIN_SCORE = 0.55
TYPOLOGY_BASELINE_MARGIN = 0.30
# Two rare prompts fighting over one frame is ambiguity, not a read: the winner
# must also put daylight between itself and the next-best label.
TYPOLOGY_RUNNER_UP_MARGIN = 0.15
# A ten-prompt softmax is too coarse to certify 0.99; never emit above this.
TYPOLOGY_CONFIDENCE_CAP = 0.90

TYPOLOGY_PROMPTS: tuple[tuple[str, str], ...] = (
    ("brick_masonry_facade", "a building facade of exposed red brick masonry"),
    ("soviet_panel_apartment", "a soviet-era concrete panel apartment block"),
    ("uk_guided_busway", "a UK guided busway with concrete guide rails"),
    ("offshore_stilt_house", "a house built on stilts over water or tidal flats"),
    ("volcanic_caldera_lake", "a volcanic caldera lake ringed by steep walls"),
    ("seawall_resort_bay",
     "a seaside resort beach promenade with turquoise water and a distant headland"),
    ("rocket_launch_gantry", "a rocket launch gantry with a service tower"),
)
# Ordinary-scene baseline pair.  Batching it beside the rare prompts gives the
# softmax something normal to compete for, so a rare label has to win on content.
TYPOLOGY_BASELINE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("ordinary_urban_scene",
     "an ordinary urban street, park, beach, residential neighborhood or monument"),
    ("ordinary_rural_scene",
     "an everyday countryside road, meadow, garden or suburban neighborhood"),
)
TYPOLOGY_BASELINE_LABELS: frozenset[str] = frozenset(
    label for label, _prompt in TYPOLOGY_BASELINE_PROMPTS
)
# Neutral reject: a desert salt flat has no rare label of its own, so without a
# generic "none of these" prompt the softmax hands 0.95 to the nearest rare one.
TYPOLOGY_REJECT_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "generic_landscape_reject",
        "a generic landscape, desert, salt flat, plain or ordinary scenery that "
        "matches none of these specific features",
    ),
)
TYPOLOGY_NON_EMITTABLE_LABELS: frozenset[str] = TYPOLOGY_BASELINE_LABELS | frozenset(
    label for label, _prompt in TYPOLOGY_REJECT_PROMPTS
)

TYPOLOGY_TEXT_PROMPTS: tuple[str, ...] = tuple(
    prompt for _label, prompt in (
        *TYPOLOGY_PROMPTS, *TYPOLOGY_BASELINE_PROMPTS, *TYPOLOGY_REJECT_PROMPTS
    )
)


def _safe_scores(
    probe_path: Path, prompts: Sequence[str],
    scorer: Callable[[Path, Sequence[str]], Sequence[float]],
) -> list[float] | None:
    """Score a batched prompt set, degrading to ``None`` on unusable output.

    Unit tests and callers pass synthetic scorers that return short lists; those
    must not crash the cue pass, which validates the real cue prompts itself.
    """
    try:
        raw = scorer(probe_path, prompts)
    except (OSError, RuntimeError, TypeError, ValueError):
        return None
    if not isinstance(raw, Sequence) or isinstance(raw, str) or len(raw) != len(prompts):
        return None
    scores: list[float] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            return None
        scores.append(number)
    return scores


def _shares(scores: Sequence[float], labels: Sequence[str]) -> dict[str, float]:
    total = sum(scores)
    if total <= 0.0:
        return {}
    return {label: scores[i] / total for i, label in enumerate(labels)}


def _unknown_scene() -> dict[str, Any]:
    return {
        "context": "unknown", "score": 0.0, "margin": 0.0,
        "scores": {}, "gate_road": False, "gated_traits": [],
    }


def classify_scene_context(
    probe_path: Path,
    scorer: Callable[[Path, Sequence[str]], Sequence[float]],
) -> dict[str, Any]:
    """Name the dominant scene context and decide whether road traits may vote."""
    scores = _safe_scores(probe_path, SCENE_PROMPTS, scorer)
    return _unknown_scene() if scores is None else scene_from_scores(scores)


def scene_from_scores(scores: Sequence[float]) -> dict[str, Any]:
    """Classify one already-batched scene score vector; a short vector degrades."""
    if len(scores) != len(SCENE_PROMPTS):
        return _unknown_scene()
    shares = _shares(scores, SCENE_CONTEXTS)
    if not shares:
        return _unknown_scene()
    ranked = sorted(shares.items(), key=lambda item: (-item[1], item[0]))
    context, score = ranked[0]
    margin = score - ranked[1][1] if len(ranked) > 1 else score
    # Gate on the road share itself, not on the winning label: when non-road mass
    # splits between water and bare facade no single context wins an election.
    road = shares.get(ROAD_STREET, 0.0)
    gate = road < ROAD_MIN_SHARE or (1.0 - road) >= NON_ROAD_GATE_SHARE
    if margin < DOMINANCE_MARGIN:
        # No dominant context: naming one would be an alphabet tie-break, not a read.
        return {
            **_unknown_scene(),
            "scores": {k: round(v, 4) for k, v in shares.items()},
            "gate_road": gate,
            "gated_traits": list(ROAD_TRAITS) if gate else [],
        }
    gate = gate and context != ROAD_STREET
    return {
        "context": context,
        "score": round(score, 4),
        "margin": round(margin, 4),
        "scores": {name: round(value, 4) for name, value in shares.items()},
        "gate_road": gate,
        "gated_traits": list(ROAD_TRAITS) if gate else [],
    }


def classify_typology(
    probe_path: Path,
    scorer: Callable[[Path, Sequence[str]], Sequence[float]],
) -> list[dict[str, Any]]:
    """Zero-shot probes for rare geo morphologies; never hard-excludes a region."""
    scores = _safe_scores(probe_path, TYPOLOGY_TEXT_PROMPTS, scorer)
    return [] if scores is None else typology_from_scores(scores)


def typology_from_scores(scores: Sequence[float]) -> list[dict[str, Any]]:
    """Keep rare labels that clear the reject class, the baseline and the runner-up."""
    if len(scores) != len(TYPOLOGY_TEXT_PROMPTS):
        return []
    if not all(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        for value in scores
    ):
        return []
    labels = tuple(
        label for label, _prompt in (
            *TYPOLOGY_PROMPTS, *TYPOLOGY_BASELINE_PROMPTS, *TYPOLOGY_REJECT_PROMPTS
        )
    )
    shares = _shares(scores, labels)
    baseline = max(
        (shares.get(label, 0.0) for label in TYPOLOGY_NON_EMITTABLE_LABELS),
        default=0.0,
    )
    rows: list[dict[str, Any]] = []
    for label, prompt in TYPOLOGY_PROMPTS:
        share = shares.get(label, 0.0)
        runner_up = max(
            (value for other, value in shares.items() if other != label), default=0.0
        )
        if share < TYPOLOGY_MIN_SCORE:
            continue
        if share - baseline < TYPOLOGY_BASELINE_MARGIN:
            continue
        if share - runner_up < TYPOLOGY_RUNNER_UP_MARGIN:
            continue
        rows.append({
            "label": label,
            "score": round(min(share, TYPOLOGY_CONFIDENCE_CAP), 4),
            "margin": round(share - runner_up, 4),
            "prompt": prompt,
        })
    rows.sort(key=lambda row: (-float(row["score"]), str(row["label"])))
    return rows


def gate_road_traits(
    traits: Sequence[str], scene: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split cue traits into those the scene allows and those it gates off."""
    blocked = frozenset(str(t) for t in (scene.get("gated_traits") or ()))
    if not blocked:
        return tuple(traits), ()
    allowed = tuple(trait for trait in traits if trait not in blocked)
    return allowed, tuple(sorted({trait for trait in traits if trait in blocked}))
