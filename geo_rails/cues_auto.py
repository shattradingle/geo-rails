"""Zero-shot street-furniture cue tagger over full / road / mid-band crops.

High-confidence cues may feed hard exclusions; medium cues carry log-odds weights
so they nudge country ranking without ever eliminating a region.  The cue
vocabulary comes from ``data/furniture_meta.json`` at the boundary.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import meta
from ._cue_probes import Probe, ProbeError, build_probes
from ._cue_weights import (
    SOFT_TRAITS,
    SOFT_VOCABULARY,
    SOFT_WEIGHT,
    CueError,
    SoftCueResult,
    apply_soft_cues,
)
from ._scene_gate import (
    SCENE_PROMPTS,
    TYPOLOGY_TEXT_PROMPTS,
    gate_road_traits,
    scene_from_scores,
    typology_from_scores,
)
from ._zeroshot import ZeroShotError, score_prompts, validate_scores

HIGH_SCORE = 0.72
HIGH_MARGIN = 0.18
MEDIUM_SCORE = 0.45
MEDIUM_MARGIN = 0.08
Scorer = Callable[[Path, Sequence[str]], Sequence[float]]

PROMPT_TEMPLATES = {
    "driving_side": "a street view photo of traffic driving on the {value} side",
    "road_lines": "a street view photo with {value} road markings",
    "bollards": "a street view photo of a {value} street bollard",
    "poles": "a street view photo of a {value} utility pole",
    "plates": "a street view photo of a {value} vehicle licence plate",
    "signage": "a street view photo of a {value} road sign",
    "architecture": "a street view photo of {value} buildings",
    "guardrails": "a street view photo of a {value} guardrail",
    "surface": "a street view photo of a {value} road surface",
    "camera_era": "a street view photo taken in {value} conditions",
}

# SOFT_VOCABULARY/SOFT_TRAITS live in _cue_weights: hard exclusions stay limited
# to the JSON country book, soft traits only reweight or trigger a meta_lookup.
ABSENT_VALUE = "__none__"
ABSENT_PROMPTS: Mapping[str, str] = {
    "bollards": "a street view photo with no bollards or roadside posts",
    "poles": "a street view photo with no utility poles or masts",
    "plates": "a street view photo with no visible vehicle licence plates",
    "signage": "a street view photo with no road signs or street signs",
    "road_lines": "a street view photo with no painted road markings",
    "guardrails": "a street view photo with no roadside guardrail",
}
__all__ = [
    "CueError", "CueExtraction", "Detection", "SOFT_TRAITS", "SOFT_VOCABULARY",
    "SOFT_WEIGHT", "SoftCueResult", "apply_soft_cues", "extract_visual_cues",
    "load_vocabulary", "render_prompt",
]
META_CATEGORY = {
    "poles": "utility_poles", "guardrails": "guardrails",
    "plates": "license_plates", "signage": "street_signs",
    "architecture": "architecture_roofs", "road_lines": "road_lines",
    "bollards": "bollards",
}


@dataclass(frozen=True)
class Detection:
    trait: str
    value: str
    score: float
    margin: float
    crop: str
    weight: float

    def to_dict(self) -> dict[str, object]:
        return {
            "trait": self.trait,
            "value": self.value,
            "score": round(self.score, 6),
            "margin": round(self.margin, 6),
            "crop": self.crop,
            "weight": round(self.weight, 4),
        }


@dataclass(frozen=True)
class CueExtraction:
    image: str
    hard_cues: tuple[Detection, ...]
    soft_cues: tuple[Detection, ...]
    raw_scores: Mapping[str, Mapping[str, float]]
    recommended_meta_args: Mapping[str, object]
    scene_context: Mapping[str, object] = field(default_factory=dict)
    typology: tuple[Mapping[str, object], ...] = ()


def render_prompt(trait: str, value: str) -> str:
    template = PROMPT_TEMPLATES.get(trait)
    if template is None:
        raise CueError(f"no prompt template for trait {trait!r}")
    phrase = " ".join(value.replace("_", " ").split())
    if not phrase:
        raise CueError(f"empty value for trait {trait!r}")
    return template.format(value=phrase)


def load_vocabulary(book: meta.MetaBook | None = None) -> dict[str, tuple[str, ...]]:
    """Collect every allowed value per trait, including the London detail block."""
    rules = book or meta.load_meta()
    values: dict[str, set[str]] = {key: set() for key in meta.TRAIT_KEYS}
    for traits in rules.countries.values():
        for key, allowed in traits.items():
            values.setdefault(key, set()).update(allowed)
    for key, allowed in rules.london.items():
        if key in values:
            values[key].update(allowed)
    for key, allowed in SOFT_VOCABULARY.items():
        values.setdefault(key, set()).update(allowed)
    vocabulary = {
        key: tuple(sorted(allowed))
        for key, allowed in values.items()
        if allowed and key in PROMPT_TEMPLATES
    }
    if not vocabulary:
        raise CueError("furniture_meta.json yielded no cue vocabulary")
    return vocabulary


def _groups(
    vocabulary: Mapping[str, Sequence[str]],
) -> tuple[list[str], list[tuple[str, Sequence[str], int, int]]]:
    prompts: list[str] = []
    groups: list[tuple[str, Sequence[str], int, int]] = []
    for trait, values in vocabulary.items():
        start = len(prompts)
        prompts.extend(render_prompt(trait, value) for value in values)
        group_values = tuple(values)
        if trait in ABSENT_PROMPTS:
            prompts.append(ABSENT_PROMPTS[trait])
            group_values = (*group_values, ABSENT_VALUE)
        groups.append((trait, group_values, start, len(prompts)))
    return prompts, groups


def _best_scores(
    probes: Sequence[Probe], prompts: Sequence[str],
    groups: Sequence[tuple[str, Sequence[str], int, int]], scorer: Scorer,
    extra_prompts: Sequence[str] = (),
) -> tuple[dict[str, dict[str, tuple[float, str]]], dict[str, tuple[float, ...]]]:
    """Score cue prompts plus the scene/typology extras in one call per probe.

    Batching keeps the scorer call count (and probed filenames) identical to the
    cue-only pass, so existing callers and tests observe the same sequence.
    """
    best = {t: {v: (-1.0, "") for v in vals} for t, vals, _s, _e in groups}
    batched = [*prompts, *extra_prompts]
    extras: dict[str, tuple[float, ...]] = {}
    for probe in probes:
        try:
            probs = validate_scores(scorer(probe.path, batched), len(batched))
        except (ZeroShotError, OSError, TypeError, ValueError) as exc:
            raise CueError(f"scorer failed on {probe.path}: {exc}") from exc
        extras[probe.name] = probs[len(prompts):]
        for trait, values, start, end in groups:
            total = sum(probs[start:end])
            if total <= 0.0:
                continue
            for offset, value in enumerate(values):
                score = probs[start + offset] / total
                if score > best[trait][value][0]:
                    best[trait][value] = (score, probe.name)
    return best, extras


def _gate_detections(
    hard: Sequence[Detection], soft: Sequence[Detection], scene: Mapping[str, object],
) -> tuple[list[Detection], list[Detection]]:
    """Road traits may only vote when the frame is actually a road or street."""
    traits = sorted({d.trait for d in (*hard, *soft)})
    _allowed, gated = gate_road_traits(traits, dict(scene))
    if not gated:
        return list(hard), list(soft)
    blocked = frozenset(gated)
    return (
        [detection for detection in hard if detection.trait not in blocked],
        [detection for detection in soft if detection.trait not in blocked],
    )


def _log_odds(score: float) -> float:
    clamped = min(max(score, 0.02), 0.98)
    return math.log(clamped / (1.0 - clamped))


def _detections(
    best: Mapping[str, Mapping[str, tuple[float, str]]],
) -> tuple[list[Detection], list[Detection], dict[str, dict[str, float]]]:
    hard: list[Detection] = []
    soft: list[Detection] = []
    raw: dict[str, dict[str, float]] = {}
    for trait, values in best.items():
        ranked = sorted(values.items(), key=lambda item: -item[1][0])
        raw[trait] = {v: round(s, 6) for v, (s, _c) in ranked if v != ABSENT_VALUE}
        top_val, (score, crop) = ranked[0]
        if top_val == ABSENT_VALUE:
            continue
        second = ranked[1][1][0] if len(ranked) > 1 else 0.0
        margin = max(score - second, 0.0)
        if score < MEDIUM_SCORE or margin < MEDIUM_MARGIN:
            continue
        is_soft = trait in SOFT_TRAITS
        det = Detection(trait, top_val, score, margin, crop, SOFT_WEIGHT if is_soft else _log_odds(score))
        (soft if is_soft or score < HIGH_SCORE or margin < HIGH_MARGIN else hard).append(det)
    return hard, soft, raw


def _meta_calls(detections: Sequence[Detection]) -> list[dict[str, str]]:
    """Map cue traits onto plonkit categories so the next lookup is direct."""
    calls: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for detection in detections:
        category = META_CATEGORY.get(detection.trait)
        if category is None:
            continue
        keywords = " ".join(detection.value.replace("_", " ").split())
        if (category, keywords) in seen:
            continue
        seen.add((category, keywords))
        calls.append({"category": category, "keywords": keywords})
    return calls


def extract_visual_cues(
    image_path: str | os.PathLike[str],
    *,
    vocabulary: Mapping[str, Sequence[str]] | None = None,
    book: meta.MetaBook | None = None,
    scorer: Scorer = score_prompts,
    timeout: float = 900.0,
) -> CueExtraction:
    """Score every cue value on structured crops and split hard/soft evidence."""
    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"image missing: {source}")
    vocab = vocabulary or load_vocabulary(book)
    prompts, groups = _groups(vocab)
    active = scorer
    if scorer is score_prompts:
        def active(path: Path, texts: Sequence[str]) -> Sequence[float]:
            return score_prompts(path, texts, timeout=timeout)
    with tempfile.TemporaryDirectory(prefix="cue_probes_") as tmp:
        try:
            probes = build_probes(source, Path(tmp))
        except ProbeError as exc:
            raise CueError(str(exc)) from exc
        best, extras = _best_scores(
            probes, prompts, groups, active, (*SCENE_PROMPTS, *TYPOLOGY_TEXT_PROMPTS)
        )
    hard, soft, raw = _detections(best)
    # Scene and typology probes ride the full-frame probe, so both describe the frame.
    extra = extras.get("full") or next(iter(extras.values()), ())
    scene = scene_from_scores(extra[: len(SCENE_PROMPTS)])
    typology = typology_from_scores(extra[len(SCENE_PROMPTS):])
    hard, soft = _gate_detections(hard, soft, scene)
    calls = _meta_calls([*hard, *soft])
    recommended: dict[str, object] = {
        "cues": [f"{d.trait}:{d.value}" for d in hard],
        "soft_cues": [{"cue": f"{d.trait}:{d.value}", "weight": round(d.weight, 4)} for d in soft],
        "meta_calls": calls,
        "categories": sorted({call["category"] for call in calls}),
        "scene_context": scene,
        "typology": typology,
    }
    if calls:
        recommended["category"] = calls[0]["category"]
        recommended["keywords"] = calls[0]["keywords"]
    return CueExtraction(
        str(source), tuple(hard), tuple(soft), raw, recommended, scene, tuple(typology)
    )
