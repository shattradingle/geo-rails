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
from dataclasses import dataclass
from pathlib import Path

import cv2

from . import meta
from ._zeroshot import ZeroShotError, score_prompts, validate_scores

HIGH_SCORE = 0.72
HIGH_MARGIN = 0.18
MEDIUM_SCORE = 0.45
SOFT_WEIGHT = 0.5
NIGHT_LUMA = 40.0
Scorer = Callable[[Path, Sequence[str]], Sequence[float]]

PROMPT_TEMPLATES = {
    "driving_side": "a street view photo of traffic driving on the {value} side",
    "road_lines": "a street view photo with {value} road markings",
    "bollards": "a street view photo of a {value} street bollard",
    "poles": "a street view photo of a {value} utility pole",
    "plates": "a street view photo of a {value} vehicle licence plate",
    "signage": "a street view photo of a {value} road sign",
    "architecture": "a street view photo of {value} buildings",
}


class CueError(ValueError):
    """The image, cue vocabulary, or a cue record is not usable."""


@dataclass(frozen=True)
class Probe:
    name: str
    path: Path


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


@dataclass(frozen=True)
class SoftCueResult:
    scores: Mapping[str, float]
    ranked: tuple[str, ...]
    eliminated: tuple[str, ...]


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
    vocabulary = {
        key: tuple(sorted(allowed))
        for key, allowed in values.items()
        if allowed and key in PROMPT_TEMPLATES
    }
    if not vocabulary:
        raise CueError("furniture_meta.json yielded no cue vocabulary")
    return vocabulary


def _write_crop(path: Path, image: object) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise CueError(f"cannot encode crop {path}")
    path.write_bytes(encoded.tobytes())


def _night_enhanced(frame: object) -> object:
    """Lift shadow detail only on genuinely dark frames; daytime crops stay raw."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(grey.mean()) >= NIGHT_LUMA:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    light, a, b = cv2.split(lab)
    light = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(light)
    return cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)


def build_probes(image_path: str | os.PathLike[str], out_dir: Path) -> list[Probe]:
    """Full frame plus lower-half road/lines and mid-band poles/signs/plates."""
    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"image missing: {source}")
    frame = cv2.imread(str(source))
    if frame is None:
        raise CueError(f"cannot read image: {source}")
    frame = _night_enhanced(frame)
    height, width = frame.shape[:2]
    road = frame[height // 2 :, :]
    mid = frame[height // 4 : (3 * height) // 4, :]
    full_path, road_path, mid_path = (
        out_dir / "full.png", out_dir / "road.png", out_dir / "mid.png"
    )
    _write_crop(full_path, frame)
    _write_crop(road_path, road)
    _write_crop(mid_path, mid)
    return [Probe("full", full_path), Probe("road", road_path), Probe("mid", mid_path)]


def _groups(
    vocabulary: Mapping[str, Sequence[str]],
) -> tuple[list[str], list[tuple[str, Sequence[str], int, int]]]:
    prompts: list[str] = []
    groups: list[tuple[str, Sequence[str], int, int]] = []
    for trait, values in vocabulary.items():
        start = len(prompts)
        prompts.extend(render_prompt(trait, value) for value in values)
        groups.append((trait, values, start, len(prompts)))
    return prompts, groups


def _best_scores(
    probes: Sequence[Probe],
    prompts: Sequence[str],
    groups: Sequence[tuple[str, Sequence[str], int, int]],
    scorer: Scorer,
) -> dict[str, dict[str, tuple[float, str]]]:
    best = {
        trait: {value: (-1.0, "") for value in values}
        for trait, values, _start, _end in groups
    }
    for probe in probes:
        try:
            raw = scorer(probe.path, prompts)
            probs = validate_scores(raw, len(prompts))
        except (ZeroShotError, OSError, TypeError, ValueError) as exc:
            raise CueError(f"scorer failed on {probe.path}: {exc}") from exc
        for trait, values, start, end in groups:
            total = sum(probs[start:end])
            if total <= 0.0:
                continue
            for offset, value in enumerate(values):
                score = probs[start + offset] / total
                if score > best[trait][value][0]:
                    best[trait][value] = (score, probe.name)
    return best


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
        raw[trait] = {value: round(score, 6) for value, (score, _crop) in ranked}
        score, crop = ranked[0][1]
        second = ranked[1][1][0] if len(ranked) > 1 else 0.0
        margin = max(score - second, 0.0)
        if score < MEDIUM_SCORE:
            continue
        detection = Detection(
            trait, ranked[0][0], score, margin, crop, _log_odds(score)
        )
        if score >= HIGH_SCORE and margin >= HIGH_MARGIN:
            hard.append(detection)
        else:
            soft.append(detection)
    return hard, soft, raw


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
        probes = build_probes(source, Path(tmp))
        best = _best_scores(probes, prompts, groups, active)
    hard, soft, raw = _detections(best)
    recommended: dict[str, object] = {
        "cues": [f"{d.trait}:{d.value}" for d in hard],
        "soft_cues": [
            {"cue": f"{d.trait}:{d.value}", "weight": round(d.weight, 4)}
            for d in soft
        ],
    }
    return CueExtraction(
        str(source), tuple(hard), tuple(soft), raw, recommended
    )


def _coerce_detection(cue: object) -> Detection:
    if isinstance(cue, Detection):
        return cue
    if isinstance(cue, str):
        trait, value = meta.parse_cue(cue)
        return Detection(trait, value, 0.0, 0.0, "", 1.0)
    if isinstance(cue, Mapping):
        trait, value = cue.get("trait"), cue.get("value")
        weight = cue.get("weight", 1.0)
        if not isinstance(trait, str) or not trait.strip():
            raise CueError(f"cue trait is empty: {cue!r}")
        if not isinstance(value, str) or not value.strip():
            raise CueError(f"cue value is empty: {cue!r}")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise CueError(f"cue weight is not numeric: {weight!r}")
        if not math.isfinite(weight):
            raise CueError(f"cue weight is not finite: {weight!r}")
        return Detection(trait.strip(), value.strip(), 0.0, 0.0, "", float(weight))
    raise CueError(f"unsupported cue record: {cue!r}")


def _coerce_many(cues: Sequence[object] | None) -> tuple[Detection, ...]:
    return tuple(_coerce_detection(cue) for cue in (cues or ()))


def _base_scores(
    countries: Mapping[str, float] | Sequence[str],
) -> dict[str, float]:
    if isinstance(countries, Mapping):
        base = dict(countries)
    else:
        base = {str(country): 0.0 for country in countries}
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
    hard: Sequence[Detection],
    soft: Sequence[Detection],
    soft_weight: float,
) -> tuple[bool, float]:
    if profile is None:
        return False, 0.0
    if any(
        d.trait in profile and d.value not in profile[d.trait] for d in hard
    ):
        return True, 0.0
    delta = 0.0
    for detection in soft:
        if detection.trait not in profile:
            continue
        sign = 1.0 if detection.value in profile[detection.trait] else -1.0
        delta += sign * detection.weight * soft_weight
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
