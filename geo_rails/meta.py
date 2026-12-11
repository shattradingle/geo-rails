"""Regional street-furniture exclusions + hierarchical StreetCLIP narrowing.

The JSON rulebook is parsed once at the boundary into typed mappings. Exclusion
logic is pure; model inference stays behind ``_predict`` so tests can mock it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ._osv5m_prior import ensemble_country_scores
from .subregion import SubRegion, parse_subregions

DATA_PATH = Path(__file__).with_name("data") / "furniture_meta.json"
TRAIT_KEYS = (
    "driving_side", "road_lines", "bollards", "poles", "plates",
    "signage", "architecture",
)


class MetaError(ValueError):
    """The rulebook or a StreetCLIP reply is not usable evidence."""


@dataclass(frozen=True)
class MetaBook:
    version: int
    countries: Mapping[str, Mapping[str, tuple[str, ...]]]
    cities: Mapping[str, tuple[str, ...]]
    london: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    subregions: Mapping[str, SubRegion] = field(default_factory=dict)


@dataclass(frozen=True)
class Cue:
    key: str
    values: tuple[str, ...]
    countries: tuple[str, ...]


@dataclass(frozen=True)
class Elimination:
    country: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class FilterResult:
    surviving: tuple[str, ...]
    eliminated: tuple[Elimination, ...]
    observed: tuple[str, ...]


@dataclass(frozen=True)
class Score:
    label: str
    score: float


@dataclass(frozen=True)
class CityScore:
    label: str
    city: str
    country: str
    score: float


@dataclass(frozen=True)
class HierarchicalResult:
    image: str
    observed: tuple[str, ...]
    surviving: tuple[str, ...]
    country_scores: tuple[Score, ...]
    city_scores: tuple[CityScore, ...]
    exclusions: tuple[Elimination, ...]
    latency_s: float
    status: str

    def to_dict(self) -> dict[str, object]:
        return {
            "image": self.image,
            "observed": list(self.observed),
            "surviving": list(self.surviving),
            "status": self.status,
            "latency_s": round(self.latency_s, 2),
            "country_scores": [
                {"label": s.label, "score": round(s.score, 6)}
                for s in self.country_scores
            ],
            "city_scores": [
                {
                    "label": s.label,
                    "city": s.city,
                    "country": s.country,
                    "score": round(s.score, 6),
                }
                for s in self.city_scores
            ],
            "exclusions": [
                {"country": e.country, "reasons": list(e.reasons)}
                for e in self.exclusions
            ],
        }


def _token(value: str, field_name: str) -> str:
    token = " ".join(value.strip().lower().replace("-", "_").split())
    if not token:
        raise MetaError(f"{field_name} is empty")
    return token


def _trait_values(key: str, raw: object) -> tuple[str, ...]:
    if isinstance(raw, str):
        values = (raw,)
    elif isinstance(raw, list) and raw:
        values = tuple(raw)
    else:
        raise MetaError(f"trait {key!r} must be a string or non-empty list")
    if any(not isinstance(v, str) for v in values):
        raise MetaError(f"trait {key!r} contains a non-string")
    clean = tuple(_token(v, f"trait {key}") for v in values)
    if len(set(clean)) != len(clean):
        raise MetaError(f"trait {key!r} has duplicate values")
    return clean


def _parse_countries(raw: object) -> dict[str, dict[str, tuple[str, ...]]]:
    if not isinstance(raw, dict) or not raw:
        raise MetaError("countries must be a non-empty object")
    countries: dict[str, dict[str, tuple[str, ...]]] = {}
    for country, traits in raw.items():
        if not isinstance(country, str) or not country.strip():
            raise MetaError("country name is empty")
        if not isinstance(traits, dict):
            raise MetaError(f"traits for {country!r} are not an object")
        missing = [key for key in TRAIT_KEYS if key not in traits]
        if missing:
            raise MetaError(f"{country!r} missing traits: {missing}")
        countries[country] = {
            key: _trait_values(key, traits[key]) for key in TRAIT_KEYS
        }
    return countries


def _parse_cities(
    raw: object, countries: Mapping[str, Mapping[str, tuple[str, ...]]]
) -> dict[str, tuple[str, ...]]:
    if not isinstance(raw, dict):
        raise MetaError("country_cities must be an object")
    cities: dict[str, tuple[str, ...]] = {}
    for country in countries:
        raw_cities = raw.get(country)
        if not isinstance(raw_cities, list) or not 5 <= len(raw_cities) <= 8:
            raise MetaError(f"{country!r} needs 5..8 major cities")
        if any(not isinstance(city, str) or not city.strip() for city in raw_cities):
            raise MetaError(f"{country!r} has an empty city name")
        cities[country] = tuple(city.strip() for city in raw_cities)
    return cities


def _parse_london(raw: object) -> dict[str, tuple[str, ...]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise MetaError("london detail must be an object")
    return {key: _trait_values(key, raw[key]) for key in TRAIT_KEYS if key in raw}


def _parse_book(raw: object) -> MetaBook:
    if not isinstance(raw, dict):
        raise MetaError("rulebook root is not an object")
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise MetaError("rulebook version must be an integer")
    countries = _parse_countries(raw.get("countries"))
    london = raw.get("london")
    return MetaBook(
        version,
        countries,
        _parse_cities(raw.get("country_cities"), countries),
        _parse_london(london),
        parse_subregions(london, MetaError),
    )


def load_meta(path: str | Path | None = None) -> MetaBook:
    target = Path(path) if path is not None else DATA_PATH
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MetaError(f"cannot read rulebook {target}: {exc}") from exc
    return _parse_book(raw)


def list_cues(book: MetaBook | None = None) -> tuple[Cue, ...]:
    rules = book or load_meta()
    values: dict[str, set[str]] = {}
    owners: dict[str, set[str]] = {}
    for country, traits in rules.countries.items():
        for key, allowed in traits.items():
            values.setdefault(key, set()).update(allowed)
            owners.setdefault(key, set()).add(country)
    return tuple(
        Cue(key, tuple(sorted(values[key])), tuple(sorted(owners[key])))
        for key in sorted(values)
    )


def parse_cue(text: str) -> tuple[str, str]:
    if not isinstance(text, str):
        raise MetaError(f"cue must be a string: {text!r}")
    raw = text.strip()
    for separator in (":", "="):
        key, found, value = raw.partition(separator)
        if found:
            clean_key = _token(key, "cue key").replace(" ", "_")
            return clean_key, _token(value, "cue value")
    raise MetaError(f"cue must be key:value or key=value: {text!r}")


def filter_regions(
    observed_cues: Sequence[str], book: MetaBook | None = None
) -> FilterResult:
    if isinstance(observed_cues, str):
        raise MetaError("observed_cues must be a sequence of cue strings")
    parsed = tuple(parse_cue(cue) for cue in observed_cues)
    rules = book or load_meta()
    surviving: list[str] = []
    eliminated: list[Elimination] = []
    for country, traits in rules.countries.items():
        reasons: list[str] = []
        for key, value in parsed:
            allowed = traits.get(key)
            if allowed is not None and value not in allowed:
                reasons.append(f"{key}={value}: not in {list(allowed)}")
        if reasons:
            eliminated.append(Elimination(country, tuple(reasons)))
        else:
            surviving.append(country)
    return FilterResult(
        tuple(sorted(surviving)),
        tuple(sorted(eliminated, key=lambda item: item.country)),
        tuple(observed_cues),
    )


def _predict(
    image: str | Path,
    labels: tuple[str, ...],
    top_k: int,
    *,
    timeout: float,
    python_exe: str | Path | None,
) -> tuple[Score, ...]:
    from . import embed

    result = embed.predict_region(
        image,
        labels,
        top_k,
        timeout=timeout,
        python_exe=python_exe,
        force_subprocess=python_exe is not None,
    )
    allowed = set(labels)
    scores: list[Score] = []
    for prediction in result.predictions:
        if prediction.label not in allowed:
            raise MetaError(f"worker returned unknown label: {prediction.label!r}")
        scores.append(Score(prediction.label, float(prediction.score)))
    return tuple(scores)


def hierarchical_predict(
    image_path: str | Path,
    observed_cues: Sequence[str] | None = None,
    *,
    top: int = 5,
    timeout: float = 900.0,
    python_exe: str | Path | None = None,
    book: MetaBook | None = None,
) -> HierarchicalResult:
    """Hard exclusions -> country StreetCLIP -> cities inside the top 3 countries."""
    if top < 1:
        raise ValueError("top must be >= 1")
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"image missing: {image}")
    started = time.monotonic()
    rules = book or load_meta()
    filtered = filter_regions(observed_cues or (), rules)
    if not filtered.surviving:
        return HierarchicalResult(
            str(image),
            filtered.observed,
            (),
            (),
            (),
            filtered.eliminated,
            time.monotonic() - started,
            "unpinnable",
        )
    blended = ensemble_country_scores(
        image,
        [(score.label, score.score) for score in _predict(
            image, filtered.surviving, len(filtered.surviving),
            timeout=timeout, python_exe=python_exe)],
        filtered.observed, timeout=timeout)
    country_scores = tuple(Score(label, value) for label, value in blended)
    if any(score.label not in filtered.surviving for score in country_scores):
        raise MetaError("country scores left the surviving set")
    top_countries = [score.label for score in country_scores[:3]]
    labels: list[str] = []
    lookup: dict[str, tuple[str, str]] = {}
    for country in top_countries:
        for city in rules.cities[country]:
            label = f"{city}, {country}"
            labels.append(label)
            lookup[label] = (city, country)
    city_scores: tuple[CityScore, ...] = ()
    if labels:
        predictions = _predict(
            image,
            tuple(labels),
            min(top, len(labels)),
            timeout=timeout,
            python_exe=python_exe,
        )
        city_scores = tuple(
            CityScore(p.label, *lookup[p.label], p.score)
            for p in predictions
            if p.label in lookup
        )
    return HierarchicalResult(
        str(image),
        filtered.observed,
        filtered.surviving,
        country_scores,
        city_scores,
        filtered.eliminated,
        time.monotonic() - started,
        "ok" if country_scores else "unpinnable",
    )
