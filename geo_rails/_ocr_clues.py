"""Deterministic clue extraction from OCR text.

Everything here is pure: OCR text in, typed clues and country priors out. The
JSON tables are parsed once at this boundary, so the matching code never deals
with loose dicts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from ._ocr_gazetteer import (
    PlaceMatch,
    match_places,
    repair_compact_lines,
    resolve_city_hint,
    resolve_country_hint,
    street_query_variants,
)
from ._ocr_noise import script_prior_allowed, split_movable_livery
from ._ocr_tables import (
    DIACRITIC_PRIORS,
    DIGIT_RUN,
    MIN_TOTAL_DIGITS,
    PHONE,
    PLATE_PATTERNS,
    PLATE_TOKEN,
    POSTCODE_RULES,
    SCRIPT_PRIORS,
    SCRIPT_RANGES,
    STREET_RULES,
    TLD_RULES,
    URL,
)

DATA_DIR = Path(__file__).resolve().parent / "data/clues"


@dataclass(frozen=True)
class Clue:
    kind: str
    value: str
    country: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind, "value": self.value,
            "country": self.country, "detail": self.detail,
        }


@dataclass(frozen=True)
class RegionPack:
    iso2: str
    dial: str
    plates: dict[str, tuple[str, ...]]
    area_codes: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class ClueData:
    dial_to_iso2: dict[str, tuple[str, ...]]
    regions: tuple[RegionPack, ...]


@dataclass(frozen=True)
class ClueBundle:
    clues: tuple[Clue, ...]
    country_priors: dict[str, float]
    queries: tuple[str, ...]
    fallbacks: dict[str, tuple[str, ...]] = field(default_factory=dict)
    movable_lines: tuple[str, ...] = ()


def _load_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read clue table {path}: {exc}") from exc


def _string_tuple(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise TypeError(f"{where} must be a list of strings")
    return tuple(value)


def _parse_entries(raw: object, where: str) -> dict[str, tuple[str, ...]]:
    if not isinstance(raw, dict):
        raise TypeError(f"{where} must be an object")
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        raise TypeError(f"{where} has no entries object")
    table: dict[str, tuple[str, ...]] = {}
    for key, labels in entries.items():
        if not isinstance(key, str):
            raise TypeError(f"{where} has a non-string key")
        table[key] = _string_tuple(labels, f"{where}[{key}]")
    return table


def _parse_dial_map(raw: object) -> dict[str, tuple[str, ...]]:
    if not isinstance(raw, dict):
        raise TypeError("dial_to_iso2.json must be an object")
    return {key: _string_tuple(val, f"dial {key}") for key, val in raw.items()}


@lru_cache(maxsize=1)
def _load_default() -> ClueData:
    dials = _parse_dial_map(_load_json(DATA_DIR / "dial_to_iso2.json"))
    raw_regions = _load_json(DATA_DIR / "regions.json")
    if not isinstance(raw_regions, dict):
        raise TypeError("regions.json must be an object")
    packs: list[RegionPack] = []
    for iso2, dial in raw_regions.items():
        if not isinstance(iso2, str) or not isinstance(dial, str):
            raise TypeError("regions.json must map strings to strings")
        folder = DATA_DIR / "regions" / iso2
        plates_path, areas_path = folder / "plates.json", folder / "area_codes.json"
        plates = _parse_entries(_load_json(plates_path), str(plates_path)) if plates_path.exists() else {}
        areas = _parse_entries(_load_json(areas_path), str(areas_path)) if areas_path.exists() else {}
        packs.append(RegionPack(iso2.upper(), dial, plates, areas))
    return ClueData(dials, tuple(packs))


def load_clue_data() -> ClueData:
    """Load the bundled tables once; malformed tables fail loudly at load."""
    return _load_default()


def _bump(priors: dict[str, float], iso2: str, weight: float) -> None:
    priors[iso2] = round(priors.get(iso2, 0.0) + weight, 3)


def _script_and_letter_clues(text: str) -> tuple[list[Clue], dict[str, float]]:
    clues: list[Clue] = []
    priors: dict[str, float] = {}
    for script, ranges in SCRIPT_RANGES:
        count = sum(1 for ch in text if any(lo <= ord(ch) <= hi for lo, hi in ranges))
        if count:
            clues.append(Clue("script", script, None, f"{count} chars"))
            if not script_prior_allowed(count):
                continue
            for iso2, weight in SCRIPT_PRIORS[script]:
                _bump(priors, iso2, weight * min(count, 3) / 3)
    for iso2, chars, weight in DIACRITIC_PRIORS:
        hits = sum(1 for ch in text if ch in chars)
        if hits:
            clues.append(Clue("diacritic", iso2, iso2, f"{hits} chars from {chars}"))
            _bump(priors, iso2, weight * min(hits, 3) / 3)
    return clues, priors


def _dial_clues(text: str, data: ClueData) -> tuple[list[Clue], dict[str, float]]:
    clues: list[Clue] = []
    priors: dict[str, float] = {}
    for match in re.finditer(r"\+\s*(\d[\d\s().-]{2,})", text):
        digits = re.sub(r"\D", "", match.group(1))
        for width in (3, 2, 1):
            code = digits[:width]
            if code in data.dial_to_iso2:
                clues.append(Clue("dial", f"+{code}", data.dial_to_iso2[code][0], "calling code"))
                for iso2 in data.dial_to_iso2[code]:
                    _bump(priors, iso2, 0.8)
                break
    return clues, priors


def _postcode_clues(text: str) -> tuple[list[Clue], dict[str, float]]:
    clues: list[Clue] = []
    priors: dict[str, float] = {}
    for pattern, country, candidates in POSTCODE_RULES:
        for match in pattern.finditer(text):
            value = re.sub(r"\s+", " ", match.group(0)).upper()
            clues.append(Clue("postcode", value, country, "postal format"))
            for iso2 in candidates:
                _bump(priors, iso2, 0.45 if country else 0.22)
    return clues, priors


def _tld_clues(text: str) -> tuple[list[Clue], dict[str, float]]:
    clues: list[Clue] = []
    priors: dict[str, float] = {}
    lower = text.lower()
    for tld, iso2 in TLD_RULES:
        if re.search(rf"{re.escape(tld)}(?![a-z0-9])", lower):
            clues.append(Clue("tld", tld, iso2, "domain suffix"))
            _bump(priors, iso2, 0.65)
    return clues, priors


def _area_clues(text: str, data: ClueData) -> tuple[list[Clue], dict[str, float]]:
    clues: list[Clue] = []
    priors: dict[str, float] = {}
    runs = [re.sub(r"\D", "", m.group(0)) for m in DIGIT_RUN.finditer(text)]
    for pack in data.regions:
        minimum = MIN_TOTAL_DIGITS.get(pack.iso2.lower(), 10)
        for key, labels in pack.area_codes.items():
            if len(key) >= minimum - 4:
                continue
            if any(len(run) >= minimum and run.startswith(key) for run in runs):
                clues.append(Clue("area_code", key, pack.iso2, labels[0]))
                _bump(priors, pack.iso2, 0.9)
    return clues, priors


def _plate_prefix(token: str, keys: Sequence[str]) -> str | None:
    return next((key for key in keys if token.startswith(key)), None)


def _plate_clues(text: str, data: ClueData) -> tuple[list[Clue], dict[str, float]]:
    clues: list[Clue] = []
    priors: dict[str, float] = {}
    upper = text.upper()
    tokens = PLATE_TOKEN.findall(upper)
    for pack in data.regions:
        found: list[str] = []
        patterns = PLATE_PATTERNS.get(pack.iso2.lower(), ())
        for pattern in patterns:
            for match in pattern.finditer(upper):
                found.append(match.group(1))
        if not patterns:
            keys = sorted(pack.plates, key=len, reverse=True)
            # Unprefixed plates only match when a key actually prefixes the token.
            found.extend(
                prefixed for token in tokens if (prefixed := _plate_prefix(token, keys)) is not None
            )
        for code in found:
            if code in pack.plates:
                clues.append(Clue("plate", code, pack.iso2, pack.plates[code][0]))
                _bump(priors, pack.iso2, 0.6)
    return clues, priors


def _keyword_pattern(keyword: str) -> re.Pattern[str]:
    # OCR often drops spaces between capitals (BAKERSTREET), so substring matching
    # beats word boundaries for Latin street words.
    return re.compile(re.escape(keyword), re.I)


def _clean_query(line: str) -> str:
    text = URL.sub(" ", line)
    text = PHONE.sub(" ", text)
    text = re.sub(r"[^\w\s\-'./&]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip(" -.,;:\t")


def _street_clues(lines: Sequence[str], city_hint: str | None) -> tuple[
    list[Clue], list[str], dict[str, float], dict[str, tuple[str, ...]]
]:
    clues: list[Clue] = []
    ranked: dict[str, float] = {}
    priors: dict[str, float] = {}
    fallbacks: dict[str, list[str]] = {}
    for line in lines:
        hits = [(keyword, iso2) for keyword, iso2 in STREET_RULES if _keyword_pattern(keyword).search(line)]
        if not hits:
            continue
        query = _clean_query(line)
        if len(query) < 4:
            continue
        variants = street_query_variants(query, city_hint)
        primary = variants[0]
        score = 1.0 + min(len(hits), 3) * 0.2
        if re.search(r"\d", primary):
            score += 0.15
        ranked[primary] = max(ranked.get(primary, 0.0), score)
        fallbacks.setdefault(primary, [])
        for variant in variants[1:]:
            if variant != primary and variant not in fallbacks[primary]:
                fallbacks[primary].append(variant)
        for keyword, iso2 in hits[:3]:
            clues.append(Clue("street", keyword, iso2, primary))
            if iso2:
                _bump(priors, iso2, 0.3)
    ordered = sorted(ranked.items(), key=lambda item: (-item[1], item[0]))
    return (
        clues, [query for query, _ in ordered], priors,
        {query: tuple(items) for query, items in fallbacks.items()},
    )


def _place_clues(
    text: str, city_hint: str | None, country_hint: str | None,
    priors: dict[str, float],
) -> tuple[list[Clue], list[str], PlaceMatch | None]:
    clues: list[Clue] = []
    hint_city = resolve_city_hint(city_hint) if city_hint else None
    hint_country = resolve_country_hint(country_hint) if country_hint else None
    if hint_country:
        _bump(priors, hint_country, 0.9)
    if hint_city:
        if hint_city.iso2:
            _bump(priors, hint_city.iso2, 0.7)
        clues.append(Clue("city", hint_city.value, hint_city.iso2 or None, "caller hint"))
    places = match_places(text)
    for place in places:
        clues.append(Clue(place.kind, place.value, place.iso2, "gazetteer"))
        _bump(priors, place.iso2, 0.7 if place.kind == "country" else 0.55)
    return clues, [p.value for p in places if p.kind == "city"], hint_city


def extract_clues(
    lines: Sequence[str], data: ClueData | None = None, *,
    city_hint: str | None = None, country_hint: str | None = None,
) -> ClueBundle:
    """Turn OCR lines into clues, ranked Nominatim queries and ISO2 priors."""
    tables = data or load_clue_data()
    fixed_lines, movable_lines = split_movable_livery(lines)
    lines = repair_compact_lines(fixed_lines, tuple(k for k, _ in STREET_RULES))
    text = "\n".join(lines)
    clues: list[Clue] = []
    priors: dict[str, float] = {}
    place_clues, city_names, hint_city = _place_clues(text, city_hint, country_hint, priors)
    clues.extend(place_clues)
    for extractor in (
        lambda: _script_and_letter_clues(text),
        lambda: _dial_clues(text, tables),
        lambda: _postcode_clues(text),
        lambda: _tld_clues(text),
        lambda: _area_clues(text, tables),
        lambda: _plate_clues(text, tables),
    ):
        extra, weights = extractor()
        clues.extend(extra)
        for iso2, weight in weights.items():
            _bump(priors, iso2, weight)
    if hint_city:
        city_names.insert(0, hint_city.value)
    city_hint_value = city_names[0] if city_names else None
    street, queries, street_priors, fallbacks = _street_clues(lines, city_hint_value)
    clues.extend(street)
    for iso2, weight in street_priors.items():
        _bump(priors, iso2, weight)
    if not queries and city_names:
        queries = list(dict.fromkeys(city_names))
    elif city_names:
        for query in queries:
            fallbacks.setdefault(query, ())
            if city_names[0] not in fallbacks[query]:
                fallbacks[query] = (*fallbacks[query], city_names[0])
    ordered_priors = dict(sorted(priors.items(), key=lambda item: (-item[1], item[0])))
    return ClueBundle(
        tuple(clues), ordered_priors, tuple(queries), fallbacks, tuple(movable_lines))
