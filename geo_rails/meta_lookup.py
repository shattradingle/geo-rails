"""Offline Rainbolt-style meta lookup over the curated Plonkit/Geohints pack.

The JSON is a small factual reference, not a model.  A deterministic token
filter keeps the tool answer instant and reproducible, which matters when the
detective is mid-loop and needs to reject a country quickly.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_PATH = Path(__file__).with_name("data") / "plonkit_meta.json"
CATEGORIES = (
    "bollards", "utility_poles", "road_lines", "guardrails",
    "license_plates", "street_signs", "architecture_roofs",
)
CATEGORY_SYNONYMS = {
    "guardrail": "guardrails", "guard_rail": "guardrails",
    "crash_barrier": "guardrails", "barrier": "guardrails",
    "barriers": "guardrails", "railing": "guardrails",
    "pole": "utility_poles", "poles": "utility_poles",
    "utility_pole": "utility_poles", "telephone_pole": "utility_poles",
    "power_pole": "utility_poles", "electricity_pole": "utility_poles",
    "plate": "license_plates", "plates": "license_plates",
    "number_plate": "license_plates", "number_plates": "license_plates",
    "car_plates": "license_plates",
    "sign": "street_signs", "signs": "street_signs",
    "street_sign": "street_signs", "road_sign": "street_signs",
    "road_signs": "street_signs", "traffic_sign": "street_signs",
    "traffic_signs": "street_signs", "signage": "street_signs",
    "roof": "architecture_roofs", "roofs": "architecture_roofs",
    "architecture": "architecture_roofs", "building": "architecture_roofs",
    "buildings": "architecture_roofs", "residential_blocks": "architecture_roofs",
    "houses": "architecture_roofs", "facades": "architecture_roofs",
    "road_line": "road_lines", "road_markings": "road_lines",
    "markings": "road_lines", "lines": "road_lines", "road": "road_lines",
    "bollard": "bollards", "street_furniture": "bollards",
    "furniture": "bollards",
}
# cue_auto emits snake_case values; glued spellings would otherwise miss.
KEYWORD_SYNONYMS = {
    "wbeam": "w beam", "boxbeam": "box beam", "wirerope": "wire rope",
    "wire_rope": "wire rope", "w_beam": "w beam", "box_beam": "box beam",
}
COUNTRY_ALIASES = {
    "gb": ("gb", "uk", "united kingdom", "britain", "great britain"),
    "ie": ("ie", "irl", "ireland", "eire"),
    "us": ("us", "usa", "united states", "america"),
    "ca": ("ca", "canada"),
    "de": ("de", "germany", "deutschland"),
    "fr": ("fr", "france"),
    "es": ("es", "spain", "espana"),
    "it": ("it", "italy", "italia"),
    "nl": ("nl", "netherlands", "holland"),
    "be": ("be", "belgium", "belgie"),
    "pl": ("pl", "poland", "polska"),
    "lt": ("lt", "lithuania", "lietuva"),
    "lv": ("lv", "latvia", "latvija"),
    "ee": ("ee", "estonia", "eesti"),
    "fi": ("fi", "finland", "suomi"),
    "se": ("se", "sweden", "sverige"),
    "no": ("no", "norway", "norge"),
    "cz": ("cz", "czechia", "czech republic"),
    "hu": ("hu", "hungary", "magyarorszag"),
    "ro": ("ro", "romania"),
    "gr": ("gr", "greece", "hellas"),
    "tr": ("tr", "turkey", "turkiye"),
    "jp": ("jp", "japan", "nippon"),
    "au": ("au", "australia"),
    "br": ("br", "brazil", "brasil"),
}
MAX_LIMIT = 50


@dataclass(frozen=True)
class MetaEntry:
    country_code: str
    country_name: str
    category: str
    visual_cue: str
    distinguishes_from: tuple[str, ...]
    keywords: tuple[str, ...] = ()


def _require_text(row: dict[str, Any], key: str, where: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: {key} must be non-blank text")
    return value.strip()


def _string_tuple(row: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = row.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{where}: {key} must be a list of strings")
    return tuple(v.strip() for v in value if v.strip())


def _entry_from_row(row: Any, index: int) -> MetaEntry:
    where = f"entry {index}"
    if not isinstance(row, dict):
        raise TypeError(f"{where}: must be an object")
    country = row.get("country")
    if not isinstance(country, dict):
        raise TypeError(f"{where}: country must be an object")
    code = _require_text(country, "code", where).upper()
    name = _require_text(country, "name", where)
    category = _require_text(row, "category", where).lower()
    if category not in CATEGORIES:
        raise ValueError(f"{where}: unknown category {category!r}")
    distinguishes_from = _string_tuple(row, "distinguishes_from", where)
    if not distinguishes_from:
        raise ValueError(f"{where}: distinguishes_from must not be empty")
    return MetaEntry(
        code, name, category, _require_text(row, "visual_cue", where),
        distinguishes_from, _string_tuple(row, "keywords", where),
    )


def load_entries(path: str | Path | None = None) -> tuple[MetaEntry, ...]:
    """Boundary parse: JSON -> frozen typed entries, with schema checks."""
    target = Path(path) if path is not None else DATA_PATH
    return _load_cached(str(target))


@lru_cache(maxsize=4)
def _load_cached(path: str) -> tuple[MetaEntry, ...]:
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError("plonkit_meta.json must be an object")
    rows = payload.get("entries")
    if not isinstance(rows, list) or not rows:
        raise ValueError("plonkit_meta.json: entries must be a non-empty list")
    return tuple(_entry_from_row(row, index) for index, row in enumerate(rows))


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(t for t in re.split(r"[^a-z0-9]+", text.lower()) if t)


def _canonical_category(category: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", category.strip().lower()).strip("_")
    chosen = key if key in CATEGORIES else CATEGORY_SYNONYMS.get(key)
    if chosen is None:
        raise ValueError(f"unknown category {category!r}; use {CATEGORIES}")
    return chosen


def _normalise_keywords(keywords: str) -> str:
    lowered = keywords.lower()
    for glued, spaced in KEYWORD_SYNONYMS.items():
        lowered = re.sub(rf"(?<![a-z0-9]){re.escape(glued)}(?![a-z0-9])",
                         spaced, lowered)
    return lowered


def _aliases(code: str) -> tuple[str, ...]:
    return COUNTRY_ALIASES.get(code.lower(), (code.lower(),))


def _haystack(entry: MetaEntry) -> str:
    parts = [
        entry.country_code.lower(), entry.country_name.lower(), entry.category,
        entry.visual_cue.lower(), " ".join(entry.distinguishes_from).lower(),
        " ".join(entry.keywords).lower(), " ".join(_aliases(entry.country_code)),
    ]
    return " ".join(parts)


def _country_matches(entry: MetaEntry, token: str) -> bool:
    return token in _aliases(entry.country_code) or token == entry.country_code.lower()


def _entry_dict(entry: MetaEntry) -> dict[str, Any]:
    return {
        "country": {"code": entry.country_code, "name": entry.country_name},
        "category": entry.category,
        "visual_cue": entry.visual_cue,
        "distinguishes_from": list(entry.distinguishes_from),
        "keywords": list(entry.keywords),
    }


def lookup_meta(category: str | None = None, keywords: str = "",
                countries: list[str] | None = None,
                limit: int = 12) -> dict[str, Any]:
    """Filter the pack by category, keyword tokens and country names/codes."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be an integer 1..{MAX_LIMIT}")
    wanted = None
    if category is not None and category.strip():
        wanted = _canonical_category(category)
    terms = _tokens(_normalise_keywords(keywords))
    wanted_countries = tuple(
        country.strip().lower() for country in (countries or []) if country.strip()
    )
    entries = load_entries()
    matched: list[MetaEntry] = []
    for entry in entries:
        if wanted is not None and entry.category != wanted:
            continue
        if wanted_countries and not any(
            _country_matches(entry, token) for token in wanted_countries
        ):
            continue
        haystack = _haystack(entry)
        if terms and not all(term in haystack for term in terms):
            continue
        matched.append(entry)
        if len(matched) >= limit:
            break
    return {
        "ok": bool(matched),
        "count": len(matched),
        "entries": [_entry_dict(entry) for entry in matched],
        "categories": list(CATEGORIES),
    }
