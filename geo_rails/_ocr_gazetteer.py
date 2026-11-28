"""Deterministic gazetteer and OCR street-query repair helpers.

These tables are deliberately small and hand-curated: a false country prior is
worse than a missing one, so matching uses whole-token boundaries only.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

COUNTRY_ALIASES: dict[str, str] = {
    "UNITED KINGDOM": "GB", "GREAT BRITAIN": "GB", "UK": "GB", "ENGLAND": "GB",
    "SCOTLAND": "GB", "WALES": "GB", "NORTHERN IRELAND": "GB",
    "FRANCE": "FR", "GERMANY": "DE", "SPAIN": "ES", "ITALY": "IT",
    "LITHUANIA": "LT", "POLAND": "PL", "NETHERLANDS": "NL", "HOLLAND": "NL",
    "UNITED STATES": "US", "USA": "US", "CANADA": "CA", "JAPAN": "JP",
    "AUSTRALIA": "AU", "PORTUGAL": "PT", "GREECE": "GR", "SWITZERLAND": "CH",
    "AUSTRIA": "AT", "BELGIUM": "BE", "IRELAND": "IE", "SWEDEN": "SE",
    "NORWAY": "NO", "FINLAND": "FI", "DENMARK": "DK", "CZECHIA": "CZ",
    "CZECH REPUBLIC": "CZ", "ESTONIA": "EE", "LATVIA": "LV", "TURKEY": "TR",
    "BRAZIL": "BR", "MEXICO": "MX", "NEW ZEALAND": "NZ", "SOUTH AFRICA": "ZA",
    "INDIA": "IN", "CHINA": "CN", "SOUTH KOREA": "KR", "UKRAINE": "UA",
    "ROMANIA": "RO", "SLOVAKIA": "SK", "HUNGARY": "HU", "CROATIA": "HR",
}

CITY_ALIASES: dict[str, tuple[str, str]] = {
    "LONDON": ("GB", "LONDON"), "MANCHESTER": ("GB", "MANCHESTER"),
    "BIRMINGHAM": ("GB", "BIRMINGHAM"), "EDINBURGH": ("GB", "EDINBURGH"),
    "LIVERPOOL": ("GB", "LIVERPOOL"), "GLASGOW": ("GB", "GLASGOW"),
    "BRISTOL": ("GB", "BRISTOL"), "LEEDS": ("GB", "LEEDS"),
    "PARIS": ("FR", "PARIS"), "MARSEILLE": ("FR", "MARSEILLE"),
    "BERLIN": ("DE", "BERLIN"), "MUNICH": ("DE", "MUNICH"),
    "HAMBURG": ("DE", "HAMBURG"), "MADRID": ("ES", "MADRID"),
    "BARCELONA": ("ES", "BARCELONA"), "PALMA": ("ES", "PALMA"),
    "MALLORCA": ("ES", "MALLORCA"), "ROME": ("IT", "ROME"),
    "MILAN": ("IT", "MILAN"), "NAPLES": ("IT", "NAPLES"),
    "AMSTERDAM": ("NL", "AMSTERDAM"), "ROTTERDAM": ("NL", "ROTTERDAM"),
    "VILNIUS": ("LT", "VILNIUS"), "KAUNAS": ("LT", "KAUNAS"),
    "RIGA": ("LV", "RIGA"), "TALLINN": ("EE", "TALLINN"),
    "WARSAW": ("PL", "WARSAW"), "KRAKOW": ("PL", "KRAKOW"),
    "NEW YORK": ("US", "NEW YORK"), "LOS ANGELES": ("US", "LOS ANGELES"),
    "CHICAGO": ("US", "CHICAGO"), "TOKYO": ("JP", "TOKYO"),
    "DUBLIN": ("IE", "DUBLIN"), "LISBON": ("PT", "LISBON"),
    "PRAGUE": ("CZ", "PRAGUE"), "VIENNA": ("AT", "VIENNA"),
    "ZURICH": ("CH", "ZURICH"), "BRUSSELS": ("BE", "BRUSSELS"),
    "STOCKHOLM": ("SE", "STOCKHOLM"), "OSLO": ("NO", "OSLO"),
    "COPENHAGEN": ("DK", "COPENHAGEN"), "HELSINKI": ("FI", "HELSINKI"),
    "ATHENS": ("GR", "ATHENS"), "ISTANBUL": ("TR", "ISTANBUL"),
}

# RapidOCR's most repeatable postcode-tail substitutions, then generic rules.
_POSTCODE_TAIL_FIXES: dict[str, str] = {
    "EL": "E1", "EIL": "E1", "N1L": "N1", "W1L": "W1", "SW1L": "SW1",
    "SE1L": "SE1", "EC1L": "EC1", "WC1L": "WC1",
}
_TRAILING_CONFUSABLE = re.compile(r"^([A-Z]{1,2}\d{1,2})[ILO]$")
_SHORT_OUTWARD = re.compile(r"^([A-Z]{1,2})[ILO]$")


@dataclass(frozen=True)
class PlaceMatch:
    kind: str
    value: str
    iso2: str
    query: str


def _pattern(alias: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", re.I)


def _repair_token(token: str) -> str:
    upper = token.upper()
    if upper in _POSTCODE_TAIL_FIXES:
        return _POSTCODE_TAIL_FIXES[upper]
    match = _TRAILING_CONFUSABLE.fullmatch(upper)
    if match:
        return match.group(1)
    match = _SHORT_OUTWARD.fullmatch(upper)
    if match:
        return f"{match.group(1)}1"
    return token


def repair_postcode_tail(query: str) -> str:
    """Repair OCR confusions only in the tail, never mid-address."""
    tokens = query.split()
    if not tokens:
        return query
    if (len(tokens) >= 2 and re.fullmatch(r"[A-Z]{1,2}", tokens[-2].upper())
            and re.fullmatch(r"\d[ILO]", tokens[-1].upper())):
        return " ".join([*tokens[:-2], tokens[-2] + tokens[-1][0]])
    fixed = _repair_token(tokens[-1])
    if fixed == tokens[-1]:
        return query
    return " ".join([*tokens[:-1], fixed])


def street_query_variants(query: str, city_hint: str | None = None) -> tuple[str, ...]:
    """Primary repaired query plus progressively looser fallbacks."""
    repaired = repair_postcode_tail(query)
    variants = [repaired]
    tokens = repaired.split()
    if len(tokens) >= 3 and len(tokens[-1]) <= 2:
        stripped = " ".join(tokens[:-1])
        if stripped not in variants:
            variants.append(stripped)
    base = variants[-1] if len(variants) > 1 else repaired
    if city_hint:
        with_city = f"{base}, {city_hint.upper()}"
        if with_city not in variants:
            variants.append(with_city)
    return tuple(variants)


def repair_compact_lines(lines: Sequence[str], keywords: Sequence[str]) -> list[str]:
    """Insert the missing space RapidOCR drops around a known street word."""
    fixed: list[str] = []
    for line in lines:
        for keyword in keywords:
            at = line.lower().find(keyword.lower())
            end = at + len(keyword)
            glued = at >= 0 and (
                (at and line[at - 1].isalnum()) or (end < len(line) and line[end].isalnum())
            )
            if glued:
                line = f"{line[:at]} {line[at:end]} {line[end:]}"
                break
        line = re.sub(r"(?<=[A-Za-zÀ-ÿ]{2})(?=\d)|(?<=\d{3})(?=[A-Za-zÀ-ÿ])", " ", line)
        fixed.append(line)
    return fixed


def _match_aliases(text: str) -> list[PlaceMatch]:
    matches: list[PlaceMatch] = []
    seen: set[tuple[str, str]] = set()
    for alias, iso2 in COUNTRY_ALIASES.items():
        key = ("country", iso2)
        if key not in seen and _pattern(alias).search(text):
            seen.add(key)
            matches.append(PlaceMatch("country", iso2, iso2, iso2))
    for alias, (iso2, canonical) in CITY_ALIASES.items():
        key = ("city", canonical)
        if key not in seen and _pattern(alias).search(text):
            seen.add(key)
            matches.append(PlaceMatch("city", canonical, iso2, canonical))
    return matches


def match_places(text: str) -> tuple[PlaceMatch, ...]:
    return tuple(_match_aliases(text))


def resolve_city_hint(hint: str) -> PlaceMatch:
    upper = hint.strip().upper()
    known = CITY_ALIASES.get(upper)
    if known is not None:
        iso2, canonical = known
        return PlaceMatch("city", canonical, iso2, canonical)
    return PlaceMatch("city", upper, "", upper)


def resolve_country_hint(hint: str) -> str | None:
    upper = hint.strip().upper()
    if len(upper) == 2 and upper.isalpha():
        return upper
    return COUNTRY_ALIASES.get(upper)
