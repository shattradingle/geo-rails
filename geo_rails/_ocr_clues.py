"""Deterministic clue extraction from OCR text.

Everything here is pure: OCR text in, typed clues and country priors out. The
JSON tables are parsed once at this boundary, so the matching code never deals
with loose dicts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data/clues"


@dataclass(frozen=True)
class Clue:
    kind: str
    value: str
    country: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "value": self.value,
            "country": self.country,
            "detail": self.detail,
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


SCRIPT_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("Cyrillic", ((0x0400, 0x052F),)), ("Hangul", ((0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF))),
    ("Kana", ((0x3040, 0x30FF), (0x31F0, 0x31FF))), ("CJK", ((0x3400, 0x4DBF), (0x4E00, 0x9FFF))), ("Greek", ((0x0370, 0x03FF),)),
    ("Arabic", ((0x0600, 0x06FF), (0x0750, 0x077F))), ("Hebrew", ((0x0590, 0x05FF),)), ("Thai", ((0x0E00, 0x0E7F),)),
    ("Devanagari", ((0x0900, 0x097F),)), ("Georgian", ((0x10A0, 0x10FF),)), ("Armenian", ((0x0530, 0x058F),)),
)
SCRIPT_PRIORS: dict[str, tuple[tuple[str, float], ...]] = {
    "Cyrillic": (("RU", .35), ("KZ", .2), ("KG", .2), ("TJ", .2), ("UZ", .2), ("UA", .2)), "Hangul": (("KR", .8), ("KP", .3)),
    "Kana": (("JP", .8),), "CJK": (("CN", .45), ("TW", .3), ("JP", .25), ("HK", .2), ("KR", .1)), "Greek": (("GR", .7), ("CY", .3)),
    "Arabic": (("SA", .25), ("EG", .25), ("AE", .25), ("MA", .2), ("DZ", .2), ("TN", .2), ("JO", .15), ("IQ", .15)),
    "Hebrew": (("IL", .8),), "Thai": (("TH", .8),), "Devanagari": (("IN", .5), ("NP", .5)), "Georgian": (("GE", .8),), "Armenian": (("AM", .8),),
}

DIACRITIC_PRIORS: tuple[tuple[str, str, float], ...] = (
    ("PL", "ąćęłńóśźż", .55), ("DE", "ß", .7), ("DE", "äöü", .3), ("AT", "äöü", .15), ("CH", "äöü", .1), ("TR", "ğışİ", .7), ("TR", "çöü", .15),
    ("NO", "æøå", .55), ("DK", "æøå", .55), ("SE", "åäö", .45), ("CZ", "čřšžěůďťň", .6), ("SK", "ĺľô", .6), ("SK", "ä", .2),
    ("RO", "ăâîșț", .7), ("PT", "ãõ", .65), ("PT", "ç", .15), ("ES", "ñ¿¡", .7), ("FR", "éèêëœ", .45), ("FR", "àâçùûîï", .25),
)
TLD_RULES: tuple[tuple[str, str], ...] = (
    (".co.uk", "GB"), (".com.au", "AU"), (".co.nz", "NZ"), (".co.za", "ZA"), (".de", "DE"), (".fr", "FR"), (".jp", "JP"), (".pl", "PL"),
    (".nl", "NL"), (".tr", "TR"), (".kr", "KR"), (".cn", "CN"), (".il", "IL"), (".ru", "RU"), (".es", "ES"), (".it", "IT"), (".pt", "PT"),
    (".ca", "CA"), (".be", "BE"), (".ch", "CH"), (".at", "AT"), (".se", "SE"), (".no", "NO"), (".dk", "DK"), (".cz", "CZ"), (".sk", "SK"),
    (".ro", "RO"), (".gr", "GR"), (".ie", "IE"), (".in", "IN"), (".lk", "LK"), (".uz", "UZ"), (".kz", "KZ"), (".kg", "KG"), (".tj", "TJ"),
    (".uk", "GB"), (".us", "US"),
)
POSTCODE_RULES: tuple[tuple[re.Pattern[str], str | None, tuple[str, ...]], ...] = (
    (re.compile(r"[A-Z]{1,2}\d[A-Z\d]?[ \t]?\d[A-Z]{2}(?![A-Z0-9])"), "GB", ("GB",)),
    (re.compile(r"(?<![A-Z0-9])[A-Z]\d[A-Z][ \t]?\d[A-Z]\d(?![A-Z0-9])"), "CA", ("CA",)),
    (re.compile(r"(?<!\d)\d{4}[ \t]?[A-Z]{2}(?![A-Z0-9])(?![ \t]*\d)"), "NL", ("NL",)),
    (re.compile(r"(?<!\d)\d{3}-\d{4}(?!\d)"), "JP", ("JP",)),
    (re.compile(r"(?<!\d)\d{2}-\d{3}(?!\d)"), "PL", ("PL",)),
    (re.compile(r"(?<![A-Z0-9])\d{5}(?:-\d{4})?(?!\d)"), None, ("US", "DE", "FR")),
)
STREET_RULES: tuple[tuple[str, str], ...] = tuple(
    tuple(item.split("=", 1)) for item in (
        "Rue=FR|Avenue=FR|Boulevard=FR|Place=FR|Chemin=FR|Impasse=FR|Allée=FR|Quai=FR|Straße=DE|Strasse=DE|Gasse=DE|Weg=DE|Platz=DE|Allee=DE|Ring=DE|"
        "Ulica=PL|Aleja=PL|Plac=PL|Osiedle=PL|Rondo=PL|Via=IT|Viale=IT|Piazza=IT|Corso=IT|Largo=IT|Strada=IT|Calle=ES|Avenida=ES|Plaza=ES|Paseo=ES|Camino=ES|Travesía=ES|Ronda=ES|"
        "High St=GB|High Street=GB|Road=GB|Lane=GB|Street=GB|Crescent=GB|Parade=GB|Broadway=GB|Cadde=TR|Caddesi=TR|Sokak=TR|Sokagi=TR|Bulvar=TR|Meydan=TR|"
        "Straat=NL|Laan=NL|Plein=NL|Gracht=NL|Kade=NL|Rua=PT|Praça=PT|Travessa=PT|Estrada=PT|Ulice=CZ|Náměstí=CZ|Třída=CZ|Bulevardul=RO|Piața=RO|Calea=RO|"
        "Gatan=SE|Vägen=SE|Torget=SE|Gate=NO|Veien=NO|Plass=NO|Gade=DK|Vej=DK|Plads=DK|улица=RU|проспект=RU|переулок=RU|площадь=RU|шоссе=RU|οδός=GR|πλατεία=GR|"
        "شارع=SA|طريق=SA|רחוב=IL|דרך=IL|כיכר=IL|ถนน=TH|ซอย=TH|मार्ग=IN|सड़क=IN|ქუჩა=GE|փողոց=AM|通り=JP|丁目=JP|路=CN|街=CN|大道=CN|로=KR|길=KR"
    ).split("|")
)
MIN_TOTAL_DIGITS = {"cn": 10, "il": 9, "kg": 9, "kr": 9, "kz": 11, "lk": 10, "tj": 12, "tr": 10, "uz": 11}
PLATE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "tr": (re.compile(r"(?<!\d)(\d{2})[ \t]+[A-Z]{1,3}[ \t]+\d{2,5}(?![ \t]*[A-Z0-9])"),),
    "kz": (re.compile(r"(?<!\d)\d{3}[ \t]*[A-Z]{3}[ \t]*(\d{2})(?![A-Z0-9])"), re.compile(r"(?<![A-Z0-9])([A-Z])[ \t]+\d{3}[ \t]+[A-Z]{3}(?![A-Z0-9])")),
    "uz": (re.compile(r"(?<!\d)(\d{2})[ \t]*[A-Z][ \t]*\d{3}[ \t]*[A-Z]{2}(?![A-Z0-9])"), re.compile(r"(?<!\d)(\d{2})[ \t]*\d{3}[ \t]*[A-Z]{3}(?![A-Z0-9])")),
    "tj": (re.compile(r"(?<!\d)\d{4}[ \t]*[A-Z]{2}[ \t]*(\d{2})(?![A-Z0-9])"),),
    "kg": (re.compile(r"(?<!\d)(\d{2})[ \t]+\d{3}[ \t]+[A-Z]{2,3}(?![A-Z0-9])"),),
    "lk": (re.compile(r"(?<![A-Z0-9])([A-Z]{2})[ \t]+[A-Z]{2,3}[- \t]?\d{4}(?![A-Z0-9])"),),
}
DIGIT_RUN = re.compile(r"\d[\d \t().-]*\d")
PHONE = re.compile(r"\+?\d[\d \t().-]{6,}\d")
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
PLATE_TOKEN = re.compile(r"[A-Z0-9\u4e00-\u9fff\uac00-\ud7a3]+")

def _script_and_letter_clues(text: str) -> tuple[list[Clue], dict[str, float]]:
    clues: list[Clue] = []
    priors: dict[str, float] = {}
    for script, ranges in SCRIPT_RANGES:
        count = sum(1 for ch in text if any(lo <= ord(ch) <= hi for lo, hi in ranges))
        if count:
            clues.append(Clue("script", script, None, f"{count} chars"))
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
            found.extend(next((key for key in keys if token.startswith(key)), None) for token in tokens)
        for code in found:
            if code and code in pack.plates:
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


def _street_clues(lines: Sequence[str]) -> tuple[list[Clue], list[str], dict[str, float]]:
    clues: list[Clue] = []
    ranked: dict[str, float] = {}
    priors: dict[str, float] = {}
    for line in lines:
        hits = [(keyword, iso2) for keyword, iso2 in STREET_RULES if _keyword_pattern(keyword).search(line)]
        if not hits:
            continue
        query = _clean_query(line)
        if len(query) < 4:
            continue
        score = 1.0 + min(len(hits), 3) * 0.2
        if re.search(r"\d", query):
            score += 0.15
        ranked[query] = max(ranked.get(query, 0.0), score)
        for keyword, iso2 in hits[:3]:
            clues.append(Clue("street", keyword, iso2, query))
            if iso2:
                _bump(priors, iso2, 0.3)
    ordered = sorted(ranked.items(), key=lambda item: (-item[1], item[0]))
    return clues, [query for query, _ in ordered], priors


def _repair_compact_lines(lines: Sequence[str]) -> list[str]:
    fixed: list[str] = []
    for line in lines:
        for keyword, _ in STREET_RULES:
            at = line.lower().find(keyword.lower())
            end = at + len(keyword)
            glued = at >= 0 and ((at and line[at - 1].isalnum()) or (end < len(line) and line[end].isalnum()))
            if glued:
                line = f"{line[:at]} {line[at:end]} {line[end:]}"
                break
        line = re.sub(r"(?<=[A-Za-zÀ-ÿ]{2})(?=\d)|(?<=\d{3})(?=[A-Za-zÀ-ÿ])", " ", line)
        fixed.append(line)
    return fixed


def extract_clues(lines: Sequence[str], data: ClueData | None = None) -> ClueBundle:
    """Turn OCR lines into clues, ranked Nominatim queries and ISO2 priors."""
    tables = data or load_clue_data()
    lines = _repair_compact_lines(lines)
    text = "\n".join(lines)
    clues: list[Clue] = []
    priors: dict[str, float] = {}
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
    street, queries, street_priors = _street_clues(lines)
    clues.extend(street)
    for iso2, weight in street_priors.items():
        _bump(priors, iso2, weight)
    ordered_priors = dict(sorted(priors.items(), key=lambda item: (-item[1], item[0])))
    return ClueBundle(tuple(clues), ordered_priors, tuple(queries))
