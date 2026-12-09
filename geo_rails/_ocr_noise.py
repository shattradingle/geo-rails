"""OCR texture-noise filtering and movable-livery demotion.

Water glare, foliage and ripple texture make OCR emit punctuation and symbol
bursts that look like text but carry no place evidence, and a foreign lorry's
livery reads exactly like a place name.  Both are demoted here, before clue
extraction ever sees them.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

# Shorter than this a fragment is texture, unless it is a house number or road code.
MIN_WORD_CHARS = 3
MAX_HOUSE_NUMBER_CHARS = 6
MIN_SCRIPT_CHARS = 2
# A short, digit-free, lowercase shard is a decoder artefact when its neighbours
# are texture: real signs are upper case, numbered, or longer words.
MAX_WEAK_ALNUM = 5
NEIGHBOUR_WINDOW = 3
MIN_NEIGHBOURS = 2
NOISE_BURST_FRACTION = 0.6

# Ligature and path glyphs never appear on printed street evidence, only in
# decoder noise recovering from foliage and glare texture.
_GLITCH_GLYPHS = frozenset("\\") | frozenset("ﬀﬁﬂﬃﬄ")

# Digit-first codes need two digits; "2N" is a glare shard, not a route.
_ROAD_CODE = re.compile(r"^[A-Z]{1,4}-?\d{1,4}$|^\d{2,4}-?[A-Z]{1,4}$")
# A house number carrying a unit letter ("12a", "4b") is real dwelling evidence and
# must never be read as the digit/letter mirror noise of a decoder.
_HOUSE_UNIT = re.compile(r"^\d{1,3}[A-Za-z]$|^\d{1,3}-[A-Za-z]$")
_POSTCODE = re.compile(r"[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}")
_LIVERY_MARKERS = (
    "groothandel", "spedition", "logistik", "logistics", "transport", "freight",
    "trucking", "kurier", "verhuur", "cargo", "delivery",
)
# A public operator names its city: "Transport for London" is fixed infrastructure,
# not a lorry's home livery, so a civic phrase vetoes the marker match.
_CIVIC_MARKERS = (
    "transport for", "public transport", "city of", "council", "authority",
    "metro", "transit", "railway", "tram", "omnibus", "police", "fire brigade",
    "ambulance", "royal mail", "post office", "airport", "station",
)
_LIVERY_COMPANY = re.compile(
    r"\b(?:gmbh|ltd|llc|inc|sarl|srl|spa|b\.v\.|n\.v\.)\b"
    r"|[a-z0-9-]+\.(?:nl|de|com|eu|pl|cz|ru|lt|lv|ee|fr|be|at|ch|uk)",
    re.IGNORECASE,
)


def script_prior_allowed(script_char_count: int) -> bool:
    """One glyph is glare misread as a script, not a country."""
    return script_char_count >= MIN_SCRIPT_CHARS


def _is_script_char(char: str) -> bool:
    """True for real non-Latin scripts, false for accented Latin letters.

    ``é`` decomposes to an ASCII ``e`` plus a combining mark, so it is Latin text
    and must not exempt a punctuation burst; ``渋`` does not, so it is a script.
    """
    if not (char.isalnum() and ord(char) > 127):
        return False
    return not any(part.isascii() and part.isalnum() for part in unicodedata.normalize("NFKD", char))


def has_script(text: str) -> bool:
    """Whether the line carries a real non-Latin script glyph."""
    return any(_is_script_char(char) for char in text)


def _symbols(text: str) -> int:
    return sum(1 for char in text if not char.isalnum() and not char.isspace())


def _has_garbage_token(text: str) -> bool:
    """A token of two or more symbols carrying under two glyphs is decoder noise."""
    for token in text.split():
        if _symbols(token) >= 2 and sum(1 for char in token if char.isalnum()) <= 1:
            return True
    return False


def _is_short_mixed(stripped: str) -> bool:
    """A shard of at most four glyphs mixing digits and letters is mirror noise."""
    letters = sum(1 for char in stripped if char.isalpha())
    return len(stripped) <= 4 and 0 < letters <= 3 and any(char.isdigit() for char in stripped)


def _burst_reason(text: str, alnum: int, symbols: int) -> str | None:
    """Punctuation floods: glitch glyphs, symbol-dominant rows, mirror shards."""
    if _GLITCH_GLYPHS.intersection(text):
        return "garbled glyph burst"
    if symbols >= alnum:
        return "symbol-dominant fragment"
    if _has_garbage_token(text):
        return "garbled token burst"
    return None


def _shard_reason(text: str, alnum: int) -> str | None:
    """Short shards: repeats, digit/letter mirrors, 1-2 char fragments."""
    stripped = text.replace(" ", "")
    if len(stripped) >= 4 and len(set(stripped)) == 1:
        return "single glyph repeated"
    if has_script(text):
        return None
    if _is_short_mixed(stripped):
        return "garbled digit/letter shard"
    if alnum < MIN_WORD_CHARS and len(text.split()) <= 2:
        return "1-2 char fragment"
    return None


def _noise_reason(text: str) -> str | None:
    """Classify a stripped OCR line; ``None`` means it carries usable text."""
    alnum = sum(1 for char in text if char.isalnum())
    if alnum == 0:
        return "symbol-only fragment"
    if _ROAD_CODE.match(text) or _POSTCODE.search(text) or _HOUSE_UNIT.match(text):
        return None
    if text.isdigit():
        return "long digit burst" if len(text) > MAX_HOUSE_NUMBER_CHARS else None
    return _burst_reason(text, alnum, _symbols(text)) or _shard_reason(text, alnum)


def _is_weak(text: str) -> bool:
    """Short lowercase word shard: kept only when it is not inside a noise burst."""
    if any(char.isdigit() for char in text) or has_script(text):
        return False
    letters = [char for char in text if char.isalpha()]
    if not letters or all(char.isupper() for char in letters):
        return False
    return len(letters) <= MAX_WEAK_ALNUM


def _surrounded_by_noise(reasons: Sequence[str | None], index: int) -> bool:
    """Whether most rows around ``index`` are texture; the window shrinks at the edges."""
    start = max(0, index - NEIGHBOUR_WINDOW)
    end = min(len(reasons), index + NEIGHBOUR_WINDOW + 1)
    neighbours = [reasons[i] for i in range(start, end) if i != index]
    if len(neighbours) < MIN_NEIGHBOURS:
        return False
    noisy = sum(1 for reason in neighbours if reason is not None)
    return noisy / len(neighbours) >= NOISE_BURST_FRACTION


def filter_ocr_lines(lines: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split OCR rows into usable text and texture noise, preserving order.

    Two passes: rows that are unambiguously texture are dropped outright, then a
    short lowercase shard is dropped only when the rows around it are texture too.
    Glare photos produce hundreds of such shards, and one of them carrying an
    accent or a bracket is enough to invent a country prior.
    """
    if isinstance(lines, str):
        raise TypeError("lines must be a sequence of strings, not one string")
    for line in lines:
        if not isinstance(line, str):
            raise TypeError(f"OCR line is not text: {line!r}")
    texts = [" ".join(line.split()) for line in lines]
    reasons = [_noise_reason(text) for text in texts]
    clean: list[str] = []
    noise: list[str] = []
    for index, line in enumerate(lines):
        reason = reasons[index] or (
            "weak shard in a noise burst"
            if _is_weak(texts[index]) and _surrounded_by_noise(reasons, index)
            else None
        )
        (noise if reason else clean).append(line)
    return clean, noise


def _is_livery_marker(text: str) -> bool:
    """A freight/livery word, unless the line names a civic operator instead."""
    lowered = text.casefold()
    if any(civic in lowered for civic in _CIVIC_MARKERS):
        return False
    return any(marker in lowered for marker in _LIVERY_MARKERS)


def split_movable_livery(lines: Sequence[str]) -> tuple[list[str], list[str]]:
    """Separate truck/shipping livery text from fixed-place text.

    A lorry parked abroad carries its home country's company, URL and city names,
    so those must never outvote fixed street and architecture evidence.  Livery
    text arrives as a group, so a marker line drags its company/URL neighbours.
    """
    if isinstance(lines, str):
        raise TypeError("lines must be a sequence of strings, not one string")
    for line in lines:
        if not isinstance(line, str):
            raise TypeError(f"OCR line is not text: {line!r}")
    movable: set[int] = {i for i, line in enumerate(lines) if _is_livery_marker(line)}
    if not movable:
        return list(lines), []
    for index in tuple(movable):
        for neighbour in (index - 1, index + 1):
            if 0 <= neighbour < len(lines) and _LIVERY_COMPANY.search(lines[neighbour]):
                movable.add(neighbour)
    clean = [line for i, line in enumerate(lines) if i not in movable]
    dropped = [line for i, line in enumerate(lines) if i in movable]
    return clean, dropped
