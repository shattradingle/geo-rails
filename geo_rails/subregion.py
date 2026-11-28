"""Parse sub-regional signature blocks without coupling to model inference.

The London borough fixture is the only hand-curated sub-regional block today, but
keeping the parser generic makes state/borough packs cheap to add later.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubRegion:
    """Borough/state-scale signature block below the country/city level."""

    name: str
    country: str
    parent: str
    signatures: tuple[str, ...]


def parse_subregions(
    raw: object, error: type[ValueError] = ValueError
) -> dict[str, SubRegion]:
    """Parse London borough signatures; absent detail is allowed, malformed is not."""
    if not isinstance(raw, dict):
        return {}
    block = raw.get("borough_signatures")
    if block is None:
        return {}
    if not isinstance(block, dict) or not block:
        raise error("borough_signatures must be a non-empty object")
    subregions: dict[str, SubRegion] = {}
    for name, text in block.items():
        if not isinstance(name, str) or not name.strip():
            raise error("borough name is empty")
        if not isinstance(text, str) or not text.strip():
            raise error(f"borough {name!r} has no signature text")
        parts = tuple(part.strip() for part in text.split(",") if part.strip())
        if not parts:
            raise error(f"borough {name!r} has no signature text")
        clean = name.strip()
        subregions[clean] = SubRegion(clean, "United Kingdom", "London", parts)
    return subregions
