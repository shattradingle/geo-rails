"""meta_lookup tool: OSM/Wikidata tag lookups that turn a guess into a country."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import meta_lookup
from ._detective_tools_base import ToolContext, ToolResult, _integer


@dataclass(frozen=True)
class MetaLookupArgs:
    category: str | None
    keywords: str
    countries: tuple[str, ...]
    limit: int


def parse_meta_lookup(raw: dict[str, Any]) -> MetaLookupArgs:
    category = raw.get("category")
    if category is not None and not isinstance(category, str):
        raise TypeError("category must be text or null")
    keywords = raw.get("keywords", "")
    if not isinstance(keywords, str):
        raise TypeError("keywords must be text")
    raw_countries = raw.get("countries", [])
    if not isinstance(raw_countries, list) or not all(
        isinstance(item, str) for item in raw_countries
    ):
        raise ValueError("countries must be a list of strings")
    cat = category.strip() if category and category.strip() else None
    return MetaLookupArgs(cat, keywords.strip(), tuple(raw_countries),
                          _integer(raw, "limit", lo=1, hi=50, default=12))


def run_meta_lookup(raw: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    args = parse_meta_lookup(raw)
    try:
        payload = meta_lookup.lookup_meta(
            category=args.category, keywords=args.keywords,
            countries=list(args.countries), limit=args.limit)
    except ValueError:
        # An unmapped category is not a dead end: retry the keywords as free text.
        payload = meta_lookup.lookup_meta(
            category=None, keywords=args.keywords or (args.category or ""),
            countries=list(args.countries), limit=args.limit)
        if args.category:
            payload = dict(payload)
            cats = ", ".join(str(c) for c in payload.get("categories") or ())
            payload["invalid_category"] = args.category
            payload["hint"] = (
                f"Unknown meta_lookup category {args.category!r}; retried as free text. "
                f"Valid categories: {cats}."
            )
    return ToolResult("meta_lookup", bool(payload.get("ok")), payload)
