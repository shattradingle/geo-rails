"""Extract and auto-geocode geographic leads from Wikimedia Commons / Wikipedia web hits."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote

from ._detective_tools_base import ToolContext, ToolError, upsert_candidate

_FILE_TITLE = re.compile(r"^File:(.+?)\.(?:jpe?g|png|webp|gif|svg|tif+)$", re.I)
_COMMONS_URL = re.compile(r"/wiki/File:([^?#]+)\.(?:jpe?g|png|webp|gif|svg|tif+)$", re.I)
_WIKI_TITLE = re.compile(r"^(.+?)\s+[-\u2013\u2014]\s+Wikipedia\b", re.I)
_PAREN_YEAR = re.compile(r"\s*\((?:[^)]*\d{4}[^)]*|\d{2,5})\)\s*$")
_TRAILING_DATE = re.compile(r"(?:\s+\d{4}(?:[-_]\d{2}){1,2}|\s+\(\d+\))$")
_NON_PLACE_WORDS = re.compile(
    r"\b(?:logo|coat of arms|flag|map|locator|emblem|icon|diagram|seal|portrait)\b",
    re.I,
)


def _clean_lead(raw: str) -> str | None:
    text = " ".join(unquote(raw).replace("_", " ").split())
    text = _PAREN_YEAR.sub("", text)
    text = _TRAILING_DATE.sub("", text).strip(" ,.-")
    if len(text) < 4 or len(text) > 90 or _NON_PLACE_WORDS.search(text):
        return None
    if not any(ch.isalpha() for ch in text):
        return None
    return text


def _hit_raw_place(hit: Any) -> str | None:
    if not isinstance(hit, dict):
        return None
    title = str(hit.get("title") or "").strip()
    url = str(hit.get("url") or "").strip()
    if match := _FILE_TITLE.match(title):
        return match.group(1)
    if match := _COMMONS_URL.search(url):
        return match.group(1)
    if (match := _WIKI_TITLE.match(title)) and "," in match.group(1):
        return match.group(1)
    return None


def extract_wiki_place_leads(hits: Any, limit: int = 3) -> list[str]:
    """Pull geographic place strings from Wikimedia File: / Wikipedia search hits."""
    if not isinstance(hits, list):
        return []
    leads: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        raw_place = _hit_raw_place(hit)
        clean = _clean_lead(raw_place) if raw_place else None
        if clean is None or clean.casefold() in seen:
            continue
        seen.add(clean.casefold())
        leads.append(clean)
        if len(leads) >= limit:
            break
    return leads


def auto_nominatim_leads(
    leads: list[str], ctx: ToolContext, nominatim_fn: Any, max_queries: int = 2,
) -> list[dict[str, Any]]:
    """Resolve clear comma-separated Wikimedia place leads onto the board automatically."""
    resolved: list[dict[str, Any]] = []
    prioritized = [lead for lead in leads if "," in lead] or leads[:1]
    for lead in prioritized[:max_queries]:
        try:
            hits = nominatim_fn(lead, "", 2, min(ctx.timeout, 10.0))
        except ToolError:
            continue
        for hit in hits[:1]:
            cid = upsert_candidate(
                ctx.board, hit.display_name, hit.lat, hit.lon,
                f"web_search place lead: {lead}",
            )
            resolved.append({
                "query": lead, "candidate_id": cid,
                "lat": hit.lat, "lon": hit.lon,
                "display_name": hit.display_name, "country": hit.country_code,
            })
    return resolved
