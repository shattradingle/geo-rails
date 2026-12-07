"""Extract and auto-geocode geographic leads from Wikimedia Commons / Wikipedia web hits."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote

from . import _country_geo
from ._detective_tools_base import ToolContext, ToolError, upsert_candidate

_FILE_TITLE = re.compile(r"^File:(.+?)\.(?:jpe?g|png|webp|gif|svg|tif+)$", re.I)
_COMMONS_URL = re.compile(r"/wiki/File:([^?#]+)\.(?:jpe?g|png|webp|gif|svg|tif+)$", re.I)
_WIKI_TITLE = re.compile(r"^(.+?)\s+[-\u2013\u2014]\s+Wikipedia\b", re.I)
_PAREN_YEAR = re.compile(r"\s*\((?:[^)]*\d{4}[^)]*|\d{2,5})\)\s*$")
_TRAILING_DATE = re.compile(r"(?:\s+\d{4}(?:[-_]\d{2}){1,2}|\s+\(\d+\))$")
_NON_PLACE_WORDS = re.compile(
    r"\b(?:logo|coat of arms|flag|map|locator|emblem|icon|diagram|seal|portrait|"
    r"docking|smartphone|iphone|pinephone|screenshot|wallpaper|avatar)\b",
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


_COORDS_TAG = re.compile(r"\[coords:\s*(-?\d+\.\d+),(-?\d+\.\d+)\]")


def extract_wiki_coords(hits: Any, limit: int = 2) -> list[dict[str, Any]]:
    """Extract exact geotagged coordinates returned by Wikimedia Commons / Wikipedia."""
    if not isinstance(hits, list):
        return []
    found: list[dict[str, Any]] = []
    seen: set[tuple[float, float]] = set()
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        m = _COORDS_TAG.search(str(hit.get("snippet") or ""))
        if not m:
            continue
        lat, lon = float(m.group(1)), float(m.group(2))
        key = (round(lat, 5), round(lon, 5))
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or key in seen:
            continue
        seen.add(key)
        title = str(hit.get("title") or "Wikimedia geotag").strip()
        if _NON_PLACE_WORDS.search(title):
            continue
        if not title.startswith("File:") and "," not in title and len(title.split()) < 2:
            # Skip broad single-word country/island entity articles like "Sardinia".
            continue
        found.append({"title": title, "lat": lat, "lon": lon})
        if len(found) >= limit:
            break
    return found


def _coords_conflict(lat: float, lon: float, ctx: ToolContext) -> bool:
    pref = getattr(ctx, "preferred_countries", frozenset())
    elim = getattr(ctx, "eliminated_countries", frozenset())
    if not pref and not elim:
        return False
    codes = _country_geo.iso2_set(_country_geo.countries_at(lat, lon))
    if not codes:
        return False
    if elim and codes <= elim:
        return True
    return bool(pref and not (codes & pref))


def coords_conflict(lat: float, lon: float, ctx: ToolContext) -> bool:
    return _coords_conflict(lat, lon, ctx)


def nominatim_hit_conflicts(
    lat: float, lon: float, country_code: str, ctx: ToolContext,
) -> bool:
    """True when a Nominatim hit falls in an eliminated or non-preferred country."""
    pref = getattr(ctx, "preferred_countries", frozenset())
    elim = getattr(ctx, "eliminated_countries", frozenset())
    cc = str(country_code or "").lower()
    if (cc and cc in elim) or (cc and pref and cc not in pref):
        return True
    return _coords_conflict(lat, lon, ctx)


def create_street_candidate(ctx: ToolContext, lat: float, lon: float) -> tuple[str, bool]:
    """Create h* for aligned street probes, or low-weight p* when conflicting with Turn-0 country."""
    from ._detective_tools_base import next_id, upsert_candidate

    conflict = _coords_conflict(lat, lon, ctx)
    prefix = "p" if conflict else "h"
    cid = upsert_candidate(
        ctx.board, f"street {lat:.5f},{lon:.5f}", lat, lon,
        "street views fetched (country conflict)" if conflict else "street views fetched",
        next_id(ctx.board, prefix),
    )
    if conflict and cid in ctx.board.candidates:
        ctx.board.candidates[cid].probability_share = min(ctx.board.candidates[cid].probability_share, 0.05)
    return cid, conflict


def _site_non_wiki(source_query: str) -> bool:
    for m in re.finditer(r"\bsite:([^\s]+)", source_query, re.I):
        host = m.group(1).lower()
        if "wikipedia.org" not in host and "wikimedia.org" not in host:
            return True
    return False


def auto_nominatim_leads(
    leads: list[str], ctx: ToolContext, nominatim_fn: Any, max_queries: int = 2,
    hits: Any = None, source_query: str = "",
) -> list[dict[str, Any]]:
    """Register aligned geotagged Wikimedia hits directly, then Nominatim-geocode leads."""
    resolved: list[dict[str, Any]] = []
    for geo in extract_wiki_coords(hits, limit=max_queries):
        if _coords_conflict(geo["lat"], geo["lon"], ctx):
            continue
        cid = upsert_candidate(
            ctx.board, geo["title"], geo["lat"], geo["lon"],
            f"wikimedia geotag: {geo['title']}",
        )
        resolved.append({
            "query": geo["title"], "candidate_id": cid,
            "lat": geo["lat"], "lon": geo["lon"],
            "display_name": geo["title"], "source": "wikimedia_coords",
        })
    if _site_non_wiki(source_query):
        return resolved
    pref = getattr(ctx, "preferred_countries", frozenset())
    elim = getattr(ctx, "eliminated_countries", frozenset())
    codes = ",".join(sorted(pref)) if pref else ""
    prioritized = [lead for lead in leads if "," in lead] or leads[:1]
    for lead in prioritized[:max_queries]:
        try:
            nom_hits = nominatim_fn(lead, codes, 2, min(ctx.timeout, 10.0))
        except ToolError:
            continue
        for hit in nom_hits[:1]:
            cc = str(getattr(hit, "country_code", "") or "").lower()
            if (cc and cc in elim) or (cc and pref and cc not in pref):
                continue
            if _coords_conflict(hit.lat, hit.lon, ctx):
                continue
            cid = upsert_candidate(
                ctx.board, hit.display_name, hit.lat, hit.lon,
                f"web_search place lead: {lead}",
            )
            resolved.append({
                "query": lead, "candidate_id": cid,
                "lat": hit.lat, "lon": hit.lon,
                "display_name": hit.display_name, "country": cc,
            })
    return resolved


def annotate_nominatim_conflicts(
    candidates: list[dict[str, Any]], ctx: ToolContext,
) -> str | None:
    """Flag and downweight Nominatim pins that conflict with Turn-0 country priors."""
    pref = getattr(ctx, "preferred_countries", frozenset())
    elim = getattr(ctx, "eliminated_countries", frozenset())
    if not pref and not elim:
        return None
    conflicts: list[str] = []
    for row in candidates:
        cc = str(row.get("country") or "").lower()
        cid = str(row.get("candidate_id") or "")
        if not cc or cid not in ctx.board.candidates:
            continue
        if cc in elim:
            row["country_conflict"] = "eliminated"
            ctx.board.candidates[cid].probability_share = min(ctx.board.candidates[cid].probability_share, 0.05)
            ctx.board.record_evidence(cid, "agent", 0.0, f"country_conflict:{cc}", f"country_conflict: {cc}")
            conflicts.append(f"{cid}({cc}:eliminated)")
        elif pref and cc not in pref:
            row["country_conflict"] = "meta_mismatch"
            ctx.board.candidates[cid].probability_share = min(ctx.board.candidates[cid].probability_share, 0.12)
            ctx.board.record_evidence(cid, "agent", 0.0, f"country_conflict:{cc}", f"country_conflict: {cc}")
            conflicts.append(f"{cid}({cc}!=meta:{','.join(sorted(pref))})")
    if not conflicts:
        return None
    return (
        f"Country warning on {', '.join(conflicts)}; "
        "verify with street+match before excluding Turn-0 region."
    )
