"""Fallback geocoding helpers for multi-clause Nominatim queries and Photon."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

import requests

from . import ocr_anchor

if TYPE_CHECKING:
    from ._detective_tools_lookup import NominatimHit

PHOTON_URL = "https://photon.komoot.io/api/"
_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_NON_LATIN_RE = re.compile(r"[^\u0000-\u024F\s\d\W]", re.UNICODE)
_GENERIC_WORDS = frozenset({
    "archaeological", "area", "ave", "avenida", "avenue", "bike", "blvd", "boulevard",
    "bridge", "building", "bureau", "center", "centre", "church", "city", "county",
    "department", "dist", "district", "drive", "equipment", "estrada", "fitness",
    "formal", "garden", "government", "highway", "hotel", "house", "hsr", "lane",
    "manor", "metro", "motel", "mountain", "municipal", "museum", "national", "north",
    "office", "old", "overlook", "park", "place", "plaza", "prov", "province", "rail",
    "railway", "region", "restaurant", "river", "road", "route", "rue", "share", "site",
    "south", "square", "state", "station", "str", "strasse", "street", "temple", "the",
    "town", "train", "transportation", "tunnel", "university", "via", "viewpoint", "west",
})


def relax_nominatim_queries(query: str) -> list[str]:
    """Drop noisy middle clauses from >=3-part comma queries; never drop the city in 2-part queries."""
    parts = [p.strip() for p in query.split(",") if p.strip()]
    if len(parts) < 3:
        return []
    candidates: list[str] = []
    if len(parts) >= 4:
        candidates.append(f"{parts[0]}, {parts[-2]}, {parts[-1]}")
    candidates.append(f"{parts[0]}, {parts[-1]}")
    seen: set[str] = {query.strip()}
    out: list[str] = []
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
    return out


def _ascii_tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return _TOKEN_RE.findall(norm)


def _distinctive_tokens(text: str) -> list[str]:
    return [tok for tok in _ascii_tokens(text) if tok not in _GENERIC_WORDS and not tok.isdigit()]


def _has_non_latin(text: str) -> bool:
    return bool(_NON_LATIN_RE.search(text))


def _tokens_match(query_tokens: list[str], hit_tokens: set[str]) -> bool:
    for qt in query_tokens:
        if qt in hit_tokens:
            return True
        if len(qt) >= 5:
            for ht in hit_tokens:
                if len(ht) >= 5 and SequenceMatcher(None, qt, ht).ratio() >= 0.80:
                    return True
    return False


def _format_photon_display(props: dict[str, Any]) -> str:
    parts = [
        str(props[k]).strip()
        for k in ("name", "street", "city", "state", "country")
        if isinstance(props.get(k), str) and str(props[k]).strip()
    ]
    return ", ".join(dict.fromkeys(parts))


def _photon_feature_accepted(query: str, codes: str, props: dict[str, Any]) -> bool:
    allowed = {c.strip().lower() for c in codes.split(",") if c.strip()} if codes else set()
    cc = str(props.get("countrycode") or "").strip().lower()
    if allowed and (not cc or cc not in allowed):
        return False
    first_clause = query.split(",")[0].strip()
    q_distinct = _distinctive_tokens(first_clause) or _distinctive_tokens(query)
    if not q_distinct:
        return False
    hit_text = " ".join(str(props.get(k) or "") for k in ("name", "street", "district", "city", "county", "state"))
    if _tokens_match(q_distinct, set(_ascii_tokens(hit_text))):
        return True
    # Allow cross-script OSM matches (e.g. English query -> local CJK/Cyrillic name)
    # only when countrycodes was explicitly constrained and matched.
    name = str(props.get("name") or "")
    return bool(allowed and cc in allowed and not _has_non_latin(query) and _has_non_latin(name))


def _parse_photon_feature(
    feat: Any, query: str, codes: str,
) -> NominatimHit | None:
    from ._detective_tools_lookup import NominatimHit

    if not isinstance(feat, dict):
        return None
    geom, props = feat.get("geometry"), feat.get("properties")
    coords = geom.get("coordinates") if isinstance(geom, dict) else None
    if not isinstance(props, dict) or not isinstance(coords, list) or len(coords) < 2:
        return None
    lon, lat = coords[0], coords[1]
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    display = _format_photon_display(props)
    if not display or not _photon_feature_accepted(query, codes, props):
        return None
    cc = str(props.get("countrycode") or "").strip().lower()
    return NominatimHit(float(lat), float(lon), display, cc)


def photon_search(
    query: str, codes: str, limit: int, timeout: float,
) -> list[NominatimHit]:
    """Query Komoot Photon with strict country + distinctive-token verification."""
    try:
        resp = requests.get(
            PHOTON_URL,
            params={"q": query, "limit": max(limit, 5)},
            headers={"User-Agent": ocr_anchor.USER_AGENT},
            timeout=min(timeout, 8.0),
        )
    except requests.RequestException:
        return []
    if resp.status_code != 200:
        return []
    try:
        data = resp.json()
    except ValueError:
        return []
    features = data.get("features") if isinstance(data, dict) else None
    if not isinstance(features, list):
        return []
    hits: list[NominatimHit] = []
    for feat in features:
        if (hit := _parse_photon_feature(feat, query, codes)) is not None:
            hits.append(hit)
            if len(hits) >= limit:
                break
    return hits


def resolve_with_fallbacks(
    query: str,
    codes: str,
    limit: int,
    timeout: float,
    nominatim_fn: Callable[[str, str, int, float], list[NominatimHit]],
) -> tuple[list[NominatimHit], str, str]:
    """Run primary Nominatim, then middle-clause relaxation, then verified Photon."""
    hits = nominatim_fn(query, codes, limit, timeout)
    if hits:
        return hits, "nominatim", query
    for relaxed in relax_nominatim_queries(query):
        try:
            hits = nominatim_fn(relaxed, codes, limit, timeout)
        except Exception:  # noqa: BLE001
            hits = []
        if hits:
            return hits, "nominatim_relaxed", relaxed
    hits = photon_search(query, codes, limit, timeout)
    if hits:
        return hits, "photon", query
    return [], "nominatim", query
