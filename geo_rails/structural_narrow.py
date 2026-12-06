"""Zero-photo structural narrowing: Historic England NHLE, OSM courtyards, furniture refs."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import requests

from ._offstreet_safe import GEO_HEADERS, safe_float, safe_get, validate_geo
from .geo_math import distance_m
from .overpass import MIRRORS as OVERPASS_MIRRORS

NHLE_QUERY_URL = (
    "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/"
    "National_Heritage_List_for_England_NHLE_v02_VIEW/FeatureServer/0/query"
)
HTTP_HEADERS = GEO_HEADERS
TIMEOUT = 18.0
_SCRIPT_STYLE_RE = re.compile(
    r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>", re.IGNORECASE | re.DOTALL
)
_TAG_RE = re.compile(r"<[^>]+>")
_COURTYARD_NAME_RE = re.compile(
    r"\b(court|courtyard|mews|yard|passage|alley|alleyway|close|lane|square|arcade|gardens)\b",
    re.IGNORECASE,
)


def _geometry_centroid(geom: Any) -> tuple[float, float] | None:
    if not isinstance(geom, dict):
        return None
    pts = geom.get("points")
    if isinstance(pts, list) and pts:
        valid: list[tuple[float, float]] = []
        for p in pts:
            if isinstance(p, list) and len(p) >= 2:
                plon, plat = safe_float(p[0]), safe_float(p[1])
                if plat is not None and plon is not None and -90.0 <= plat <= 90.0 and -180.0 <= plon <= 180.0:
                    valid.append((plat, plon))
        if valid:
            return sum(p[0] for p in valid) / len(valid), sum(p[1] for p in valid) / len(valid)
    plat, plon = safe_float(geom.get("y")), safe_float(geom.get("x"))
    if plat is not None and plon is not None and -90.0 <= plat <= 90.0 and -180.0 <= plon <= 180.0:
        return plat, plon
    return None


def _fetch_nhle_description(http: Any, list_entry: Any, url: str) -> str:
    urls: list[str] = []
    if (isinstance(list_entry, int) and not isinstance(list_entry, bool)) or (
        isinstance(list_entry, str) and list_entry.isdigit()
    ):
        urls.append(f"https://britishlistedbuildings.co.uk/10{list_entry}")
    if isinstance(url, str) and url.strip():
        urls.append(url.strip())
    for target in urls:
        try:
            resp, _ = safe_get(
                http, target, headers=HTTP_HEADERS, timeout=TIMEOUT,
                allowed_hosts=("historicengland.org.uk", "britishlistedbuildings.co.uk"),
            )
        except (requests.RequestException, RuntimeError, OSError, ValueError):
            continue
        cleaned = _SCRIPT_STYLE_RE.sub(" ", resp.text)
        text = " ".join(_TAG_RE.sub(" ", cleaned).split())
        if text and "just a moment" not in text[:120].lower():
            return text[:6000]
    return ""


def _score_keywords(text: str, keywords: Sequence[str]) -> tuple[int, list[str]]:
    low = text.lower()
    matched = [kw for kw in keywords if kw.strip() and kw.strip().lower() in low]
    return len(matched), matched


def _enrich_nhle_descriptions(
    http: Any, rows: list[dict[str, Any]], keywords: Sequence[str], max_fetches: int
) -> None:
    for row in rows[: max(0, max_fetches)]:
        desc = _fetch_nhle_description(http, row["list_entry"], str(row["url"]))
        if not desc:
            continue
        hits, matched = _score_keywords(f"{row['name']} {desc}", keywords)
        row["keyword_hits"], row["matched_keywords"] = hits, matched
        anchor = desc.lower().find(matched[0].lower()) if matched else 0
        row["excerpt"] = desc[max(0, anchor - 60) : max(0, anchor - 60) + 260]
    rows.sort(key=lambda r: (-int(r["keyword_hits"]), float(r["distance_m"])))


def query_nhle_listed(
    lat: float, lon: float, radius_m: float = 400.0, *,
    grades: Sequence[str] = (), keywords: Sequence[str] = (),
    fetch_descriptions: bool = False, max_results: int = 20,
    max_desc_fetches: int = 8, session: Any = None,
) -> list[dict[str, Any]]:
    """Query Historic England NHLE listed buildings and optionally score fabric descriptions."""
    validate_geo(lat, lon, radius_m)
    if max_results <= 0:
        return []
    http = session or requests.Session()
    clean_grades = [u for g in grades if (u := g.strip().upper()) in {"I", "II*", "II"}]
    where = f"Grade IN ({','.join(repr(g) for g in clean_grades)})" if clean_grades else "1=1"
    reply = http.get(
        NHLE_QUERY_URL,
        params={
            "where": where, "geometry": f"{lon:.6f},{lat:.6f}",
            "geometryType": "esriGeometryPoint", "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "distance": str(max(1, int(min(radius_m, 2000.0)))), "units": "esriSRUnit_Meter",
            "outFields": "ListEntry,Name,Grade,hyperlink",
            "returnGeometry": "true", "outSR": "4326", "f": "json",
            "resultRecordCount": str(max(20, max_results * 3)),
        },
        headers=HTTP_HEADERS, timeout=TIMEOUT,
    )
    reply.raise_for_status()
    payload = reply.json()
    features = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features, list):
        return []
    rows: list[dict[str, Any]] = []
    for feat in features:
        attrs = feat.get("attributes") if isinstance(feat, dict) else None
        center = _geometry_centroid(feat.get("geometry")) if isinstance(feat, dict) else None
        if not isinstance(attrs, dict) or center is None:
            continue
        rlat, rlon = center
        name, url = str(attrs.get("Name") or ""), str(attrs.get("hyperlink") or "")
        hits, matched = _score_keywords(name, keywords)
        rows.append({
            "list_entry": attrs.get("ListEntry"), "name": name,
            "grade": str(attrs.get("Grade") or ""), "url": url,
            "lat": round(rlat, 6), "lon": round(rlon, 6),
            "distance_m": round(distance_m(lat, lon, rlat, rlon), 2),
            "keyword_hits": hits, "matched_keywords": matched, "excerpt": "",
        })
    rows.sort(key=lambda r: (-int(r["keyword_hits"]), float(r["distance_m"])))
    if fetch_descriptions and keywords:
        _enrich_nhle_descriptions(http, rows, keywords, max_desc_fetches)
    return rows[:max_results]


def _overpass_post(http: Any, query: str) -> dict[str, Any]:
    last_exc: Exception | None = None
    for _, url in OVERPASS_MIRRORS:
        try:
            reply = http.post(url, data={"data": query}, headers=HTTP_HEADERS, timeout=25.0)
            reply.raise_for_status()
            payload = reply.json()
            if isinstance(payload, dict):
                return payload
        except (requests.RequestException, RuntimeError, ValueError, OSError) as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"Overpass query failed across mirrors: {last_exc}")


def _parse_levels(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    m = re.search(r"\d+(?:\.\d+)?", str(raw))
    return float(m.group(0)) if m else None


def _elem_coords(elem: dict[str, Any]) -> tuple[float, float] | None:
    lat, lon = safe_float(elem.get("lat")), safe_float(elem.get("lon"))
    if lat is not None and lon is not None and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
        return lat, lon
    center = elem.get("center")
    if isinstance(center, dict):
        clat, clon = safe_float(center.get("lat")), safe_float(center.get("lon"))
        if clat is not None and clon is not None and -90.0 <= clat <= 90.0 and -180.0 <= clon <= 180.0:
            return clat, clon
    return None


def _classify_osm_courtyard(
    tags: dict[str, Any], min_levels: float | None, max_levels: float | None,
    material: str | None, is_multipolygon: bool,
) -> list[str]:
    reasons: list[str] = []
    levels = _parse_levels(tags.get("building:levels"))
    if min_levels is not None and (levels is None or levels < min_levels):
        return []
    if max_levels is not None and (levels is None or levels > max_levels):
        return []
    mat = str(tags.get("building:material") or tags.get("building:facade:material") or "").lower()
    if material and material.lower() not in mat:
        return []
    if levels is not None and (min_levels is not None or max_levels is not None):
        reasons.append(f"levels={levels:g}")
    if material and mat:
        reasons.append(f"material={mat}")
    name = str(tags.get("name") or tags.get("addr:street") or "")
    if _COURTYARD_NAME_RE.search(name):
        reasons.append("courtyard_name")
    if is_multipolygon and tags.get("building"):
        reasons.append("courtyard_multipolygon")
    if tags.get("highway") in {"pedestrian", "footway", "service"}:
        reasons.append(f"alley={tags['highway']}")
    return reasons


def query_osm_structure(
    lat: float,
    lon: float,
    radius_m: float = 300.0,
    *,
    asset_ref: str | None = None,
    min_levels: float | None = None,
    max_levels: float | None = None,
    material: str | None = None,
    session: Any = None,
) -> dict[str, Any]:
    """Query OSM for enclosed courtyards/levels/materials and street-furniture asset refs."""
    validate_geo(lat, lon, radius_m)
    http = session or requests.Session()
    rad = max(1, int(min(radius_m, 1200.0)))
    q = (
        f"[out:json][timeout:20];("
        f'rel(around:{rad},{lat:.6f},{lon:.6f})["building"]["type"="multipolygon"];'
        f'way(around:{rad},{lat:.6f},{lon:.6f})["building"]["building:levels"];'
        f'way(around:{rad},{lat:.6f},{lon:.6f})["highway"~"^(pedestrian|footway|service)$"]["name"];'
        f'node(around:{rad},{lat:.6f},{lon:.6f})["highway"="street_lamp"]["ref"];'
        f'node(around:{rad},{lat:.6f},{lon:.6f})["amenity"="post_box"]["ref"];'
        f'node(around:{rad},{lat:.6f},{lon:.6f})["man_made"="surveillance"];'
        f");out center 150;"
    )
    payload = _overpass_post(http, q)
    elements = payload.get("elements")
    if not isinstance(elements, list):
        return {"courtyards": [], "furniture": []}
    courtyards: list[dict[str, Any]] = []
    furniture: list[dict[str, Any]] = []
    ref_needle = (asset_ref or "").strip().lower()
    for elem in elements:
        if not isinstance(elem, dict):
            continue
        coords = _elem_coords(elem)
        tags = elem.get("tags")
        if coords is None or not isinstance(tags, dict):
            continue
        elat, elon = coords
        dist = round(distance_m(lat, lon, elat, elon), 2)
        if elem.get("type") == "node" and (
            tags.get("highway") == "street_lamp"
            or tags.get("amenity") == "post_box"
            or tags.get("man_made") == "surveillance"
        ):
            ref = str(tags.get("ref") or "")
            kind = str(tags.get("highway") or tags.get("amenity") or tags.get("man_made"))
            matched = bool(ref_needle and ref and ref_needle in ref.lower())
            furniture.append({
                "id": elem.get("id"), "kind": kind, "ref": ref,
                "lat": round(elat, 6), "lon": round(elon, 6),
                "distance_m": dist, "ref_match": matched,
            })
            continue
        reasons = _classify_osm_courtyard(
            tags, min_levels, max_levels, material, elem.get("type") == "relation",
        )
        if reasons:
            label = str(tags.get("name") or tags.get("addr:street") or f"osm_{elem.get('id')}")
            courtyards.append({
                "id": elem.get("id"), "name": label,
                "lat": round(elat, 6), "lon": round(elon, 6), "distance_m": dist,
                "levels": _parse_levels(tags.get("building:levels")),
                "material": str(tags.get("building:material") or ""),
                "reasons": reasons,
            })
    courtyards.sort(key=lambda r: (-len(r["reasons"]), r["distance_m"]))
    furniture.sort(key=lambda r: (not r["ref_match"], r["distance_m"]))
    return {"courtyards": courtyards[:25], "furniture": furniture[:25]}


def _heritage_candidates(
    lat: float, lon: float, radius_m: float, grades: Sequence[str],
    keywords: Sequence[str], session: Any, errors: dict[str, str],
) -> list[dict[str, Any]]:
    _exc = (requests.RequestException, RuntimeError, ValueError, OSError, KeyError, TypeError, AttributeError)
    if 49.8 <= lat <= 55.9 and -6.5 <= lon <= 1.85:
        try:
            return [{
                "source": "nhle", "label": f"{r['name']} (Grade {r['grade']})",
                "lat": r["lat"], "lon": r["lon"], "distance_m": r["distance_m"],
                "score": round(2.0 + 3.0 * int(r["keyword_hits"]) + (1.0 if r["grade"] in {"I", "II*"} else 0.0), 2),
                "reasons": r["matched_keywords"] or [f"grade_{r['grade']}"], "url": r["url"], "excerpt": r["excerpt"],
            } for r in query_nhle_listed(lat, lon, radius_m=radius_m, grades=grades, keywords=keywords, fetch_descriptions=bool(keywords), session=session)]
        except _exc as exc:
            errors["nhle"] = f"{type(exc).__name__}: {exc}"
            return []
    try:
        from . import doc_exhaust
        return [{
            "source": "global_heritage", "label": r["label"], "lat": r["lat"], "lon": r["lon"],
            "distance_m": r["distance_m"],
            "score": round(2.0 + 3.0 * int(r["keyword_hits"]) + (1.0 if r["is_heritage"] else 0.0), 2),
            "reasons": r["matched_keywords"] or ["wikidata_heritage"], "excerpt": r["description"],
        } for r in doc_exhaust.query_global_heritage(lat, lon, radius_m=radius_m, keywords=keywords, session=session)]
    except _exc as exc:
        errors["global_heritage"] = f"{type(exc).__name__}: {exc}"
        return []


def narrow_structural(
    lat: float, lon: float, radius_m: float = 350.0, *,
    keywords: Sequence[str] = (), grades: Sequence[str] = (),
    asset_ref: str | None = None, levels: tuple[float | None, float | None] | None = None,
    material: str | None = None, session: Any = None,
) -> dict[str, Any]:
    """Fuse NHLE/global heritage + OSM courtyards + street-furniture refs into ranked pins."""
    validate_geo(lat, lon, radius_m)
    min_levels, max_levels = levels if levels is not None else (None, None)
    if min_levels is not None and max_levels is not None and min_levels > max_levels:
        raise ValueError(f"min_levels ({min_levels}) cannot exceed max_levels ({max_levels})")
    errors: dict[str, str] = {}
    candidates = _heritage_candidates(lat, lon, radius_m, grades, keywords, session, errors)
    _exc = (requests.RequestException, RuntimeError, ValueError, OSError, KeyError, TypeError, AttributeError)
    try:
        osm = query_osm_structure(
            lat, lon, radius_m=radius_m, asset_ref=asset_ref,
            min_levels=min_levels, max_levels=max_levels, material=material, session=session,
        )
        for item in osm["furniture"]:
            if item["ref_match"] or not asset_ref:
                candidates.append({
                    "source": "osm_furniture", "label": f"{item['kind']} {item['ref']}".strip(),
                    "lat": item["lat"], "lon": item["lon"], "distance_m": item["distance_m"],
                    "score": 12.0 if item["ref_match"] else 1.0,
                    "reasons": ["asset_ref_match"] if item["ref_match"] else [item["kind"]],
                })
        for court in osm["courtyards"]:
            candidates.append({
                "source": "osm_courtyard", "label": court["name"],
                "lat": court["lat"], "lon": court["lon"], "distance_m": court["distance_m"],
                "score": round(2.0 + 1.5 * len(court["reasons"]), 2), "reasons": court["reasons"],
            })
    except _exc as exc:
        errors["osm"] = f"{type(exc).__name__}: {exc}"
    candidates.sort(key=lambda c: (-float(c["score"]), float(c["distance_m"])))
    top = candidates[:15]
    return {"candidates": top, "count": len(top), "errors": errors}
