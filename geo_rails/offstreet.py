"""Off-street and pedestrian imagery: Apple Look Around, Geograph UK, Commons geo."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from ._lookaround import fetch_lookaround_views, stitch_lookaround_sides
from ._offstreet_safe import (
    GEO_HEADERS,
    decode_image_bytes,
    safe_float,
    safe_get,
    safe_output_path,
    safe_stem,
    validate_geo,
)
from ._street_errors import StreetApiError
from ._street_render import TIMEOUT, _image_ok, _save_ok
from .geo_math import distance_m

__all__ = [
    "fetch_commons_geo_views",
    "fetch_geograph_views",
    "fetch_lookaround_views",
    "fetch_offstreet_views",
    "stitch_lookaround_sides",
]

GEOGRAPH_URL = "https://api.geograph.org.uk/syndicator.php"
COMMONS_URL = "https://commons.wikimedia.org/w/api.php"
HTTP_HEADERS = GEO_HEADERS
COMMONS_SKIP_RE = re.compile(
    r"\.(svg|pdf|djvu|ogg|ogv|webm|tif|tiff)$|"
    r"\b(map|diagram|plan|logo|coat of arms|emblem|flag|locator|portrait|plaque)\b",
    re.IGNORECASE,
)


def _geograph_full_url(thumb_url: str) -> str:
    return re.sub(r"_120x120(\.[A-Za-z]+)$", r"\1", thumb_url)


def _fetch_geograph_image(session: Any, thumb_url: str) -> Image.Image | None:
    for url in dict.fromkeys((_geograph_full_url(thumb_url), thumb_url)):
        try:
            _, raw = safe_get(
                session, url, headers=HTTP_HEADERS, timeout=TIMEOUT,
                allowed_hosts=("geograph.org.uk",), max_bytes=10 * 1024 * 1024,
            )
            img = decode_image_bytes(raw)
            if _image_ok(img):
                return img
        except (requests.RequestException, RuntimeError, StreetApiError, ValueError):
            continue
    return None


def _filter_geograph_items(
    items: list[Any], lat: float, lon: float, radius_m: float
) -> list[tuple[float, dict[str, Any]]]:
    candidates: list[tuple[float, dict[str, Any]]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        guid, thumb = str(item.get("guid") or ""), str(item.get("thumb") or "")
        ilat, ilon = safe_float(item.get("lat")), safe_float(item.get("long"))
        if not guid or guid in seen or not thumb or ilat is None or ilon is None:
            continue
        if not (-90.0 <= ilat <= 90.0 and -180.0 <= ilon <= 180.0):
            continue
        dist = distance_m(lat, lon, ilat, ilon)
        if dist <= radius_m:
            seen.add(guid)
            candidates.append((dist, item))
    candidates.sort(key=lambda pair: pair[0])
    return candidates


def fetch_geograph_views(
    lat: float,
    lon: float,
    out_dir: str | Path,
    radius_m: float = 300.0,
    max_views: int = 8,
    *,
    query: str = "",
    session: Any = None,
) -> list[dict[str, Any]]:
    """Fetch geotagged UK footpath/courtyard photos from Geograph Britain & Ireland."""
    validate_geo(lat, lon, radius_m)
    if max_views <= 0:
        return []
    http = session or requests.Session()
    params: dict[str, Any] = {
        "location": f"{lat:.6f},{lon:.6f}",
        "distance": max(1, math.ceil(radius_m / 1000.0)),
        "format": "JSON",
    }
    if query.strip():
        params["text"] = query.strip()
    reply = http.get(GEOGRAPH_URL, params=params, headers=HTTP_HEADERS, timeout=TIMEOUT)
    reply.raise_for_status()
    payload = reply.json()
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    views: list[dict[str, Any]] = []
    for dist, item in _filter_geograph_items(items, lat, lon, radius_m):
        if len(views) >= max_views:
            break
        img = _fetch_geograph_image(http, str(item["thumb"]))
        if img is None:
            continue
        raw_guid = str(item["guid"])
        guid_stem = safe_stem(raw_guid, 16)
        if len(raw_guid) > 16 or guid_stem != raw_guid:
            guid_stem = f"{guid_stem}_{hashlib.sha1(raw_guid.encode(), usedforsecurity=False).hexdigest()[:6]}"
        target = safe_output_path(root, f"geograph_{guid_stem}.jpg")
        if _save_ok(target, img):
            views.append({
                "source": "geograph", "path": str(target),
                "lat": float(item["lat"]), "lon": float(item["long"]), "heading": 0.0,
                "panoid": raw_guid, "date": str(item.get("imageTaken") or "") or None,
                "distance_m": round(dist, 2), "title": str(item.get("title") or ""),
                "url": str(item.get("link") or ""), "status": "ok",
            })
    return views


def _commons_geosearch(
    http: Any, lat: float, lon: float, radius_m: float, limit: int, retry_delay: float
) -> list[dict[str, Any]]:
    params = {
        "action": "query", "list": "geosearch", "gscoord": f"{lat:.6f}|{lon:.6f}",
        "gsradius": max(10, min(10000, int(radius_m))), "gsnamespace": 6,
        "gslimit": max(1, min(50, int(limit))), "format": "json",
    }
    for attempt in range(3):
        reply = http.get(COMMONS_URL, params=params, headers=HTTP_HEADERS, timeout=TIMEOUT)
        reply.raise_for_status()
        data = reply.json()
        if not isinstance(data, dict):
            return []
        err = data.get("error")
        if isinstance(err, dict) and "too-busy" in str(err.get("code", "")):
            if attempt < 2 and retry_delay > 0:
                time.sleep(retry_delay * (attempt + 1))
            continue
        query_obj = data.get("query")
        rows = query_obj.get("geosearch") if isinstance(query_obj, dict) else []
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
    return []


def _valid_commons_rows(rows: list[dict[str, Any]], keywords: Sequence[str]) -> list[dict[str, Any]]:
    low_kw = [k.lower() for k in keywords if k.strip()]
    clean: list[tuple[int, float, dict[str, Any]]] = []
    for row in rows:
        pid = row.get("pageid")
        rlat, rlon = safe_float(row.get("lat")), safe_float(row.get("lon"))
        if pid is None or rlat is None or rlon is None:
            continue
        title = str(row.get("title") or "")
        if COMMONS_SKIP_RE.search(title):
            continue
        dist = safe_float(row.get("dist")) or 0.0
        hits = sum(1 for k in low_kw if k in title.lower())
        clean.append((-hits, dist, {**row, "_lat": rlat, "_lon": rlon, "_dist": dist}))
    clean.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in clean]


def fetch_commons_geo_views(
    lat: float,
    lon: float,
    out_dir: str | Path,
    radius_m: float = 250.0,
    max_views: int = 8,
    *,
    keywords: Sequence[str] = (),
    session: Any = None,
    retry_delay: float = 0.8,
) -> list[dict[str, Any]]:
    """Fetch geotagged Wikimedia Commons exterior photos, skipping maps/diagrams."""
    validate_geo(lat, lon, radius_m)
    if max_views <= 0:
        return []
    http = session or requests.Session()
    rows = _commons_geosearch(http, lat, lon, radius_m, max(20, max_views * 4), retry_delay)
    batch = _valid_commons_rows(rows, keywords)[: max(max_views * 2, 12)]
    if not batch:
        return []
    info_reply = http.get(
        COMMONS_URL,
        params={
            "action": "query", "prop": "imageinfo", "iiprop": "url|mime|size",
            "iiurlwidth": 1024, "pageids": "|".join(str(r["pageid"]) for r in batch),
            "format": "json",
        },
        headers=HTTP_HEADERS, timeout=TIMEOUT,
    )
    info_reply.raise_for_status()
    info_json = info_reply.json()
    query_obj = info_json.get("query") if isinstance(info_json, dict) else None
    pages = query_obj.get("pages") if isinstance(query_obj, dict) else None
    if not isinstance(pages, dict):
        return []
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    views: list[dict[str, Any]] = []
    for row in batch:
        if len(views) >= max_views:
            break
        page = pages.get(str(row["pageid"]))
        iilist = page.get("imageinfo") if isinstance(page, dict) else None
        ii = iilist[0] if isinstance(iilist, list) and iilist and isinstance(iilist[0], dict) else None
        if ii is None or str(ii.get("mime") or "").lower() not in {"image/jpeg", "image/png", "image/webp"}:
            continue
        url = str(ii.get("thumburl") or ii.get("url") or "")
        try:
            _, raw = safe_get(
                http, url, headers=HTTP_HEADERS, timeout=TIMEOUT,
                allowed_hosts=("wikimedia.org", "wikipedia.org"), max_bytes=12 * 1024 * 1024,
            )
            img = decode_image_bytes(raw)
        except (requests.RequestException, RuntimeError, StreetApiError, ValueError):
            continue
        pid_stem = safe_stem(row["pageid"], 24)
        target = safe_output_path(root, f"commons_{pid_stem}.jpg")
        if _save_ok(target, img):
            views.append({
                "source": "commons", "path": str(target),
                "lat": row["_lat"], "lon": row["_lon"], "heading": 0.0,
                "panoid": str(row["pageid"]), "date": None,
                "distance_m": round(row["_dist"], 2),
                "title": str(row.get("title") or ""), "url": url, "status": "ok",
            })
    return views


def _fetch_one_source(
    src: str, lat: float, lon: float, root: Path, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    radius_m, max_per = cfg["radius_m"], cfg["max_per_source"]
    if src == "lookaround":
        return fetch_lookaround_views(
            lat, lon, root, radius_m=min(radius_m, 150.0),
            pitch=cfg["pitch"], fov=cfg["fov"],
        )[:max_per]
    if src == "geograph":
        return fetch_geograph_views(lat, lon, root, radius_m=radius_m, max_views=max_per)
    if src == "commons":
        return fetch_commons_geo_views(
            lat, lon, root, radius_m=radius_m, max_views=max_per, keywords=cfg["keywords"],
        )
    raise ValueError(f"unknown offstreet source: {src}")


def fetch_offstreet_views(
    lat: float,
    lon: float,
    out_dir: str | Path,
    *,
    sources: Sequence[str] = ("lookaround", "geograph", "commons"),
    radius_m: float = 200.0,
    max_per_source: int = 6,
    pitch: float = 0.0,
    fov: float = 90.0,
    keywords: Sequence[str] = (),
) -> dict[str, Any]:
    """Fetch across off-street sources, isolating per-source errors."""
    validate_geo(lat, lon, radius_m)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "radius_m": radius_m, "max_per_source": max(0, int(max_per_source)),
        "pitch": pitch, "fov": fov, "keywords": keywords,
    }
    views: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for src in dict.fromkeys(sources):
        try:
            views.extend(_fetch_one_source(src, lat, lon, root, cfg))
        except (
            requests.RequestException, StreetApiError, ValueError, RuntimeError,
            OSError, KeyError, TypeError, AttributeError,
        ) as exc:
            errors[src] = f"{type(exc).__name__}: {exc}"
    return {"views": views, "errors": errors, "count": len(views)}
