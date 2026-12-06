"""Oblique / high-zoom courtyard aerials and Wikidata P18 geotagged venue exteriors."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests
from PIL import Image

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
from ._street_render import TIMEOUT, _save_ok

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
COMMONS_FILEPATH = "https://commons.wikimedia.org/wiki/Special:FilePath/"
ESRI_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
    "MapServer/tile/{z}/{y}/{x}"
)
BING_BIRDSEYE_URL = (
    "https://dev.virtualearth.net/REST/v1/Imagery/Map/Birdseye/"
    "{lat:.6f},{lon:.6f}/{zoom}"
)
HTTP_HEADERS = GEO_HEADERS
_SKIP_EXT_RE = re.compile(r"\.(svg|pdf|djvu|tif|tiff|ogg|ogv|webm)$", re.IGNORECASE)


def _p18_filename(entity: Any) -> str:
    if not isinstance(entity, dict):
        return ""
    claims = entity.get("claims")
    if not isinstance(claims, dict):
        return ""
    p18 = claims.get("P18")
    if not isinstance(p18, list) or not p18 or not isinstance(p18[0], dict):
        return ""
    mainsnak = p18[0].get("mainsnak")
    if not isinstance(mainsnak, dict):
        return ""
    datavalue = mainsnak.get("datavalue")
    val = datavalue.get("value") if isinstance(datavalue, dict) else None
    return val.strip() if isinstance(val, str) else ""


def _entity_label(entity: Any, fallback: str) -> str:
    labels = entity.get("labels") if isinstance(entity, dict) else None
    if not isinstance(labels, dict):
        return fallback
    for lang in ("en", "en-gb", "mul"):
        item = labels.get(lang)
        if isinstance(item, dict) and item.get("value"):
            return str(item["value"])
    return fallback


def _collect_wikidata_candidates(
    rows: list[Any], entities: dict[str, Any], keywords: Sequence[str]
) -> list[tuple[int, float, dict[str, Any], str, str]]:
    low_kw = [k.lower() for k in keywords if k.strip()]
    candidates: list[tuple[int, float, dict[str, Any], str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        qid = str(row.get("title") or "")
        rlat, rlon = safe_float(row.get("lat")), safe_float(row.get("lon"))
        ent = entities.get(qid)
        if not qid.startswith("Q") or rlat is None or rlon is None or not isinstance(ent, dict):
            continue
        fname = _p18_filename(ent)
        if not fname or _SKIP_EXT_RE.search(fname):
            continue
        label = _entity_label(ent, qid)
        boost = sum(1 for k in low_kw if k in f"{label} {fname}".lower())
        dist = safe_float(row.get("dist")) or 0.0
        candidates.append((-boost, dist, {"qid": qid, "lat": rlat, "lon": rlon}, label, fname))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates


def fetch_wikidata_geo_photos(
    lat: float,
    lon: float,
    out_dir: str | Path,
    radius_m: float = 350.0,
    max_views: int = 8,
    *,
    keywords: Sequence[str] = (),
    session: Any = None,
) -> list[dict[str, Any]]:
    """Fetch Wikidata P18 exterior images for geotagged landmarks/venues within radius."""
    validate_geo(lat, lon, radius_m)
    if max_views <= 0:
        return []
    http = session or requests.Session()
    geo_resp = http.get(
        WIKIDATA_API,
        params={
            "action": "query", "list": "geosearch", "gscoord": f"{lat:.6f}|{lon:.6f}",
            "gsradius": max(10, min(10000, int(radius_m))),
            "gslimit": max(10, min(50, max_views * 4)), "format": "json",
        },
        headers=HTTP_HEADERS, timeout=TIMEOUT,
    )
    geo_resp.raise_for_status()
    geo_json = geo_resp.json()
    query_obj = geo_json.get("query") if isinstance(geo_json, dict) else None
    rows = query_obj.get("geosearch") if isinstance(query_obj, dict) else None
    if not isinstance(rows, list):
        return []
    qids = [str(r["title"]) for r in rows if isinstance(r, dict) and str(r.get("title", "")).startswith("Q")]
    if not qids:
        return []
    ent_resp = http.get(
        WIKIDATA_API,
        params={
            "action": "wbgetentities", "ids": "|".join(qids[:40]),
            "props": "labels|claims", "languages": "en", "format": "json",
        },
        headers=HTTP_HEADERS, timeout=TIMEOUT,
    )
    ent_resp.raise_for_status()
    ent_json = ent_resp.json()
    entities = ent_json.get("entities") if isinstance(ent_json, dict) else None
    if not isinstance(entities, dict):
        return []
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    views: list[dict[str, Any]] = []
    for _, dist, info, label, fname in _collect_wikidata_candidates(rows, entities, keywords):
        if len(views) >= max_views:
            break
        qid = info["qid"]
        img_url = f"{COMMONS_FILEPATH}{quote(fname.replace(' ', '_'), safe='')}?width=1024"
        try:
            _, raw = safe_get(
                http, img_url, headers=HTTP_HEADERS, timeout=TIMEOUT,
                allowed_hosts=("wikimedia.org", "wikipedia.org"), max_bytes=12 * 1024 * 1024,
            )
            img = decode_image_bytes(raw)
        except (requests.RequestException, RuntimeError, StreetApiError, ValueError):
            continue
        target = safe_output_path(root, f"wikidata_{safe_stem(qid, 24)}.jpg")
        if _save_ok(target, img):
            views.append({
                "source": "wikidata", "path": str(target),
                "lat": info["lat"], "lon": info["lon"], "heading": 0.0,
                "panoid": qid, "date": None, "distance_m": round(dist, 2),
                "title": label, "url": img_url, "status": "ok",
            })
    return views


def _latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    clamped_lat = max(-85.0511, min(85.0511, lat))
    x = int((lon + 180.0) / 360.0 * n)
    rad = math.radians(clamped_lat)
    y = int((1.0 - math.asinh(math.tan(rad)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def _clean_bearings(bearings: Sequence[float]) -> list[int]:
    out: list[int] = []
    for raw in bearings:
        num = safe_float(raw)
        if num is None:
            raise ValueError(f"bearing must be finite: {bearings}")
        out.append(int(round(num)) % 360)
    return list(dict.fromkeys(out))


def _fetch_bing_birdseye(
    http: Any, lat: float, lon: float, out_dir: Path, zoom: int,
    bearings: Sequence[int], api_key: str,
) -> list[dict[str, Any]]:
    views: list[dict[str, Any]] = []
    clamped_zoom = max(18, min(20, int(zoom)))
    for ori in bearings:
        url = BING_BIRDSEYE_URL.format(lat=lat, lon=lon, zoom=clamped_zoom)
        try:
            resp = http.get(
                url,
                params={"orientation": ori, "mapSize": "640,480", "key": api_key},
                headers=HTTP_HEADERS, timeout=TIMEOUT,
            )
            resp.raise_for_status()
            img = decode_image_bytes(resp.content)
        except (requests.RequestException, RuntimeError, StreetApiError):
            continue
        target = safe_output_path(out_dir, f"birdseye_{ori:03d}.jpg")
        if _save_ok(target, img):
            views.append({
                "source": "bing_birdseye", "path": str(target),
                "lat": lat, "lon": lon, "heading": float(ori),
                "panoid": f"be_{ori}", "date": None, "distance_m": 0.0, "status": "ok",
            })
    return views


def _fetch_esri_courtyard_mosaic(
    http: Any, lat: float, lon: float, out_dir: Path, zoom: int, bearings: Sequence[int],
) -> list[dict[str, Any]]:
    z = max(17, min(19, int(zoom)))
    n = 2**z
    cx, cy = _latlon_to_tile(lat, lon, z)
    canvas = Image.new("RGB", (256 * 3, 256 * 3))
    ok_tiles = 0
    for dy in (-1, 0, 1):
        ty = cy + dy
        if not (0 <= ty < n):
            continue
        for dx in (-1, 0, 1):
            tx = (cx + dx) % n
            url = ESRI_TILE_URL.format(z=z, y=ty, x=tx)
            try:
                resp = http.get(url, headers=HTTP_HEADERS, timeout=TIMEOUT)
                resp.raise_for_status()
                tile = decode_image_bytes(resp.content).resize((256, 256))
                canvas.paste(tile, ((dx + 1) * 256, (dy + 1) * 256))
                ok_tiles += 1
            except (requests.RequestException, RuntimeError, StreetApiError):
                continue
    if ok_tiles == 0:
        return []
    views: list[dict[str, Any]] = []
    for ori in bearings:
        rot = canvas.rotate(ori, resample=Image.Resampling.BILINEAR) if ori else canvas
        left, top = (rot.width - 512) // 2, (rot.height - 512) // 2
        crop = rot.crop((left, top, left + 512, top + 512))
        target = safe_output_path(out_dir, f"courtyard_z{z}_{ori:03d}.jpg")
        if _save_ok(target, crop):
            views.append({
                "source": "esri_courtyard", "path": str(target),
                "lat": lat, "lon": lon, "heading": float(ori),
                "panoid": f"z{z}_{ori}", "date": None, "distance_m": 0.0, "status": "ok",
            })
    return views


def fetch_oblique_aerial(
    lat: float,
    lon: float,
    out_dir: str | Path,
    *,
    zoom: int = 19,
    bearings: Sequence[float] = (0, 90, 180, 270),
    bing_key: str | None = None,
    session: Any = None,
) -> dict[str, Any]:
    """Fetch 45-deg Bing Bird's Eye (if keyed) or high-zoom z19 Esri courtyard orientations."""
    validate_geo(lat, lon)
    clean_b = _clean_bearings(bearings)
    http = session or requests.Session()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    earth_url = f"https://earth.google.com/web/@{lat:.6f},{lon:.6f},60a,220d,35y,0h,60t,0r"
    key = (bing_key if bing_key is not None else os.environ.get("BING_MAPS_KEY") or "").strip()
    if key:
        views = _fetch_bing_birdseye(http, lat, lon, root, zoom, clean_b, key)
        if views:
            return {"mode": "bing_birdseye", "views": views, "count": len(views), "earth_3d_url": earth_url}
    views = _fetch_esri_courtyard_mosaic(http, lat, lon, root, zoom, clean_b)
    return {"mode": "esri_z19_courtyard", "views": views, "count": len(views), "earth_3d_url": earth_url}
