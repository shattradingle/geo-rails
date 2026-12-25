"""Mapillary Graph API v4 street-level imagery and map-feature rail.

Handles Mapillary's Jan-2026 <0.01-deg bbox cap via automatic tiling, prefers
SfM-refined ``computed_geometry`` / ``computed_compass_angle``, renders 360
panoramas to requested headings, and returns [] cleanly when MAPILLARY_TOKEN is unset.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

from ._street_errors import StreetApiError
from ._street_render import (
    TIMEOUT,
    _fetch_image,
    _image_ok,
    _save_ok,
    equirect_to_perspective,
)
from .geo_math import distance_m

IMAGES_URL = "https://graph.mapillary.com/images"
FEATURES_URL = "https://graph.mapillary.com/map_features"
TOKEN_FILE = Path.home() / ".config/geo_rails/mapillary.token"
MAX_TILE_DEG = 0.009
IMAGE_FIELDS = (
    "id,geometry,computed_geometry,compass_angle,computed_compass_angle,"
    "is_pano,thumb_1024_url,thumb_2048_url,captured_at"
)
FEATURE_FIELDS = "id,object_value,geometry,first_seen_at,last_seen_at"

__all__ = [
    "MapillaryPhoto",
    "fetch_mapillary_features",
    "fetch_mapillary_views",
    "parse_mapillary_images",
    "tile_bbox",
]


@dataclass(frozen=True)
class MapillaryPhoto:
    photo_id: str
    lat: float
    lon: float
    heading: float | None
    url: str
    is_pano: bool
    date: str | None = None


def resolve_token(explicit: str | None = None) -> str | None:
    token = (explicit or os.environ.get("MAPILLARY_TOKEN") or "").strip()
    if token:
        return token
    try:
        if TOKEN_FILE.is_file():
            val = TOKEN_FILE.read_text(encoding="utf-8").strip()
            return val or None
    except OSError:
        return None
    return None


def bbox_from_radius(
    lat: float, lon: float, radius_m: float
) -> tuple[float, float, float, float]:
    """Return (west, south, east, north) degree bbox around (lat, lon)."""
    dlat = radius_m / 110_574.0
    dlon = radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 0.01))
    return (
        max(-180.0, lon - dlon),
        max(-90.0, lat - dlat),
        min(180.0, lon + dlon),
        min(90.0, lat + dlat),
    )


def tile_bbox(
    bbox: tuple[float, float, float, float], max_deg: float = MAX_TILE_DEG
) -> list[tuple[float, float, float, float]]:
    """Split (W, S, E, N) bbox into cells strictly <= max_deg on each side."""
    if not math.isfinite(max_deg) or max_deg <= 0.0:
        raise ValueError("max_deg must be positive")
    w, s, e, n = bbox
    if w > e:
        w, e = e, w
    if s > n:
        s, n = n, s
    nx = max(1, math.ceil((e - w) / max_deg))
    ny = max(1, math.ceil((n - s) / max_deg))
    dx = (e - w) / nx if nx else 0.0
    dy = (n - s) / ny if ny else 0.0
    tiles: list[tuple[float, float, float, float]] = []
    for i in range(nx):
        for j in range(ny):
            tiles.append((w + i * dx, s + j * dy, w + (i + 1) * dx, s + (j + 1) * dy))
    return tiles


def _num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _extract_coords(entry: dict[str, Any]) -> tuple[float, float] | None:
    for key in ("computed_geometry", "geometry"):
        geom = entry.get(key)
        if isinstance(geom, dict):
            coords = geom.get("coordinates")
            if isinstance(coords, list) and len(coords) >= 2:
                lon, lat = _num(coords[0]), _num(coords[1])
                if lat is not None and lon is not None:
                    return lat, lon
    return None


def _date_from_ms(raw: Any) -> str | None:
    val = _num(raw)
    if val is None or val <= 0:
        return None
    from datetime import UTC, datetime

    sec = val / 1000.0 if val > 1e11 else val
    try:
        return datetime.fromtimestamp(sec, tz=UTC).strftime("%Y-%m-%d")
    except (OSError, OverflowError, ValueError):
        return None


def parse_mapillary_images(payload: Any) -> list[MapillaryPhoto]:
    """Parse Mapillary Graph API v4 /images JSON payload into typed photos."""
    if not isinstance(payload, dict):
        raise TypeError("Mapillary reply must be a JSON object")
    items = payload.get("data")
    if not isinstance(items, list):
        return []
    out: list[MapillaryPhoto] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        coords = _extract_coords(entry)
        url = entry.get("thumb_1024_url") or entry.get("thumb_2048_url")
        if coords is None or not isinstance(url, str) or not url:
            continue
        heading = _num(entry.get("computed_compass_angle"))
        if heading is None:
            heading = _num(entry.get("compass_angle"))
        out.append(
            MapillaryPhoto(
                photo_id=str(entry.get("id") or ""),
                lat=coords[0],
                lon=coords[1],
                heading=None if heading is None else heading % 360.0,
                url=url,
                is_pano=bool(entry.get("is_pano", False)),
                date=_date_from_ms(entry.get("captured_at")),
            )
        )
    return out


def _heading_delta(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _fetch_tile_images(
    session: requests.Session,
    tile: tuple[float, float, float, float],
    token: str,
    limit: int,
) -> list[MapillaryPhoto]:
    params = {
        "fields": IMAGE_FIELDS,
        "bbox": ",".join(f"{c:.6f}" for c in tile),
        "limit": str(limit),
    }
    reply = session.get(
        IMAGES_URL,
        params=params,
        headers={"Authorization": f"OAuth {token}"},
        timeout=TIMEOUT,
    )
    reply.raise_for_status()
    return parse_mapillary_images(reply.json())


def _view_row(
    photo: MapillaryPhoto, target: Path, hdg: float, lat: float, lon: float
) -> dict[str, Any]:
    return {
        "source": "mapillary",
        "path": str(target),
        "lat": photo.lat,
        "lon": photo.lon,
        "heading": float(hdg),
        "panoid": photo.photo_id,
        "date": photo.date,
        "distance_m": round(distance_m(lat, lon, photo.lat, photo.lon), 2),
        "status": "ok",
    }


def _render_pano(
    session: requests.Session,
    photo: MapillaryPhoto,
    lat: float,
    lon: float,
    out_dir: Path,
    headings: Sequence[float],
    pitch: float,
    fov: float,
) -> list[dict[str, Any]]:
    try:
        img = _fetch_image(session, photo.url)
    except (requests.RequestException, StreetApiError):
        return []
    if not _image_ok(img):
        return []
    arr = np.asarray(img.convert("RGB"))
    base_hdg = photo.heading or 0.0
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", photo.photo_id)[:24] or "pano"
    views: list[dict[str, Any]] = []
    for hdg in headings:
        crop = Image.fromarray(equirect_to_perspective(arr, (float(hdg) - base_hdg) % 360.0, fov, -pitch))
        target = out_dir / f"mapillary_{stem}_{int(hdg)}.jpg"
        if _save_ok(target, crop):
            views.append(_view_row(photo, target, hdg, lat, lon))
    return views


def _render_flat(
    session: requests.Session,
    photos: Sequence[MapillaryPhoto],
    lat: float,
    lon: float,
    out_dir: Path,
    headings: Sequence[float],
) -> list[dict[str, Any]]:
    loaded: dict[str, Image.Image | None] = {}
    views: list[dict[str, Any]] = []
    for hdg in headings:
        chosen = min(
            photos,
            key=lambda p: (_heading_delta(p.heading or 0.0, float(hdg)), distance_m(lat, lon, p.lat, p.lon)),
        )
        if chosen.photo_id not in loaded:
            try:
                loaded[chosen.photo_id] = _fetch_image(session, chosen.url)
            except (requests.RequestException, StreetApiError):
                loaded[chosen.photo_id] = None
        img = loaded[chosen.photo_id]
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", chosen.photo_id)[:24] or "img"
        target = out_dir / f"mapillary_{stem}_{int(hdg)}.jpg"
        if img is not None and _save_ok(target, img):
            views.append(_view_row(chosen, target, hdg, lat, lon))
    return views


def _collect_tile_photos(
    session: requests.Session,
    tiles: Sequence[tuple[float, float, float, float]],
    token: str,
) -> list[MapillaryPhoto]:
    seen: set[str] = set()
    photos: list[MapillaryPhoto] = []
    last_err: Exception | None = None
    succeeded = 0
    for tile in tiles:
        try:
            batch = _fetch_tile_images(session, tile, token, limit=40)
        except requests.HTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if status in (401, 403):
                raise StreetApiError(f"Mapillary auth failed (HTTP {status})") from exc
            last_err = exc
            continue
        except (requests.RequestException, ValueError, TypeError) as exc:
            last_err = exc
            continue
        succeeded += 1
        for photo in batch:
            if photo.photo_id and photo.photo_id not in seen:
                seen.add(photo.photo_id)
                photos.append(photo)
    if succeeded == 0 and last_err is not None:
        raise StreetApiError(f"Mapillary tile queries failed: {last_err}") from last_err
    return photos


def fetch_mapillary_views(
    session: requests.Session,
    lat: float,
    lon: float,
    out_dir: Path,
    headings: Sequence[float],
    radius_m: float,
    *,
    token: str | None = None,
    pitch: float = 0.0,
    fov: float = 90.0,
) -> list[dict[str, Any]]:
    """Fetch street views from Mapillary Graph API v4 (no-op if no token)."""
    tok = resolve_token(token)
    if not tok:
        return []
    tiles = tile_bbox(bbox_from_radius(lat, lon, radius_m))[:9]
    photos = _collect_tile_photos(session, tiles, tok)
    if not photos:
        return []
    photos.sort(key=lambda p: distance_m(lat, lon, p.lat, p.lon))
    out_dir.mkdir(parents=True, exist_ok=True)
    pano = next((p for p in photos if p.is_pano), None)
    if pano is not None:
        return _render_pano(session, pano, lat, lon, out_dir, headings, pitch, fov)
    return _render_flat(session, photos, lat, lon, out_dir, headings)


def fetch_mapillary_features(
    session: requests.Session,
    lat: float,
    lon: float,
    radius_m: float = 150.0,
    *,
    object_values: Sequence[str] | None = None,
    token: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query Mapillary detected street-furniture features (signs, bollards, poles)."""
    tok = resolve_token(token)
    if not tok:
        return []
    tiles = tile_bbox(bbox_from_radius(lat, lon, radius_m))[:9]
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tile in tiles:
        params: dict[str, str] = {
            "fields": FEATURE_FIELDS,
            "bbox": ",".join(f"{c:.6f}" for c in tile),
            "limit": str(limit),
        }
        if object_values:
            params["object_values"] = ",".join(object_values)
        reply = session.get(
            FEATURES_URL,
            params=params,
            headers={"Authorization": f"OAuth {tok}"},
            timeout=TIMEOUT,
        )
        reply.raise_for_status()
        data = reply.json().get("data") or []
        for row in data:
            if not isinstance(row, dict):
                continue
            fid = str(row.get("id") or "")
            coords = _extract_coords(row)
            if not fid or fid in seen or coords is None:
                continue
            seen.add(fid)
            out.append(
                {
                    "id": fid,
                    "object_value": str(row.get("object_value") or ""),
                    "lat": coords[0],
                    "lon": coords[1],
                    "distance_m": round(distance_m(lat, lon, coords[0], coords[1]), 1),
                }
            )
    out.sort(key=lambda item: item["distance_m"])
    return out
