"""Regional street-level router (7 extra streetlevel nets) and GSV historical Time-Machine."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

from ._lookaround import _validate_lens
from ._offstreet_safe import safe_float, safe_output_path, safe_stem, validate_geo
from ._street_errors import StreetApiError
from ._street_render import _save_ok, equirect_to_perspective
from .geo_math import distance_m

GLOBAL_PROVIDERS = frozenset({"streetside", "yandex", "mapy", "kakao", "naver", "baidu", "ja"})
_CUBEMAP_PROVIDERS = frozenset({"streetside", "naver", "ja"})
_WINTER_MONTHS = frozenset({11, 12, 1, 2, 3})


def regional_sources(lat: float, lon: float) -> tuple[str, ...]:
    """Return ordered street-level sources tailored to the coordinate's coverage region."""
    validate_geo(lat, lon)
    if 33.0 <= lat <= 38.7 and 124.5 <= lon <= 131.0:
        return ("naver", "kakao", "gsv", "lookaround", "commons")
    if 18.0 <= lat <= 53.6 and 73.5 <= lon <= 135.1:
        return ("baidu", "gsv", "panoramax", "commons")
    if 63.2 <= lat <= 66.7 and -24.6 <= lon <= -13.4:
        return ("ja", "gsv", "lookaround", "commons")
    if 47.7 <= lat <= 51.1 and 12.0 <= lon <= 22.6:
        return ("gsv", "mapy", "lookaround", "panoramax", "commons")
    if (35.8 <= lat <= 42.2 and 26.0 <= lon <= 45.0) or (41.0 <= lat <= 75.0 and 27.0 <= lon <= 180.0):
        return ("yandex", "gsv", "kartaview", "commons")
    if 49.8 <= lat <= 60.9 and -8.7 <= lon <= 1.8:
        return ("gsv", "lookaround", "streetside", "panoramax", "mapillary", "kartaview", "geograph", "commons")
    return ("gsv", "lookaround", "streetside", "panoramax", "mapillary", "kartaview", "commons")


def _load_provider(name: str) -> Any:
    try:
        return __import__(f"streetlevel.{name}", fromlist=["*"])
    except ImportError as exc:
        raise StreetApiError(f"streetlevel.{name} unavailable: {exc}") from exc


def _find_provider_pano(mod: Any, provider: str, lat: float, lon: float, radius_m: float) -> Any:
    if provider in {"streetside", "kakao"}:
        rad = max(10, int(min(radius_m, 250.0)))
        panos = mod.find_panoramas(lat, lon, radius=rad) or []
        valid = [
            (distance_m(lat, lon, plat, plon), p)
            for p in panos
            if (plat := safe_float(getattr(p, "lat", None))) is not None
            and (plon := safe_float(getattr(p, "lon", None))) is not None
        ]
        return min(valid, key=lambda pair: pair[0])[1] if valid else None
    if provider in {"mapy", "ja"}:
        return mod.find_panorama(lat, lon, radius=max(10, int(min(radius_m, 300.0))))
    return mod.find_panorama(lat, lon)


def _fetch_raw_pano(mod: Any, provider: str, pano: Any) -> Any:
    if provider in _CUBEMAP_PROVIDERS:
        try:
            from streetlevel.util import CubemapStitchingMethod
            stitch = CubemapStitchingMethod.NONE
        except ImportError:
            stitch = 0
        zoom = 2 if provider == "streetside" else (1 if provider == "naver" else 0)
        return mod.get_panorama(pano, zoom=zoom, stitching_method=stitch)
    zoom = 0 if provider == "yandex" else (2 if provider in {"mapy", "kakao"} else 2)
    return mod.get_panorama(pano, zoom=zoom)


def _save_cubemap_faces(
    faces: Sequence[Image.Image], provider: str, pano: Any, root: Path,
    headings: Sequence[float], origin: tuple[float, float],
) -> list[dict[str, Any]]:
    raw_lat, raw_lon = safe_float(getattr(pano, "lat", None)), safe_float(getattr(pano, "lon", None))
    plat = origin[0] if raw_lat is None else raw_lat
    plon = origin[1] if raw_lon is None else raw_lon
    dist = round(distance_m(origin[0], origin[1], plat, plon), 2)
    pid = safe_stem(getattr(pano, "id", "pano"), 24, "pano")
    date_val = getattr(pano, "date", None)
    date_str = str(date_val)[:10] if date_val is not None else None
    side_faces = list(faces[:4])
    views: list[dict[str, Any]] = []
    for idx, face in enumerate(side_faces):
        hdg = float(headings[idx]) if idx < len(headings) else float(idx * 90)
        target = safe_output_path(root, f"{provider}_{pid}_{idx}.jpg")
        if isinstance(face, Image.Image) and _save_ok(target, face.convert("RGB")):
            views.append({
                "source": provider, "path": str(target), "lat": plat, "lon": plon,
                "heading": hdg, "panoid": str(getattr(pano, "id", pid)),
                "date": date_str, "distance_m": dist, "status": "ok",
            })
    return views


def fetch_provider_views(
    provider: str, lat: float, lon: float, out_dir: str | Path,
    headings: Sequence[float] = (0, 90, 180, 270), radius_m: float = 80.0,
    *, pitch: float = 0.0, fov: float = 90.0,
) -> list[dict[str, Any]]:
    """Fetch street-level views from any supported global streetlevel provider."""
    validate_geo(lat, lon, radius_m)
    bearings = _validate_lens(headings, pitch, fov)
    if provider not in GLOBAL_PROVIDERS:
        raise ValueError(f"unsupported global provider: {provider!r}")
    mod = _load_provider(provider)
    try:
        pano = _find_provider_pano(mod, provider, lat, lon, radius_m)
    except (requests.RequestException, OSError, RuntimeError, ValueError, TypeError) as exc:
        raise StreetApiError(f"{provider} lookup failed: {exc}") from exc
    if pano is None:
        return []
    plat = safe_float(getattr(pano, "lat", None))
    plon = safe_float(getattr(pano, "lon", None))
    if plat is None or plon is None or distance_m(lat, lon, plat, plon) > max(radius_m, 150.0):
        return []
    try:
        raw = _fetch_raw_pano(mod, provider, pano)
    except (requests.RequestException, OSError, RuntimeError, ValueError, TypeError) as exc:
        raise StreetApiError(f"{provider} panorama fetch failed: {exc}") from exc
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    if isinstance(raw, list):
        return _save_cubemap_faces(raw, provider, pano, root, bearings, (lat, lon))
    if not isinstance(raw, Image.Image):
        return []
    arr = np.asarray(raw.convert("RGB"))
    base_hdg = math.degrees(safe_float(getattr(pano, "heading", 0.0)) or 0.0)
    dist = round(distance_m(lat, lon, plat, plon), 2)
    pid = safe_stem(getattr(pano, "id", "pano"), 24, "pano")
    date_val = getattr(pano, "date", None)
    date_str = str(date_val)[:10] if date_val is not None else None
    views: list[dict[str, Any]] = []
    for idx, hdg in enumerate(bearings):
        yaw = (float(hdg) - base_hdg) % 360.0
        rendered = Image.fromarray(equirect_to_perspective(arr, yaw, fov, -pitch))
        target = safe_output_path(root, f"{provider}_{pid}_{int(hdg)}_{idx}.jpg")
        if _save_ok(target, rendered):
            views.append({
                "source": provider, "path": str(target), "lat": plat, "lon": plon,
                "heading": float(hdg), "panoid": str(getattr(pano, "id", pid)),
                "date": date_str, "distance_m": dist, "status": "ok",
            })
    return views


def _date_tuple(raw: Any) -> tuple[int, int]:
    if raw is None:
        return (0, 0)
    year = safe_float(getattr(raw, "year", None))
    month = safe_float(getattr(raw, "month", None))
    if year is not None:
        return (int(year), int(month or 0))
    return (0, 0)


def _select_historical(hist: Sequence[Any], max_dates: int, prefer_winter: bool) -> list[Any]:
    scored = []
    for item in hist:
        if not getattr(item, "id", None):
            continue
        yr, mo = _date_tuple(getattr(item, "date", None))
        is_winter = 1 if (prefer_winter and mo in _WINTER_MONTHS) else 0
        scored.append((-is_winter, -yr, item))
    scored.sort(key=lambda row: (row[0], row[1]))
    chosen: list[Any] = []
    overflow: list[Any] = []
    seen_years: set[int] = set()
    for _, neg_yr, item in scored:
        yr = -neg_yr
        if yr and yr in seen_years:
            overflow.append(item)
            continue
        seen_years.add(yr)
        chosen.append(item)
        if len(chosen) >= max_dates:
            return chosen
    return (chosen + overflow)[:max_dates]


def fetch_gsv_historical_views(
    lat: float, lon: float, out_dir: str | Path,
    headings: Sequence[float] = (0, 90, 180, 270), radius_m: float = 60.0,
    *, max_dates: int = 3, prefer_winter: bool = True, pitch: float = 0.0, fov: float = 90.0,
) -> list[dict[str, Any]]:
    """Fetch older Google Street View capture dates (winter/pre-scaffolding time machine)."""
    validate_geo(lat, lon, radius_m)
    if max_dates <= 0:
        return []
    from . import street_api
    sv = _load_provider("streetview")
    try:
        latest = sv.find_panorama(lat, lon, radius=max(10, int(min(radius_m, 250.0))))
    except (requests.RequestException, OSError, RuntimeError, ValueError, TypeError) as exc:
        raise StreetApiError(f"GSV historical lookup failed: {exc}") from exc
    hist = list(getattr(latest, "historical", None) or ()) if latest is not None else []
    if not hist:
        return []
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    out: list[dict[str, Any]] = []
    bearings = _validate_lens(headings, pitch, fov)
    for item in _select_historical(hist, max_dates, prefer_winter):
        yr, mo = _date_tuple(getattr(item, "date", None))
        date_str = f"{yr:04d}-{mo:02d}" if yr and mo else (f"{yr:04d}" if yr else None)
        ilat, ilon = safe_float(getattr(item, "lat", None)), safe_float(getattr(item, "lon", None))
        llat, llon = safe_float(getattr(latest, "lat", None)), safe_float(getattr(latest, "lon", None))
        plat = ilat if ilat is not None else (llat if llat is not None else lat)
        plon = ilon if ilon is not None else (llon if llon is not None else lon)
        meta = street_api.GsvMeta(str(item.id), plat, plon, None, date_str)
        got = street_api.fetch_gsv_pano_views(
            session, meta, root, bearings, origin=(lat, lon), pitch=pitch, fov=fov,
        )
        out.extend({**view.__dict__, "source": "gsv_hist"} for view in got)
    return out
