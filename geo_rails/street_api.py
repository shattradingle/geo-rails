"""Direct-HTTP street imagery (Google, Panoramax, KartaView); no browser or key."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, make_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

from ._gsv_coverage import coverage_available, ggpht_headers, ggpht_url
from ._street_errors import StreetApiError
from ._street_render import (
    DEFAULT_H,
    DEFAULT_W,
    TIMEOUT,
    _fetch_image,
    _image_ok,
    _save_ok,
    equirect_to_perspective,
    zoom_center,
)
from .geo_math import distance_m

GSV_GRPC_URL = "https://maps.googleapis.com/$rpc/google.internal.maps.mapsjs.v1.MapsJsInternalService/SingleImageSearch"
GSV_THUMB_URL = (
    "https://streetviewpixels-pa.googleapis.com/v1/thumbnail"
    "?panoid={panoid}&cb_client=maps_sv.tactile&w={w}&h={h}"
    "&yaw={yaw:.1f}&pitch={pitch:.1f}&thumbfov={fov:.0f}"
)
GSV_HEADERS = {
    "Origin": "https://www.google.com",
    "Referer": "https://www.google.com/",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
}
PANORAMAX_URL = "https://api.panoramax.xyz/api/search"
KARTAVIEW_URL = "https://api.kartaview.org/2.0/photo/"
KARTAVIEW_STORAGE = "https://storage.openstreetcam.org/files/photo/"
GsvMeta = make_dataclass("GsvMeta", [("panoid", str), ("lat", float), ("lon", float), ("heading", float | None), ("date", str | None)], frozen=True)
PanoPhoto = make_dataclass("PanoPhoto", [("photo_id", str), ("lat", float), ("lon", float), ("heading", float | None), ("url", str), ("equirect", bool)], frozen=True)
KartaPhoto = make_dataclass("KartaPhoto", [("photo_id", str), ("lat", float), ("lon", float), ("heading", float | None), ("url", str)], frozen=True)
StreetView = make_dataclass("StreetView", [("source", str), ("path", str), ("lat", float), ("lon", float), ("heading", float), ("panoid", str | None), ("date", str | None), ("distance_m", float), ("status", str)], frozen=True)
def _validate(lat: float, lon: float, radius_m: float) -> None:
    if isinstance(lat, bool) or isinstance(lon, bool) or isinstance(radius_m, bool):
        raise TypeError("lat/lon/radius_m must be numeric, not bool")
    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError(f"lat/lon must be finite: {lat},{lon}")
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        raise ValueError(f"lat/lon out of range: {lat},{lon}")
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError(f"radius_m must be positive: {radius_m}")
def _clean_headings(headings: Any) -> list[float]:
    cleaned = [round(float(value) % 360.0, 6) for value in headings]
    if any(not math.isfinite(heading) for heading in cleaned):
        raise ValueError(f"heading must be finite: {headings}")
    return list(dict.fromkeys(cleaned))
def _heading_delta(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)
def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
def _gsv_payload(text: str) -> Any:
    body = text.strip()
    if not body:
        raise ValueError("empty GSV reply")
    if body.startswith(")]}'"):
        body = body.partition("\n")[2] or ""
    if not body.startswith(("[", "{")):
        start, end = body.find("("), body.rfind(")")
        if start < 0 or end <= start:
            raise ValueError(f"unrecognised GSV payload: {body[:120]}")
        body = body[start + 1 : end]
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid GSV JSON: {body[:120]}") from exc
def _gsv_date(value: Any) -> str | None:
    if not isinstance(value, list) or not value or (year := _number(value[0])) is None:
        return None
    month = _number(value[1]) if len(value) > 1 else None
    return f"{int(year):04d}-{int(month):02d}" if month is not None else f"{int(year):04d}"
def parse_gsv_metadata(text: str) -> GsvMeta | None:
    payload = _gsv_payload(text)
    if not isinstance(payload, list) or len(payload) < 2:
        raise ValueError("GSV payload is not an array with a result body")
    body = payload[1]
    if body is None:
        return None
    try:
        panoid = str(body[1][1])
        location = body[5][0][1]
        lat, lon = float(location[0][2]), float(location[0][3])
        heading = _number(location[2][0]) if len(location) > 2 and location[2] else None
    except (IndexError, TypeError, ValueError, KeyError) as exc:
        raise ValueError("GSV result body has an unexpected shape") from exc
    try:
        date = _gsv_date(body[6][7])
    except (IndexError, TypeError):
        date = None
    return GsvMeta(panoid, lat, lon, heading, date)
def _grpc_query(lat: float, lon: float, radius_m: float) -> str:
    return json.dumps([
        ["apiv3"], [[None, None, lat, lon], radius_m],
        [None, ["en", "US"], None, None, None, None, None, None, [2], None, None],
        [[1, 2, 3, 4, 8, 6]]])
def _fetch_gsv_meta(session: requests.Session, lat: float, lon: float, radius_m: float) -> GsvMeta | None:
    headers = {**GSV_HEADERS, "Content-Type": "application/json+protobuf", "X-User-Agent": "grpc-web-javascript/0.1"}
    grpc = session.post(GSV_GRPC_URL, data=_grpc_query(lat, lon, radius_m), headers=headers, timeout=TIMEOUT)
    grpc.raise_for_status()
    return parse_gsv_metadata(grpc.text)
def _tilt_suffix(pitch: float, fov: float) -> str:
    if (pitch, fov) == (0.0, 90.0):
        return ""
    return f"_p{pitch:.0f}_f{fov:.0f}"


def _view(source: str, target: Path, lat: float, lon: float, heading: float, photo_id: str | None, date: str | None, query: tuple[float, float]) -> StreetView:
    distance = distance_m(query[0], query[1], lat, lon)
    return StreetView(source, str(target), lat, lon, heading, photo_id, date, distance, "ok")
def resolve_gsv(session: requests.Session, lat: float, lon: float, radius_m: float) -> GsvMeta | None:
    """Coverage pre-check, then metadata; None means no usable panorama."""
    if coverage_available(session, lat, lon) is False:
        return None
    return _fetch_gsv_meta(session, lat, lon, radius_m)
def _gsv_image(session: requests.Session, meta: GsvMeta, heading: float, pitch: float = 0.0, fov: float = 90.0) -> Image.Image | None:
    try:
        image = _fetch_image(session, GSV_THUMB_URL.format(
            panoid=meta.panoid, w=DEFAULT_W, h=DEFAULT_H, yaw=heading, pitch=pitch, fov=fov), GSV_HEADERS)
        if _image_ok(image):
            return image
    except (requests.RequestException, StreetApiError):
        pass  # thumbnail host 403/blank: try the legacy ggpht tile below
    try:
        fallback = _fetch_image(session, ggpht_url(meta.lat, meta.lon, heading, DEFAULT_W, DEFAULT_H, pitch=pitch), ggpht_headers())
    except (requests.RequestException, StreetApiError):
        return None
    return zoom_center(fallback, fov)
def fetch_gsv_pano_views(session: requests.Session, meta: GsvMeta, out_dir: Path, headings: list[float], seen_panoids: set[str] | None = None, origin: tuple[float, float] | None = None, *, pitch: float = 0.0, fov: float = 90.0) -> list[StreetView]:
    """Render one panorama; a shared seen set dedupes adjacent pins on the same pano."""
    if seen_panoids is not None:
        if meta.panoid in seen_panoids:
            return []
        seen_panoids.add(meta.panoid)
    views: list[StreetView] = []
    suffix = _tilt_suffix(pitch, fov)
    for heading in headings:
        image = _gsv_image(session, meta, heading, pitch, fov)
        target = out_dir / f"gsv_{meta.panoid}_{int(heading)}{suffix}.jpg"
        if image is not None and _save_ok(target, image):
            views.append(_view("gsv", target, meta.lat, meta.lon, heading, meta.panoid, meta.date, origin or (meta.lat, meta.lon)))
    return views
def _ggpht_views(session: requests.Session, lat: float, lon: float, out_dir: Path, headings: list[float], *, pitch: float = 0.0, fov: float = 90.0) -> list[StreetView]:
    """Legacy cbk thumbnails keep the GSV rail alive when the RPC changes shape."""
    views: list[StreetView] = []
    suffix = _tilt_suffix(pitch, fov)
    for heading in headings:
        try:
            image = _fetch_image(session, ggpht_url(lat, lon, heading, DEFAULT_W, DEFAULT_H, pitch=pitch), ggpht_headers())
        except (requests.RequestException, StreetApiError):
            continue
        target = out_dir / f"ggpht_{int(heading)}{suffix}.jpg"
        if _save_ok(target, zoom_center(image, fov)):
            views.append(_view("gsv", target, lat, lon, heading, None, None, (lat, lon)))
    return views
def fetch_gsv_views(session: requests.Session, lat: float, lon: float, out_dir: Path, headings: list[float], radius_m: float, *, pitch: float = 0.0, fov: float = 90.0) -> list[StreetView]:
    try:
        meta = resolve_gsv(session, lat, lon, radius_m)
    except (requests.RequestException, ValueError) as exc:
        views = _ggpht_views(session, lat, lon, out_dir, headings, pitch=pitch, fov=fov)
        if views:
            return views
        raise StreetApiError(f"GSV metadata and cbk fallback failed: {exc}") from exc
    if meta is None:
        return _ggpht_views(session, lat, lon, out_dir, headings, pitch=pitch, fov=fov)
    return fetch_gsv_pano_views(session, meta, out_dir, headings, origin=(lat, lon), pitch=pitch, fov=fov)
def _panoramax_bbox(lat: float, lon: float, radius_m: float) -> str:
    span = radius_m / 110_574.0, radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 0.01))
    return f"{lon - span[1]},{lat - span[0]},{lon + span[1]},{lat + span[0]}"
def _pano_feature(feature: Any) -> PanoPhoto | None:
    if not isinstance(feature, dict):
        return None
    geometry, props, assets = feature.get("geometry"), feature.get("properties") or {}, feature.get("assets") or {}
    if not isinstance(geometry, dict) or not isinstance(props, dict):
        return None
    coords, asset = geometry.get("coordinates"), assets.get("sd") or assets.get("thumb")
    if not isinstance(coords, list) or len(coords) < 2 or not isinstance(asset, dict):
        return None
    url, lat, lon = asset.get("href"), _number(coords[1]), _number(coords[0])
    if not isinstance(url, str) or not url or lat is None or lon is None:
        return None
    interior = props.get("pers:interior_orientation") or {}
    heading = _number(interior.get("heading")) if isinstance(interior, dict) else None
    heading = heading if heading is not None else _number(props.get("view:azimuth"))
    fov = _number(props.get("field_of_view"))
    if fov is None and isinstance(interior, dict):
        fov = _number(interior.get("field_of_view"))
    width, height = _number(asset.get("width")) or _number(props.get("width")), _number(asset.get("height")) or _number(props.get("height"))
    equirect = (fov is not None and fov >= 300) or bool(width and height and width / height >= 1.9)
    return PanoPhoto(str(feature.get("id") or url), lat, lon, heading, url, equirect)
def parse_panoramax(payload: Any) -> list[PanoPhoto]:
    if not isinstance(payload, dict):
        raise TypeError("Panoramax reply is not an object")
    features = payload.get("features") or []
    if not isinstance(features, list):
        raise TypeError("Panoramax features is not a list")
    photos = (_pano_feature(feature) for feature in features)
    return [photo for photo in photos if photo is not None]
def _fetch_panoramax_photos(session: requests.Session, lat: float, lon: float, radius_m: float) -> list[PanoPhoto]:
    reply = session.get(PANORAMAX_URL, params={"bbox": _panoramax_bbox(lat, lon, radius_m), "limit": 100}, timeout=TIMEOUT)
    reply.raise_for_status()
    return parse_panoramax(reply.json())
def _pano_equirect_views(session: requests.Session, lat: float, lon: float, out_dir: Path, headings: list[float], photo: PanoPhoto, *, pitch: float = 0.0, fov: float = 90.0) -> list[StreetView]:
    try:
        source = _fetch_image(session, photo.url)
    except (requests.RequestException, StreetApiError):
        return []
    if not _image_ok(source):
        return []
    array, views = np.asarray(source), []
    suffix = _tilt_suffix(pitch, fov)
    for heading in headings:
        crop = Image.fromarray(equirect_to_perspective(array, heading, fov, pitch))
        target = out_dir / f"panoramax_{photo.photo_id[:24]}_{int(heading)}{suffix}.jpg"
        if _save_ok(target, crop):
            views.append(_view("panoramax", target, photo.lat, photo.lon, heading, photo.photo_id, None, (lat, lon)))
    return views
def _pick_flat_views(session: requests.Session, source: str, lat: float, lon: float, out_dir: Path, headings: list[float], photos: Sequence[PanoPhoto | KartaPhoto], *, sanitize_id: bool = False) -> list[StreetView]:
    loaded: dict[str, Image.Image | None] = {}
    views: list[StreetView] = []
    for heading in headings:
        chosen = min(photos, key=lambda p: (_heading_delta(p.heading or 0.0, heading), distance_m(lat, lon, p.lat, p.lon)))
        if chosen.photo_id not in loaded:
            try:
                loaded[chosen.photo_id] = _fetch_image(session, chosen.url)
            except (requests.RequestException, StreetApiError):
                loaded[chosen.photo_id] = None
        image = loaded[chosen.photo_id]
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", chosen.photo_id)[:32] if sanitize_id else chosen.photo_id[:24]
        target = out_dir / f"{source}_{stem}_{int(heading)}.jpg"
        if image is not None and _save_ok(target, image):
            views.append(_view(source, target, chosen.lat, chosen.lon, heading, chosen.photo_id, None, (lat, lon)))
    return views


def _pano_flat_views(session: requests.Session, lat: float, lon: float, out_dir: Path, headings: list[float], photos: list[PanoPhoto]) -> list[StreetView]:
    return _pick_flat_views(session, "panoramax", lat, lon, out_dir, headings, photos)
def fetch_panoramax_views(session: requests.Session, lat: float, lon: float, out_dir: Path, headings: list[float], radius_m: float, *, pitch: float = 0.0, fov: float = 90.0) -> list[StreetView]:
    photos = _fetch_panoramax_photos(session, lat, lon, radius_m)
    if not photos:
        return []
    photos.sort(key=lambda p: distance_m(lat, lon, p.lat, p.lon))
    equirect = next((p for p in photos if p.equirect), None)
    if equirect is not None:
        # Match GSV pitch sign (negative tilts upward) before equirect math (+ tilts up).
        return _pano_equirect_views(session, lat, lon, out_dir, headings, equirect, pitch=-pitch, fov=fov)
    return _pano_flat_views(session, lat, lon, out_dir, headings, photos)
def _kartaview_url(path: str) -> str:
    clean = None if path.startswith(("http://", "https://")) else path.lstrip("/")
    return path if clean is None else ("https://storage.openstreetcam.org/" + clean if clean.startswith("files/photo/") else KARTAVIEW_STORAGE + clean)
def parse_kartaview(payload: Any) -> list[KartaPhoto]:
    if not isinstance(payload, dict):
        raise TypeError("KartaView reply is not an object")
    result = payload.get("result")
    entries = result.get("data") if isinstance(result, dict) else None
    if not isinstance(entries, list):
        return []
    photos: list[KartaPhoto] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        lat, lon = _number(entry.get("lat")), _number(entry.get("lng"))
        path = entry.get("filepathLTh") or entry.get("filepath") or entry.get("filepathTh")
        if lat is None or lon is None or not isinstance(path, str) or not path:
            continue
        photo_id = str(entry.get("id") or Path(path).stem)
        photos.append(KartaPhoto(photo_id, lat, lon, _number(entry.get("heading")), _kartaview_url(path)))
    return photos
KARTAVIEW_MAX_RADIUS_M = 500
def _fetch_kartaview_photos(session: requests.Session, lat: float, lon: float, radius_m: float) -> list[KartaPhoto]:
    clamped = max(1, min(int(radius_m), KARTAVIEW_MAX_RADIUS_M))
    reply = session.get(KARTAVIEW_URL, params={"lat": lat, "lng": lon, "radius": clamped}, timeout=TIMEOUT)
    reply.raise_for_status()
    return parse_kartaview(reply.json())
def fetch_kartaview_views(session: requests.Session, lat: float, lon: float, out_dir: Path, headings: list[float], radius_m: float) -> list[StreetView]:
    photos = _fetch_kartaview_photos(session, lat, lon, radius_m)
    if not photos:
        return []
    photos.sort(key=lambda p: distance_m(lat, lon, p.lat, p.lon))
    return _pick_flat_views(session, "kartaview", lat, lon, out_dir, headings, photos, sanitize_id=True)
def _dispatch_source(source: str, http: requests.Session, lat: float, lon: float, root: Path, bearings: list[float], radius_m: float, lens: dict[str, float]) -> list[dict[str, Any]]:
    if source in {"lookaround", "geograph", "commons"}:
        from . import offstreet
        if source == "lookaround":
            return offstreet.fetch_lookaround_views(lat, lon, root, headings=bearings, radius_m=radius_m, **lens)
        fn = offstreet.fetch_geograph_views if source == "geograph" else offstreet.fetch_commons_geo_views
        return fn(lat, lon, root, radius_m=radius_m, max_views=len(bearings), session=http)
    if source in {"streetside", "yandex", "mapy", "kakao", "naver", "baidu", "ja"}:
        from . import global_street
        return global_street.fetch_provider_views(source, lat, lon, root, headings=bearings, radius_m=radius_m, **lens)
    if source == "mapillary":
        from . import mapillary
        return mapillary.fetch_mapillary_views(http, lat, lon, root, bearings, radius_m, **lens)
    fetcher = {"gsv": fetch_gsv_views, "panoramax": fetch_panoramax_views, "kartaview": fetch_kartaview_views}.get(source)
    if fetcher is None:
        raise ValueError(f"unknown street view source: {source}")
    views = fetcher(http, lat, lon, root, bearings, radius_m, **lens) if (lens and source != "kartaview") else fetcher(http, lat, lon, root, bearings, radius_m)
    return [asdict(view) for view in views]

_VALID_SOURCES = frozenset({"gsv", "panoramax", "kartaview", "mapillary", "lookaround", "geograph", "commons", "streetside", "yandex", "mapy", "kakao", "naver", "baidu", "ja"})
def fetch_street_views(lat: float, lon: float, out_dir: str | os.PathLike[str], headings: tuple[float, ...] = (0, 90, 180, 270), sources: tuple[str, ...] = ("gsv", "panoramax", "mapillary", "kartaview"), radius_m: float = 60, session: requests.Session | None = None, *, pitch: float = 0.0, fov: float = 90.0) -> list[dict[str, Any]]:
    """Try sources in order and return the first one that yields usable views."""
    _validate(lat, lon, radius_m)
    if not (math.isfinite(pitch) and -90.0 <= pitch <= 90.0):
        raise ValueError(f"pitch must be finite and within +/-90: {pitch}")
    if not (math.isfinite(fov) and 10.0 <= fov <= 150.0):
        raise ValueError(f"fov must be finite and within 10..150: {fov}")
    lens = {} if (pitch, fov) == (0.0, 90.0) else {"pitch": pitch, "fov": fov}
    bearings = _clean_headings(headings)
    if not bearings:
        raise ValueError("headings must not be empty")
    if tuple(sources) == ("auto",):
        from . import global_street
        sources = global_street.regional_sources(lat, lon)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    http = session or requests.Session()
    for source in sources:
        if source not in _VALID_SOURCES:
            raise ValueError(f"unknown street view source: {source}")
        try:
            got = _dispatch_source(source, http, lat, lon, root, bearings, radius_m, lens)
        except (requests.RequestException, ValueError, StreetApiError, OSError) as exc:
            if source == sources[-1]:
                raise StreetApiError(f"{source} failed: {exc}") from exc
            continue
        if got:
            return got
    return []
