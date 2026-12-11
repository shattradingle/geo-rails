"""Untrusted dataset-row boundary: HF rows in, validated ``BenchItem`` out.

Pure parsing only (no network, no disk): every dataset shape we pull from is
normalised here so the puller never touches a raw mapping twice.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

LAT_KEYS = ("gt_lat", "lat", "latitude", "Latitude", "LAT")
LON_KEYS = ("gt_lon", "lon", "lng", "longitude", "Longitude", "LON")
ID_KEYS = ("id", "image_id", "uid", "sample_id", "name")
IMG_KEYS = ("image", "preview", "raw_image_path", "img", "image_path",
            "file_name", "filename", "path")
TAG_KEYS = ("tags", "region", "country", "city", "stratum", "continent", "location")
PATH_IN_IMAGE = ("path", "filename", "file_name", "src", "url")
META_KEYS = ("metadata", "meta", "geo")
# GeoVistaBench stores its centre as [lon, lat]; the *_latlon spellings invert it.
LONLAT_KEYS = ("center_lonlat", "lonlat")
LATLON_KEYS = ("center_latlon", "latlon")
STRATUM_KEYS = ("region", "stratum", "continent")


@dataclass(frozen=True)
class BenchItem:
    id: str
    image_ref: str
    lat: float
    lon: float
    tags: tuple[str, ...]
    stratum: str
    image_bytes: bytes = b""


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _ranged(value: float, name: str, low: float, high: float) -> float:
    if not low <= value <= high:
        raise ValueError(f"{name} out of range: {value}")
    return value


def _first_number(raw: Mapping[str, Any], keys: Sequence[str], name: str,
                  low: float, high: float) -> float | None:
    for key in keys:
        if raw.get(key) is not None:
            return _ranged(_finite(raw[key], name), name, low, high)
    return None


def _parse_mapping(value: Any, name: str) -> Mapping[str, Any] | None:
    """Decode one embedded JSON-object column, which HF stores as a string."""
    if isinstance(value, Mapping):
        return value
    if not isinstance(value, str) or not value.strip().startswith("{"):
        return None
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is not valid JSON: {exc}") from exc
    if not isinstance(decoded, Mapping):
        raise TypeError(f"{name} must decode to a JSON object")
    return decoded


def _nested_meta(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in META_KEYS:
        if key in raw:
            meta = _parse_mapping(raw[key], key)
            if meta is not None:
                return meta
    return {}


def _pair(value: Any, name: str) -> tuple[float, float] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name} is not a JSON pair: {exc}") from exc
    if isinstance(value, bytes) or not isinstance(value, Sequence) or len(value) < 2:
        return None
    return _finite(value[0], name), _finite(value[1], name)


def _lonlat_pair(meta: Mapping[str, Any]) -> tuple[float, float] | None:
    for key in (*LONLAT_KEYS, *LATLON_KEYS):
        pair = _pair(meta.get(key), key)
        if pair is None:
            continue
        first, second = pair
        lat, lon = (second, first) if key in LONLAT_KEYS else (first, second)
        return (_ranged(lat, "gt_lat", -90.0, 90.0),
                _ranged(lon, "gt_lon", -180.0, 180.0))
    return None


def _coords(raw: Mapping[str, Any]) -> tuple[float, float]:
    """Flat columns win; otherwise read one embedded metadata JSON object."""
    lat = _first_number(raw, LAT_KEYS, "gt_lat", -90.0, 90.0)
    lon = _first_number(raw, LON_KEYS, "gt_lon", -180.0, 180.0)
    if lat is not None and lon is not None:
        return lat, lon
    meta = _nested_meta(raw)
    pair = _lonlat_pair(meta)
    if pair is not None:
        return pair
    if lat is None:
        lat = _first_number(meta, LAT_KEYS, "gt_lat", -90.0, 90.0)
    if lon is None:
        lon = _first_number(meta, LON_KEYS, "gt_lon", -180.0, 180.0)
    if lat is None or lon is None:
        raise ValueError("row has no gt_lat/gt_lon")
    return lat, lon


def _ident(raw: Mapping[str, Any], fallback: str) -> str:
    for key in ID_KEYS:
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()[:120]
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
    return fallback


def _image_value(value: Any) -> tuple[str, bytes]:
    """One image column: path text, raw bytes, or HF ``Image`` {bytes, path} dict."""
    if isinstance(value, str) and value.strip():
        return value.strip(), b""
    if isinstance(value, bytes) and value:
        return "", value
    if isinstance(value, Mapping):
        blob = value.get("bytes")
        if isinstance(blob, bytes) and blob:
            return "", blob
        for inner in PATH_IN_IMAGE:
            ref = value.get(inner)
            if isinstance(ref, str) and ref.strip():
                return ref.strip(), b""
    return "", b""


def _image_ref(raw: Mapping[str, Any]) -> tuple[str, bytes]:
    for key in IMG_KEYS:
        ref, blob = _image_value(raw.get(key))
        if ref or blob:
            return ref, blob
    raise ValueError("row has no image reference")


def _tag(value: Any) -> str:
    return "_".join(str(value).strip().lower().split()) if value else ""


def _collect_tags(holder: Mapping[str, Any]) -> list[str]:
    found: list[str] = []
    for key in TAG_KEYS:
        value = holder.get(key)
        if isinstance(value, str):
            candidates = [value]
        elif isinstance(value, list):
            candidates = [item for item in value if isinstance(item, str)]
        else:
            candidates = []
        found.extend(tag for tag in (_tag(item) for item in candidates) if tag)
    return found


def _tags(raw: Mapping[str, Any], meta: Mapping[str, Any],
          stratum: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys([stratum, *_collect_tags(raw), *_collect_tags(meta)]))


def _geo_stratum(lat: float, lon: float) -> str:
    return f"lat{int(lat // 30) * 30:+03d}_lon{int(lon // 60) * 60:+04d}"


def _stratum(raw: Mapping[str, Any], meta: Mapping[str, Any],
             lat: float, lon: float) -> str:
    for holder in (raw, meta):
        for key in STRATUM_KEYS:
            tag = _tag(holder.get(key))
            if tag:
                return tag
    return _geo_stratum(lat, lon)


def parse_item(raw: Mapping[str, Any], *, source: str, fallback_id: str) -> BenchItem:
    """Parse one untrusted dataset row; anything missing or out of bounds fails."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"{source}: row must be an object, got {type(raw).__name__}")
    lat, lon = _coords(raw)
    ref, blob = _image_ref(raw)
    meta = _nested_meta(raw)
    stratum = _stratum(raw, meta, lat, lon)
    return BenchItem(_ident(raw, fallback_id), ref, lat, lon,
                     _tags(raw, meta, stratum), stratum, blob)
