"""Overpass / OSM 0.6 network fetch for the facade sun filter.

Mirrors are tried in order and the OSM 0.6 ``/api/0.6/map`` endpoint is the last
resort when every Overpass mirror is down.  All fetches go through the shared
``safe_get`` rail, so redirects, private hosts and oversized bodies are rejected.
The request shape lives in :class:`FacadeQuery` and is validated here, before any
socket is opened.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlencode

import requests

from ._facade_geom import METERS_PER_DEG_LAT, METERS_PER_DEG_LON, FacadeQuery
from ._offstreet_safe import GEO_HEADERS, safe_float, safe_get, validate_geo
from .facade_filter import filter_building_facades

OVERPASS_MAX_BYTES = 8 * 1024 * 1024
OVERPASS_MIRRORS = (
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
)
OSM_MAP_URL = "https://api.openstreetmap.org/api/0.6/map"


def _bbox(lat: float, lon: float, radius_m: float) -> tuple[float, float, float, float]:
    dlat = radius_m / METERS_PER_DEG_LAT
    dlon = radius_m / (METERS_PER_DEG_LON * max(0.01, math.cos(math.radians(lat))))
    return lat - dlat, lon - dlon, lat + dlat, lon + dlon


def _overpass_query(bbox: tuple[float, float, float, float]) -> str:
    south, west, north, east = bbox
    return f"[out:json][timeout:25];way({south},{west},{north},{east})[building];out geom;"


def _json_elements(payload: object) -> list[object]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"Overpass payload is not an object: {type(payload).__name__}")
    elements = payload.get("elements")
    if not isinstance(elements, list):
        raise TypeError("Overpass payload has no elements list")
    return elements


def _xml_elements(raw: bytes) -> list[object]:
    """Parse the OSM 0.6 map XML fallback into the way-doc shape Overpass returns."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"OSM map response is not XML: {exc}") from exc
    nodes = {
        node.get("id"): (safe_float(node.get("lat")), safe_float(node.get("lon")))
        for node in root.findall("node")
    }
    elements: list[object] = []
    for way in root.findall("way"):
        geometry = [
            {"lat": nodes[ref][0], "lon": nodes[ref][1]}
            for ref in (child.get("ref") for child in way.findall("nd"))
            if ref in nodes and None not in nodes[ref]
        ]
        tags = {tag.get("k"): tag.get("v") for tag in way.findall("tag")}
        element: dict[str, Any] = {"type": "way", "geometry": geometry, "tags": tags}
        osm_id = safe_float(way.get("id"))
        # An id-less way is left to the parser's unique negative sentinel.
        if osm_id is not None:
            element["id"] = int(osm_id)
        elements.append(element)
    return elements


def _overpass_elements(
    client: requests.Session, lat: float, lon: float, radius_m: float,
    timeout: float, failures: list[str],
) -> tuple[list[object], str]:
    for mirror in OVERPASS_MIRRORS:
        query = _overpass_query(_bbox(lat, lon, radius_m))
        try:
            _response, raw = safe_get(
                client, f"{mirror}?{urlencode({'data': query})}",
                headers=GEO_HEADERS, timeout=timeout, max_bytes=OVERPASS_MAX_BYTES,
            )
            elements = _json_elements(json.loads(raw))
        except (OSError, ValueError, requests.RequestException) as exc:
            failures.append(f"{mirror}: {type(exc).__name__}: {exc}")
            continue
        if elements:
            return elements, mirror
    return [], ""


def _osm_map_elements(
    client: requests.Session, lat: float, lon: float, radius_m: float, timeout: float,
) -> list[object]:
    south, west, north, east = _bbox(lat, lon, radius_m)
    _response, raw = safe_get(
        client, f"{OSM_MAP_URL}?bbox={west},{south},{east},{north}",
        headers=GEO_HEADERS, timeout=timeout, max_bytes=OVERPASS_MAX_BYTES,
    )
    return _xml_elements(raw)


def _checked_query(query: FacadeQuery) -> FacadeQuery:
    """Validate a caller's request at the boundary; bad shapes fail before I/O."""
    if not isinstance(query, FacadeQuery):
        raise TypeError(f"expected a FacadeQuery, got {type(query).__name__}")
    if isinstance(query.radius_m, bool) or not isinstance(query.radius_m, int):
        raise TypeError(f"radius_m must be an integer: {query.radius_m!r}")
    if not 20 <= query.radius_m <= 2000:
        raise ValueError(f"radius_m must be in [20, 2000]: {query.radius_m}")
    if not math.isfinite(query.timeout) or query.timeout <= 0.0:
        raise ValueError(f"timeout must be positive: {query.timeout}")
    for name, value in (("sun_az_deg", query.sun_az_deg), ("sun_el_deg", query.sun_el_deg)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{name} must be numeric: {value!r}")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite: {value!r}")
    validate_geo(query.lat, query.lon, float(query.radius_m))
    return query


def query_facade_sun_candidates(
    query: FacadeQuery, *, session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch OSM buildings near a point and return sunlit facade candidates."""
    request = _checked_query(query)
    client = session or requests.Session()
    failures: list[str] = []
    try:
        elements, source = _overpass_elements(
            client, request.lat, request.lon, request.radius_m, request.timeout, failures)
        if not elements:
            try:
                elements = _osm_map_elements(
                    client, request.lat, request.lon, request.radius_m, request.timeout)
            except (OSError, ValueError, requests.RequestException) as exc:
                failures.append(f"{OSM_MAP_URL}: {type(exc).__name__}: {exc}")
                raise RuntimeError(
                    "facade fetch failed on every Overpass mirror and OSM 0.6: "
                    + "; ".join(failures)
                ) from exc
            source = OSM_MAP_URL
    finally:
        if session is None:
            client.close()
    facades = filter_building_facades(
        elements, request.target_normals, request.sun_az_deg, request.min_edge_m,
        request.max_results, sun_el_deg=request.sun_el_deg,
        ref_point=(request.lat, request.lon), radius_m=float(request.radius_m),
    )
    return {
        "lat": request.lat, "lon": request.lon, "radius_m": request.radius_m,
        "source": source, "elements": len(elements), "facades": facades,
        "occluded_count": sum(1 for row in facades if row["occluded"]),
        "failures": failures,
    }
