"""Overpass ``around:`` spatial-cluster queries -> typed pins with road bearings.

Mirrors come from :mod:`geo_rails.overpass` so there is one ordered, probed list.
Pure query building, response parsing and cluster scoring are split from HTTP so
every failure mode is unit-tested without a network.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import requests

from .geo_math import bearing_between, distance_m
from .overpass import MIRRORS as _MIRRORS

PRIMARY = _MIRRORS[0][1]
FALLBACK = _MIRRORS[1][1]
DEFAULT_ENDPOINTS = tuple(url for _, url in _MIRRORS)
UA = "geo-rails-check/1.0 (spatial cluster query; https://github.com/shattradingle/geo-rails)"
MAX_RADIUS_M = 500.0
# A merged hypothesis cluster's centroid can sit in water, a field or a courtyard
# while its members are on covered streets, so member coords need a deduped sweep.
MEMBER_DEDUPE_KM = 0.04
MAX_MEMBER_PROBES = 3
_TAG_RE = re.compile(r"^[A-Za-z0-9_:.-]+$")
_ALLOWED_TYPES = {"node", "way", "relation"}


class ClusterParseError(ValueError):
    """HTTP 200 but the payload is not the Overpass JSON shape we asked for."""


@dataclass(frozen=True)
class Tag:
    key: str
    value: str | None = None

    def matches(self, tags: tuple[tuple[str, str], ...]) -> bool:
        found = dict(tags).get(self.key)
        return found is not None and (self.value is None or found == self.value)


@dataclass(frozen=True)
class Nearby:
    tag: Tag
    radius_m: float | None = None


@dataclass(frozen=True)
class OsmFeature:
    osm_type: str
    osm_id: int
    lat: float
    lon: float
    tags: tuple[tuple[str, str], ...]
    geometry: tuple[tuple[float, float], ...] = ()

    @property
    def label(self) -> str:
        return dict(self.tags).get("name", f"{self.osm_type}/{self.osm_id}")

    @property
    def points(self) -> tuple[tuple[float, float], ...]:
        return self.geometry or ((self.lat, self.lon),)


@dataclass(frozen=True)
class ClusterPin:
    osm_type: str
    osm_id: int
    lat: float
    lon: float
    bearing_deg: float
    tags: tuple[tuple[str, str], ...]
    tightness_m: float
    matched: tuple[str, ...]

    @property
    def label(self) -> str:
        return dict(self.tags).get("name", f"{self.osm_type}/{self.osm_id}")


@dataclass(frozen=True)
class ClusterReply:
    pins: tuple[ClusterPin, ...]
    endpoint: str
    latency_s: float


Fetch = Callable[[str, str, float], tuple[int, bytes, float]]


def _checked_tag(tag: Tag, *, named: str) -> str:
    if not _TAG_RE.match(tag.key):
        raise ValueError(f"{named} key is unsafe: {tag.key!r}")
    if tag.value is not None and (
        not tag.value or '"' in tag.value or "\\" in tag.value
    ):
        raise ValueError(f"{named} value is unsafe: {tag.value!r}")
    return f'["{tag.key}"="{tag.value}"]' if tag.value else f'["{tag.key}"]'


def _checked_bbox(bbox: tuple[float, float, float, float]) -> str:
    s, w, n, e = bbox
    if not (-90 <= s < n <= 90 and -180 <= w < e <= 180):
        raise ValueError(f"invalid bbox: {bbox}")
    return f"{s},{w},{n},{e}"


def build_cluster_query(
    bbox: tuple[float, float, float, float],
    anchor_tag: Tag,
    nearby_tags: Sequence[Nearby],
    radius_m: float = 50.0,
) -> str:
    if not nearby_tags:
        raise ValueError("at least one nearby tag is required")
    if not math.isfinite(radius_m) or not 0 < radius_m <= MAX_RADIUS_M:
        raise ValueError(f"radius_m must be in (0,{MAX_RADIUS_M}]: {radius_m}")
    box = _checked_bbox(bbox)
    anchor = _checked_tag(anchor_tag, named="anchor")
    parts = [
        f"[out:json][timeout:60];way{anchor}({box})->.anchors;",
        "(",
        ".anchors;",
    ]
    for near in nearby_tags:
        radius = radius_m if near.radius_m is None else near.radius_m
        if not math.isfinite(radius) or not 0 < radius <= MAX_RADIUS_M:
            raise ValueError(f"nearby radius out of range: {radius}")
        tag = _checked_tag(near.tag, named="nearby")
        parts.append(f"node(around.anchors:{radius:g}){tag};")
        parts.append(f"way(around.anchors:{radius:g}){tag};")
    parts.append(");out geom 3000;")
    return "".join(parts)


def _parse_points(raw: object) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw, list):
        return ()
    points: list[tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        lat, lon = item.get("lat"), item.get("lon")
        if isinstance(lat, bool) or isinstance(lon, bool):
            continue
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
            points.append((float(lat), float(lon)))
    return tuple(points)


def _midpoint(points: tuple[tuple[float, float], ...]) -> tuple[float, float]:
    lat = sum(p[0] for p in points) / len(points)
    lon = sum(p[1] for p in points) / len(points)
    return lat, lon


def _bearing(points: tuple[tuple[float, float], ...]) -> float:
    """Local tangent: the segment at the middle of the way, not first-to-last."""
    if len(points) < 2:
        return 0.0
    index = len(points) // 2
    return round(bearing_between(*points[index - 1], *points[index]), 1)


def parse_features(payload: bytes) -> tuple[OsmFeature, ...]:
    try:
        doc = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ClusterParseError(f"not JSON: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("elements"), list):
        raise ClusterParseError("missing elements list")
    features: list[OsmFeature] = []
    for element in doc["elements"]:
        if not isinstance(element, dict) or element.get("type") not in _ALLOWED_TYPES:
            continue
        osm_id = element.get("id")
        if isinstance(osm_id, bool) or not isinstance(osm_id, int):
            continue
        raw_tags = element.get("tags")
        tags = (
            tuple(sorted((str(k), str(v)) for k, v in raw_tags.items()))
            if isinstance(raw_tags, dict)
            else ()
        )
        geometry = _parse_points(element.get("geometry"))
        if geometry:
            lat, lon = _midpoint(geometry)
        else:
            lat, lon = element.get("lat"), element.get("lon")
            if isinstance(lat, bool) or isinstance(lon, bool):
                continue
            if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
                continue
            lat, lon = float(lat), float(lon)
        features.append(
            OsmFeature(
                str(element["type"]),
                osm_id,
                lat,
                lon,
                tags,
                geometry or ((lat, lon),),
            )
        )
    return tuple(features)


def _checked_point(lat: object, lon: object, named: str) -> tuple[float, float]:
    if isinstance(lat, bool) or isinstance(lon, bool):
        raise TypeError(f"{named} coordinate is not numeric")
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        raise TypeError(f"{named} coordinate is not numeric")
    number_lat, number_lon = float(lat), float(lon)
    if not (-90 <= number_lat <= 90 and -180 <= number_lon <= 180):
        raise ValueError(f"{named} coordinate out of range: {number_lat},{number_lon}")
    return number_lat, number_lon


def dedupe_member_points(
    centroid: tuple[float, float],
    members: Sequence[tuple[float, float]],
    *,
    min_km: float = MEMBER_DEDUPE_KM,
    cap: int = MAX_MEMBER_PROBES,
) -> tuple[tuple[float, float], ...]:
    """Member coords worth sweeping when the merged centroid has no street view.

    Weighted centroids of a fused hotspot cluster can land in open water or a
    field while the member predictions sit on covered roads.  Keep members that
    are neither the centroid nor duplicates of an already-kept member, highest
    weight first (callers pass members in weight order), capped for cost.
    """
    if cap < 1:
        raise ValueError(f"cap must be >= 1: {cap}")
    if not math.isfinite(min_km) or min_km < 0:
        raise ValueError(f"min_km must be finite and >= 0: {min_km}")
    centre_lat, centre_lon = _checked_point(*centroid, "centroid")
    radius_m = min_km * 1000.0
    kept: list[tuple[float, float]] = []
    for raw_lat, raw_lon in members:
        lat, lon = _checked_point(raw_lat, raw_lon, "member")
        if distance_m(lat, lon, centre_lat, centre_lon) <= radius_m:
            continue
        if any(distance_m(lat, lon, p_lat, p_lon) <= radius_m for p_lat, p_lon in kept):
            continue
        kept.append((lat, lon))
        if len(kept) >= cap:
            break
    return tuple(kept)


def _nearest_point(
    anchor: OsmFeature, other: OsmFeature
) -> tuple[float, tuple[float, float]]:
    best = (math.inf, anchor.points[0])
    for a_lat, a_lon in anchor.points:
        for b_lat, b_lon in other.points:
            dist = distance_m(a_lat, a_lon, b_lat, b_lon)
            if dist < best[0]:
                best = (dist, (a_lat, a_lon))
    return best


def _anchor_pin(
    anchor: OsmFeature,
    features: Sequence[OsmFeature],
    nearby_tags: Sequence[Nearby],
    radius_m: float,
) -> ClusterPin | None:
    distances: list[float] = []
    matched: list[str] = []
    pin_point = anchor.points[len(anchor.points) // 2]
    tightest = math.inf
    for near in nearby_tags:
        radius = radius_m if near.radius_m is None else near.radius_m
        closest: tuple[float, tuple[float, float]] | None = None
        for feature in features:
            if feature is anchor or not near.tag.matches(feature.tags):
                continue
            found = _nearest_point(anchor, feature)
            if closest is None or found[0] < closest[0]:
                closest = found
        # Every nearby tag is required; a missing one rejects the anchor.
        if closest is None or closest[0] > radius:
            return None
        distances.append(closest[0])
        matched.append(near.tag.key)
        if closest[0] < tightest:
            tightest = closest[0]
            pin_point = closest[1]
    return ClusterPin(
        anchor.osm_type,
        anchor.osm_id,
        round(pin_point[0], 7),
        round(pin_point[1], 7),
        _bearing(anchor.geometry),
        anchor.tags,
        round(sum(distances), 1),
        tuple(matched),
    )


def build_clusters(
    features: Sequence[OsmFeature],
    anchor_tag: Tag,
    nearby_tags: Sequence[Nearby],
    radius_m: float = 50.0,
    limit: int = 20,
) -> tuple[ClusterPin, ...]:
    if not 1 <= limit <= 100:
        raise ValueError("limit must be in 1..100")
    if not nearby_tags:
        raise ValueError("at least one nearby tag is required")
    anchors = [
        f for f in features if f.osm_type == "way" and anchor_tag.matches(f.tags)
    ]
    pins = [
        pin
        for anchor in anchors
        if (pin := _anchor_pin(anchor, features, nearby_tags, radius_m)) is not None
    ]
    pins.sort(key=lambda p: (p.tightness_m, p.osm_id))
    seen: set[tuple[str, int]] = set()
    deduped: list[ClusterPin] = []
    for pin in pins:
        key = (pin.osm_type, pin.osm_id)
        if key not in seen:
            seen.add(key)
            deduped.append(pin)
    return tuple(deduped[:limit])


def http_fetch(url: str, query: str, timeout: float) -> tuple[int, bytes, float]:
    started = time.monotonic()
    resp = requests.get(
        url, params={"data": query}, headers={"User-Agent": UA}, timeout=(5, timeout)
    )
    return resp.status_code, resp.content, time.monotonic() - started


def fetch_cluster(
    bbox: tuple[float, float, float, float],
    anchor_tag: Tag,
    nearby_tags: Sequence[Nearby],
    radius_m: float = 50.0,
    limit: int = 20,
    *,
    timeout: float = 90.0,
    endpoints: Sequence[str] = DEFAULT_ENDPOINTS,
    fetch: Fetch = http_fetch,
) -> ClusterReply:
    """Try mirrors in order; a mirror is only skipped on a real failure."""
    query = build_cluster_query(bbox, anchor_tag, nearby_tags, radius_m)
    failures: list[str] = []
    for url in endpoints:
        try:
            status, body, elapsed = fetch(url, query, timeout)
        except requests.Timeout:
            failures.append(f"{url}: timeout>{timeout:.0f}s")
            continue
        except requests.RequestException as exc:
            failures.append(f"{url}: {type(exc).__name__}")
            continue
        if status != 200:
            snippet = body[:160].decode("utf-8", "replace").replace("\n", " ").strip()
            failures.append(f"{url}: HTTP {status} {snippet}")
            continue
        try:
            features = parse_features(body)
        except ClusterParseError as exc:
            failures.append(f"{url}: {exc}")
            continue
        pins = build_clusters(features, anchor_tag, nearby_tags, radius_m, limit)
        return ClusterReply(pins, url, round(elapsed, 2))
    raise RuntimeError("overpass cluster failed: " + " | ".join(failures))
