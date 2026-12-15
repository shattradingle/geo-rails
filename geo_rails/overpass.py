"""Probe Overpass mirrors with one real spatial-cluster query.

Pure parsing is split from HTTP so failure modes are testable without network.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import requests

BBOX = (51.58, -0.08, 51.59, -0.06)  # London slice: south, west, north, east
UA = "geo-rails-check/1.0 (Overpass capability test; https://github.com/shattradingle/geo-rails)"

# Probed live 2026-12-12. overpass.openstreetmap.fr answers HTTP 500 "this
# service is only available to white-listed usages" (dropped: it can never serve
# a request), kumi/private.coffee answer 200 with a broken-db XML error (kept as
# last resort, they report cleanly through OverpassParseError). osm.ch is left
# out on purpose: it holds a Swiss-only extract, so elsewhere it returns an empty
# candidate set instead of an error, which reads as "nothing here".
OSM_DE = "https://overpass-api.de/api/interpreter"
MIRRORS = (
    ("osm.de", OSM_DE),
    ("mail.ru", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"),
    ("kumi", "https://overpass.kumi.systems/api/interpreter"),
    ("private.coffee", "https://overpass.private.coffee/api/interpreter"),
)


class OverpassParseError(ValueError):
    """Response was HTTP 200 but not the count payload we asked for."""


@dataclass(frozen=True)
class Counts:
    nodes: int
    ways: int
    relations: int
    total: int


@dataclass(frozen=True)
class EndpointResult:
    name: str
    url: str
    ok: bool
    http_status: int | None
    latency_s: float | None
    counts: Counts | None
    body_bytes: int
    error: str | None


def build_query(bbox: tuple[float, float, float, float] = BBOX) -> str:
    s, w, n, e = bbox
    box = f"{s},{w},{n},{e}"
    return (
        "[out:json][timeout:25];"
        f"(way({box})[highway=residential];"
        f"node({box})[natural=tree];"
        f"way({box})[natural=water];"
        ");out count;"
    )


def parse_counts(payload: bytes) -> Counts:
    try:
        doc = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise OverpassParseError(f"not JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise OverpassParseError("top level is not an object")
    elements = doc.get("elements")
    if not isinstance(elements, list) or not elements:
        raise OverpassParseError("missing elements list")
    count = next(
        (e for e in elements if isinstance(e, dict) and e.get("type") == "count"), None
    )
    if count is None:
        raise OverpassParseError("no count element")
    tags = count.get("tags")
    if not isinstance(tags, dict):
        raise OverpassParseError("count has no tags")
    try:
        return Counts(
            nodes=int(tags["nodes"]),
            ways=int(tags["ways"]),
            relations=int(tags["relations"]),
            total=int(tags["total"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise OverpassParseError(f"bad count tags: {exc}") from exc


Fetch = Callable[[str, str, float], tuple[int, bytes, float]]


def http_fetch(url: str, query: str, timeout: float) -> tuple[int, bytes, float]:
    started = time.monotonic()
    resp = requests.get(
        url, params={"data": query}, headers={"User-Agent": UA}, timeout=(5, timeout)
    )
    return resp.status_code, resp.content, time.monotonic() - started


def probe_endpoint(
    name: str,
    url: str,
    query: str,
    timeout: float = 90.0,
    fetch: Fetch = http_fetch,
) -> EndpointResult:
    try:
        status, body, elapsed = fetch(url, query, timeout)
    except requests.Timeout:
        return EndpointResult(
            name, url, False, None, timeout, None, 0, f"timeout>{timeout:.0f}s"
        )
    except requests.RequestException as exc:
        return EndpointResult(name, url, False, None, None, None, 0, type(exc).__name__)
    if status != 200:
        snippet = body[:120].decode("utf-8", "replace").replace("\n", " ").strip()
        return EndpointResult(
            name,
            url,
            False,
            status,
            elapsed,
            None,
            len(body),
            f"HTTP {status}: {snippet}",
        )
    try:
        counts = parse_counts(body)
    except OverpassParseError as exc:
        return EndpointResult(
            name, url, False, status, elapsed, None, len(body), str(exc)
        )
    return EndpointResult(name, url, True, status, elapsed, counts, len(body), None)


def probe_all(
    mirrors: Sequence[tuple[str, str]] = MIRRORS,
    timeout: float = 90.0,
    fetch: Fetch = http_fetch,
) -> list[EndpointResult]:
    query = build_query()
    return [probe_endpoint(name, url, query, timeout, fetch) for name, url in mirrors]


def format_table(results: Sequence[EndpointResult]) -> str:
    rows = ["name            status  lat(s)  nodes  ways  total  note"]
    for r in results:
        counts = r.counts or Counts(0, 0, 0, 0)
        status = str(r.http_status) if r.http_status else "---"
        lat = f"{r.latency_s:.2f}" if r.latency_s is not None else "---"
        note = r.error or ""
        rows.append(
            f"{r.name:<15} {status:>6}  {lat:>6}  {counts.nodes:>5}  {counts.ways:>4}  {counts.total:>5}  {note}"
        )
    return "\n".join(rows)


@dataclass(frozen=True)
class Candidate:
    osm_type: str
    osm_id: int
    lat: float
    lon: float
    tags: tuple[tuple[str, str], ...] = ()

    @property
    def label(self) -> str:
        return dict(self.tags).get("name", f"{self.osm_type}/{self.osm_id}")


def build_tag_query(
    bbox: tuple[float, float, float, float], tags: Sequence[tuple[str, str]]
) -> str:
    if not tags:
        raise ValueError("at least one OSM tag is required")
    s, w, n, e = bbox
    if not (-90 <= s < n <= 90 and -180 <= w < e <= 180):
        raise ValueError(f"invalid bbox: {bbox}")
    box = f"{s},{w},{n},{e}"
    clauses: list[str] = []
    for key, value in tags:
        if not key or '"' in key or '"' in value or "\\" in key + value:
            raise ValueError(f"unsafe OSM tag: {key}={value}")
        clauses.append(f'nwr["{key}"="{value}"]({box});')
    return f"[out:json][timeout:25];({''.join(clauses)});out center 200;"


def _coords(element: dict[str, object]) -> tuple[float, float] | None:
    if "lat" in element and "lon" in element:
        lat, lon = element.get("lat"), element.get("lon")
    else:
        center = element.get("center")
        if not isinstance(center, dict):
            return None
        lat, lon = center.get("lat"), center.get("lon")
    if isinstance(lat, bool) or isinstance(lon, bool):
        return None
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        return None
    return float(lat), float(lon)


def parse_candidates(payload: bytes) -> tuple[Candidate, ...]:
    """Strict at the JSON boundary; incomplete elements are skipped, not invented."""
    try:
        doc = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise OverpassParseError(f"not JSON: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("elements"), list):
        raise OverpassParseError("missing elements list")
    found: list[Candidate] = []
    for element in doc["elements"]:
        if not isinstance(element, dict) or element.get("type") not in {
            "node",
            "way",
            "relation",
        }:
            continue
        coords = _coords(element)
        osm_id = element.get("id")
        if coords is None or isinstance(osm_id, bool) or not isinstance(osm_id, int):
            continue
        raw_tags = element.get("tags")
        tags = (
            tuple(sorted((str(k), str(v)) for k, v in raw_tags.items()))
            if isinstance(raw_tags, dict)
            else ()
        )
        found.append(Candidate(str(element["type"]), osm_id, *coords, tags))
    return tuple(found)


def _distance_m(lat: float, lon: float, center_lat: float, center_lon: float) -> float:
    dx = (lon - center_lon) * 111_320 * math.cos(math.radians(center_lat))
    dy = (lat - center_lat) * 110_574
    return math.hypot(dx, dy)


def rank_candidates(
    candidates: Sequence[Candidate],
    bbox: tuple[float, float, float, float],
    limit: int = 8,
) -> tuple[Candidate, ...]:
    if limit < 1:
        raise ValueError("limit must be >= 1")
    s, w, n, e = bbox
    center_lat, center_lon = (s + n) / 2, (w + e) / 2
    ranked = sorted(
        candidates,
        key=lambda c: (_distance_m(c.lat, c.lon, center_lat, center_lon), c.osm_id),
    )
    return tuple(ranked[:limit])


def _fetch_one(
    url: str, query: str, timeout: float, fetch: Fetch,
) -> bytes:
    try:
        status, body, _ = fetch(url, query, timeout)
    except requests.Timeout as exc:
        raise TimeoutError(f"overpass timed out after {timeout}s") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"overpass request failed: {type(exc).__name__}") from exc
    if status != 200:
        snippet = body[:160].decode("utf-8", "replace").replace("\n", " ")
        raise RuntimeError(f"overpass HTTP {status}: {snippet}")
    return body


def fetch_candidates(
    bbox: tuple[float, float, float, float],
    tags: Sequence[tuple[str, str]],
    limit: int = 8,
    url: str | None = None,
    timeout: float = 60.0,
    fetch: Fetch = http_fetch,
) -> tuple[Candidate, ...]:
    query = build_tag_query(bbox, tags)
    endpoints = (url,) if url is not None else tuple(m_url for _, m_url in MIRRORS)
    errors: list[str] = []
    timeouts = 0
    for endpoint in endpoints:
        try:
            body = _fetch_one(endpoint, query, timeout, fetch)
            return rank_candidates(parse_candidates(body), bbox, limit)
        except TimeoutError as exc:
            timeouts += 1
            errors.append(f"{endpoint}: {exc}")
        except (RuntimeError, OverpassParseError) as exc:
            errors.append(f"{endpoint}: {exc}")
    if endpoints and timeouts == len(endpoints):
        raise TimeoutError(f"overpass timed out after {timeout}s on every mirror")
    detail = "; ".join(errors) or "no mirrors configured"
    raise RuntimeError(f"overpass mirrors failed: {detail}")


def main() -> int:
    results = probe_all()
    print(format_table(results))
    print(f"\nquery={build_query()}")
    for r in results:
        print(f"{r.name}: {'PASS' if r.ok else 'FAIL'} {r.url}")
    return 0 if any(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
