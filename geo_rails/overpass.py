"""Probe Overpass mirrors with one real spatial-cluster query.

Pure parsing is split from HTTP so failure modes are testable without network.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import requests

BBOX = (51.58, -0.08, 51.59, -0.06)  # London slice: south, west, north, east
UA = "geo-rails-check/1.0 (one-off Overpass capability test; contact shattradingle@users.noreply.github.com)"

MIRRORS = (
    ("kumi", "https://overpass.kumi.systems/api/interpreter"),
    ("mail.ru", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"),
    ("private.coffee", "https://overpass.private.coffee/api/interpreter"),
    ("osm.fr", "https://overpass.openstreetmap.fr/api/interpreter"),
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


def main() -> int:
    results = probe_all()
    print(format_table(results))
    print(f"\nquery={build_query()}")
    for r in results:
        print(f"{r.name}: {'PASS' if r.ok else 'FAIL'} {r.url}")
    return 0 if any(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
