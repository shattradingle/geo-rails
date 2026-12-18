"""Esri World Imagery Wayback historical satellite imagery & change detection.

Queries Esri's public Wayback release catalog (dating back to 2014, zero API key)
to fetch dated satellite snapshots for chronolocation, construction/demolition
verification, and matching older photos against period-accurate overhead imagery.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

from . import satellite

__all__ = [
    "WAYBACK_CONFIG_URL",
    "WaybackRelease",
    "compare_historical_tiles",
    "fetch_wayback_catalog",
    "fetch_wayback_timeline",
    "parse_wayback_catalog",
    "select_wayback_releases",
]

WAYBACK_CONFIG_URL = (
    "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
)
_DATE_RE = re.compile(r"(20\d{2}-\d{2}-\d{2})")
_UA = "geo-rails/0.15 (wayback historical satellite)"


@dataclass(frozen=True)
class WaybackRelease:
    release_id: str
    release_date: str
    title: str
    tile_url_template: str

    def url_for(self, zoom: int, x: int, y: int) -> str:
        return (
            self.tile_url_template
            .replace("{level}", str(zoom))
            .replace("{row}", str(y))
            .replace("{col}", str(x))
            .replace("{z}", str(zoom))
            .replace("{y}", str(y))
            .replace("{x}", str(x))
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "release_id": self.release_id,
            "release_date": self.release_date,
            "title": self.title,
            "tile_url_template": self.tile_url_template,
        }


def parse_wayback_catalog(payload: Any) -> list[WaybackRelease]:
    """Parse Esri waybackconfig.json into chronological WaybackRelease records."""
    if not isinstance(payload, dict):
        raise TypeError("wayback catalog payload must be a JSON object")
    releases: list[WaybackRelease] = []
    for release_id, entry in payload.items():
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("itemTitle") or "")
        tmpl = str(entry.get("itemURL") or "")
        if not tmpl or "{level}" not in tmpl and "{z}" not in tmpl:
            continue
        m = _DATE_RE.search(title)
        rel_date = m.group(1) if m else ""
        if not rel_date:
            continue
        releases.append(WaybackRelease(str(release_id), rel_date, title, tmpl))
    releases.sort(key=lambda r: r.release_date)
    return releases


def fetch_wayback_catalog(
    session: requests.Session | None = None, timeout: float = 15.0
) -> list[WaybackRelease]:
    """Download and parse the public Esri Wayback release catalog."""
    client = session or requests.Session()
    try:
        resp = client.get(WAYBACK_CONFIG_URL, headers={"User-Agent": _UA}, timeout=timeout)
        resp.raise_for_status()
        return parse_wayback_catalog(resp.json())
    finally:
        if session is None:
            client.close()


def select_wayback_releases(
    releases: Sequence[WaybackRelease],
    *,
    target_date: str | None = None,
    min_date: str | None = None,
    max_date: str | None = None,
    count: int = 4,
) -> list[WaybackRelease]:
    """Choose either nearest releases to target_date or evenly spaced history."""
    if count < 1:
        raise ValueError("count must be >= 1")
    filtered = [
        r for r in releases
        if (min_date is None or r.release_date >= min_date)
        and (max_date is None or r.release_date <= max_date)
    ]
    if not filtered:
        return []
    if target_date is not None:
        tgt = date.fromisoformat(target_date)
        ranked = sorted(
            filtered,
            key=lambda r: abs((date.fromisoformat(r.release_date) - tgt).days),
        )
        return ranked[:count]
    if len(filtered) <= count:
        return list(filtered)
    indices = np.linspace(0, len(filtered) - 1, count).round().astype(int)
    seen: set[int] = set()
    chosen: list[WaybackRelease] = []
    for idx in indices:
        i = int(idx)
        if i not in seen:
            seen.add(i)
            chosen.append(filtered[i])
    return chosen


def compare_historical_tiles(
    before_path: str | Path, after_path: str | Path
) -> dict[str, Any]:
    """Measure structural change between two aligned dated satellite composites."""
    im_a = cv2.imread(str(before_path), cv2.IMREAD_COLOR)
    im_b = cv2.imread(str(after_path), cv2.IMREAD_COLOR)
    if im_a is None or im_b is None:
        raise ValueError("cannot read historical satellite tiles")
    if im_a.shape != im_b.shape:
        im_b = cv2.resize(im_b, (im_a.shape[1], im_a.shape[0]))
    ga = cv2.cvtColor(im_a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(im_b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Normalize illumination before comparing structure so exposure shifts don't trigger false change.
    ga_n = (ga - float(ga.mean())) / max(float(ga.std()), 1.0)
    gb_n = (gb - float(gb.mean())) / max(float(gb.std()), 1.0)
    edge_a = cv2.Canny(cv2.GaussianBlur(ga.astype(np.uint8), (5, 5), 0), 50, 140) > 0
    edge_b = cv2.Canny(cv2.GaussianBlur(gb.astype(np.uint8), (5, 5), 0), 50, 140) > 0
    union = int(np.count_nonzero(edge_a | edge_b))
    edge_iou = float(np.count_nonzero(edge_a & edge_b)) / max(union, 1)
    diff_map = np.abs(ga_n - gb_n)
    changed_frac = float(np.mean(diff_map > 1.25))
    return {
        "changed_area_frac": round(changed_frac, 4),
        "edge_iou": round(edge_iou, 4),
        "mean_norm_diff": round(float(diff_map.mean()), 4),
        "significant_change": changed_frac >= 0.14 or (union > 200 and edge_iou < 0.35),
    }


def _stitch_release(
    release: WaybackRelease,
    lat: float,
    lon: float,
    zoom: int,
    fetcher: Callable[[str], bytes],
) -> np.ndarray:
    _cx, _cy, coords = satellite.grid_spec(lat, lon, zoom)
    canvas = np.zeros((satellite.GRID * satellite.TILE_SIZE, satellite.GRID * satellite.TILE_SIZE, 3), dtype=np.uint8)
    for idx, (tx, ty) in enumerate(coords):
        row, col = divmod(idx, satellite.GRID)
        raw = fetcher(release.url_for(zoom, tx, ty))
        arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise ValueError(f"undecodable Wayback tile for {release.release_date}")
        if arr.shape[:2] != (satellite.TILE_SIZE, satellite.TILE_SIZE):
            arr = cv2.resize(arr, (satellite.TILE_SIZE, satellite.TILE_SIZE))
        y0, x0 = row * satellite.TILE_SIZE, col * satellite.TILE_SIZE
        canvas[y0 : y0 + satellite.TILE_SIZE, x0 : x0 + satellite.TILE_SIZE] = arr
    return canvas


def _timeline_strip(panels: list[tuple[str, Path]], out_path: Path) -> Path:
    thumbs: list[Image.Image] = []
    for label, path in panels:
        with Image.open(path) as raw:
            im = raw.convert("RGB")
            im.thumbnail((320, 320), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(im)
            draw.rectangle((0, 0, im.width, 24), fill=(18, 18, 22))
            draw.text((8, 5), label, fill=(245, 245, 245))
            thumbs.append(im)
    total_w = sum(im.width for im in thumbs)
    max_h = max(im.height for im in thumbs)
    strip = Image.new("RGB", (total_w, max_h), (12, 12, 16))
    x = 0
    for im in thumbs:
        strip.paste(im, (x, 0))
        x += im.width
    strip.save(out_path, format="PNG")
    return out_path


def fetch_wayback_timeline(
    lat: float,
    lon: float,
    out_dir: str | Path,
    *,
    releases: Sequence[WaybackRelease] | None = None,
    zoom: int = 17,
    count: int = 4,
    target_date: str | None = None,
    session: requests.Session | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Fetch a dated sequence of Wayback satellite composites and compute change pairs."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError("lat/lon must be finite")
    client = session or requests.Session()
    try:
        catalog = list(releases) if releases is not None else fetch_wayback_catalog(client, timeout=timeout)
        chosen = select_wayback_releases(catalog, target_date=target_date, count=count)
        if not chosen:
            return {"count": 0, "snapshots": [], "changes": [], "strip_path": None}

        def _get(url: str) -> bytes:
            r = client.get(url, headers={"User-Agent": _UA}, timeout=timeout)
            r.raise_for_status()
            return r.content

        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        snaps: list[dict[str, Any]] = []
        panels: list[tuple[str, Path]] = []
        for rel in chosen:
            mosaic = _stitch_release(rel, lat, lon, zoom, _get)
            out_file = dest_dir / f"wayback_{rel.release_date}_z{zoom}.jpg"
            cv2.imwrite(str(out_file), mosaic, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            snaps.append({"release_id": rel.release_id, "date": rel.release_date, "path": str(out_file)})
            panels.append((rel.release_date, out_file))
    finally:
        if session is None:
            client.close()

    changes: list[dict[str, Any]] = []
    for a, b in zip(snaps, snaps[1:], strict=False):
        diff = compare_historical_tiles(a["path"], b["path"])
        changes.append({"from_date": a["date"], "to_date": b["date"], **diff})
    strip = _timeline_strip(panels, dest_dir / f"wayback_timeline_z{zoom}.png") if panels else None
    return {
        "count": len(snaps),
        "snapshots": snaps,
        "changes": changes,
        "strip_path": str(strip) if strip else None,
    }
