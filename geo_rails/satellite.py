"""Esri / Google Satellite 3x3 tile stitcher with optional pin/heading overlay.

Network I/O is injected so grid math and fallback logic stay testable offline.
Blank or 404 tiles at z19 fall back to z18 instead of shipping a hole or an empty
square; provider selection changes only the tile URL template.
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests

from ._offstreet_safe import safe_get

TILE_URLS = {
    "esri": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/{z}/{y}/{x}"
    ),
    "google": "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
}
TILE_URL = TILE_URLS["esri"]
USER_AGENT = (
    "geo-rails/0.1 (satellite verification; contact: local operator) Python-urllib"
)
TILE_SIZE = 256
GRID = 3
MIN_STD = 1.5
FETCH_TIMEOUT = 20.0


class SatelliteError(RuntimeError):
    """Every zoom level failed or the stitched raster was unusable."""


@dataclass(frozen=True)
class SatResult:
    lat: float
    lon: float
    zoom: int
    requested_zoom: int
    path: str
    annotated_path: str
    width: int
    height: int
    stddev: float
    latency_s: float
    fallback: bool


@dataclass(frozen=True)
class GridTile:
    x: int
    y: int
    z: int
    url: str
    image: np.ndarray


Fetcher = Callable[[str, float], bytes]


def tile_url(provider: str, zoom: int, x: int, y: int) -> str:
    """Build a provider tile URL; reject unknown providers before any I/O."""
    template = TILE_URLS.get(provider)
    if template is None:
        raise ValueError(f"unknown satellite provider: {provider!r}")
    if not 0 <= zoom <= 20:
        raise ValueError(f"zoom must be in 0..20: {zoom}")
    limit = 2**zoom
    if not (0 <= x < limit and 0 <= y < limit):
        raise ValueError(f"tile {x},{y} outside z{zoom}")
    return template.format(z=zoom, x=x, y=y)


def _validate(lat: float, lon: float, zoom: int) -> None:
    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError(f"lat/lon must be finite: {lat},{lon}")
    if not -85.05112878 <= lat <= 85.05112878:
        raise ValueError(f"lat outside web-mercator range: {lat}")
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"lon out of range: {lon}")
    if not 0 <= zoom <= 20:
        raise ValueError(f"zoom must be in 0..20: {zoom}")


def tile_xy(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """Fractional Web-Mercator tile coordinates (x east, y south)."""
    _validate(lat, lon, zoom)
    n = 2.0**zoom
    x = (lon + 180.0) / 360.0 * n
    sin_lat = math.sin(math.radians(lat))
    y = (0.5 - math.log((1 + sin_lat) / (1 - sin_lat)) / (4 * math.pi)) * n
    return x, y


def grid_spec(
    lat: float, lon: float, zoom: int
) -> tuple[int, int, list[tuple[int, int]]]:
    """Return the centre tile and the 3x3 (x, y) order around it, clamped to the world."""
    xf, yf = tile_xy(lat, lon, zoom)
    limit = 2**zoom - 1
    cx, cy = int(xf), int(yf)
    coords = [
        (min(limit, max(0, cx + dx)), min(limit, max(0, cy + dy)))
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
    ]
    return cx, cy, coords


def http_get(url: str, timeout: float = FETCH_TIMEOUT) -> bytes:
    try:
        with requests.Session() as http:
            _, body = safe_get(http, url, headers={"User-Agent": USER_AGENT}, timeout=timeout, max_bytes=10 * 1024 * 1024)
            return body
    except (requests.RequestException, ValueError, OSError) as exc:
        raise SatelliteError(f"tile fetch failed: {exc}") from exc


def _decode_tile(body: bytes, url: str) -> np.ndarray:
    block = np.frombuffer(body, dtype=np.uint8)
    image = cv2.imdecode(block, cv2.IMREAD_COLOR)
    if image is None or image.shape[0] != TILE_SIZE or image.shape[1] != TILE_SIZE:
        raise SatelliteError(f"tile is not a {TILE_SIZE}px image: {url}")
    return image


def _fetch_grid(
    lat: float,
    lon: float,
    zoom: int,
    provider: str,
    fetch: Fetcher,
    timeout: float,
) -> tuple[np.ndarray, int, int, list[GridTile]]:
    cx, cy, coords = grid_spec(lat, lon, zoom)
    tiles: list[GridTile] = []
    for x, y in coords:
        url = tile_url(provider, zoom, x, y)
        image = _decode_tile(fetch(url, timeout), url)
        tiles.append(GridTile(x, y, zoom, url, image))
    rows = [
        np.hstack([t.image for t in tiles[i * GRID : (i + 1) * GRID]])
        for i in range(GRID)
    ]
    return np.vstack(rows), cx, cy, tiles


def _raster_stddev(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray))


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise SatelliteError(f"PNG encode failed: {path}")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".png", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded.tobytes())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def centre_pixel(
    lat: float, lon: float, zoom: int, cx: int, cy: int
) -> tuple[int, int]:
    """Pixel of (lat, lon) inside the 3x3 stitched raster."""
    xf, yf = tile_xy(lat, lon, zoom)
    px = int(round((xf - (cx - 1)) * TILE_SIZE))
    py = int(round((yf - (cy - 1)) * TILE_SIZE))
    return px, py


def annotate(
    clean: np.ndarray, lat: float, lon: float, zoom: int, heading: float | None
) -> np.ndarray:
    """Circle the exact coordinate; a heading arrow points in camera bearing."""
    marked = clean.copy()
    cx, cy, _coords = grid_spec(lat, lon, zoom)
    px, py = centre_pixel(lat, lon, zoom, cx, cy)
    cv2.circle(marked, (px, py), 11, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(marked, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)
    if heading is not None:
        if not math.isfinite(heading):
            raise ValueError("heading must be finite")
        angle = math.radians(float(heading) % 360.0)
        tip = (
            int(px + 70 * math.sin(angle)),
            int(py - 70 * math.cos(angle)),
        )
        cv2.arrowedLine(
            marked, (px, py), tip, (0, 255, 0), 3, cv2.LINE_AA, tipLength=0.22
        )
    cv2.putText(
        marked,
        f"{lat:.5f},{lon:.5f} z{zoom}",
        (8, marked.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return marked


def _safe_name(lat: float, lon: float) -> str:
    return f"{lat:.6f}_{lon:.6f}".replace("-", "m").replace(".", "p")


def _stitch_level(
    lat: float,
    lon: float,
    root: Path,
    heading: float | None,
    level: int,
    is_fallback: bool,
    fallback_zoom: int,
    provider: str,
    timeout: float,
    fetch: Fetcher,
    started: float,
) -> SatResult:
    clean, cx, cy, _tiles = _fetch_grid(lat, lon, level, provider, fetch, timeout)
    stddev = _raster_stddev(clean)
    if stddev < MIN_STD:
        raise SatelliteError(f"z{level} tiles are blank (stddev={stddev:.2f})")
    name = _safe_name(lat, lon)
    clean_path = root / f"sat_{name}_z{level}.png"
    marked_path = root / f"sat_{name}_z{level}_annotated.png"
    write_png(clean_path, clean)
    write_png(marked_path, annotate(clean, lat, lon, level, heading))
    height, width = clean.shape[:2]
    return SatResult(
        lat,
        lon,
        level,
        fallback_zoom,
        str(clean_path),
        str(marked_path),
        width,
        height,
        round(stddev, 3),
        round(time.monotonic() - started, 3),
        is_fallback,
    )


def stitch_satellite(
    lat: float,
    lon: float,
    out_dir: str | os.PathLike[str],
    *,
    heading: float | None = None,
    zoom: int = 19,
    fallback_zoom: int = 18,
    provider: str = "esri",
    timeout: float = FETCH_TIMEOUT,
    fetch: Fetcher = http_get,
) -> SatResult:
    started = time.monotonic()
    tile_url(provider, zoom, 0, 0)  # validate provider before the fallback loop
    root = Path(out_dir)
    attempts = [(zoom, False)]
    if fallback_zoom != zoom:
        attempts.append((fallback_zoom, True))
    last_error: Exception | None = None
    for level, is_fallback in attempts:
        try:
            return _stitch_level(
                lat,
                lon,
                root,
                heading,
                level,
                is_fallback,
                zoom,
                provider,
                timeout,
                fetch,
                started,
            )
        except SatelliteError as exc:
            last_error = exc
    raise SatelliteError(f"satellite stitch failed: {last_error}")
