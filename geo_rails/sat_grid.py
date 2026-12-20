"""Labeled 4x4 Google-Sat mosaic for direct vision-model inspection.

One 1024 px image with A1..D4 badges lets a vision model reason about spatial
layout and then zoom into the winning cell, instead of scoring 25 CLIP crops on
CPU. Tile fetching is injected so mosaic math stays testable offline.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import satellite

TILE_SIZE = satellite.TILE_SIZE
TARGET_PX = 1024
MIN_ZOOM = 13
MAX_ZOOM = 18
MAX_TILES = 64
PROVIDERS = ("google", "esri")
Fetcher = Callable[[str, float], bytes]


class SatGridError(RuntimeError):
    """A tile failed or the stitched/cropped mosaic was unusable."""


@dataclass(frozen=True)
class GridCell:
    lat: float
    lon: float
    radius_m: float

    def to_dict(self) -> dict[str, float]:
        return {"lat": self.lat, "lon": self.lon, "radius_m": self.radius_m}


@dataclass(frozen=True)
class _Box:
    north: float
    south: float
    west: float
    east: float


def _validate(lat: float, lon: float, radius_m: float, grid_size: int) -> None:
    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError(f"lat/lon must be finite: {lat},{lon}")
    if not -85.0 <= lat <= 85.0 or not -180.0 <= lon <= 180.0:
        raise ValueError(f"lat/lon out of range: {lat},{lon}")
    if not math.isfinite(radius_m) or not 10.0 <= radius_m <= 50_000.0:
        raise ValueError(f"radius_m out of range: {radius_m}")
    if not 2 <= grid_size <= 5:
        raise ValueError(f"grid_size must be in 2..5: {grid_size}")


def _box(lat: float, lon: float, radius_m: float) -> _Box:
    dlat = radius_m / 111_320.0
    cos_lat = max(1e-6, math.cos(math.radians(lat)))
    dlon = radius_m / (111_320.0 * cos_lat)
    return _Box(
        north=min(85.0, lat + dlat),
        south=max(-85.0, lat - dlat),
        west=max(-180.0, lon - dlon),
        east=min(180.0, lon + dlon),
    )


def _tile_ranges(box: _Box, zoom: int) -> tuple[int, int, int, int]:
    """Inclusive x/y tile span covering the box, plus fractional corners."""
    xw, yn = satellite.tile_xy(box.north, box.west, zoom)
    xe, ys = satellite.tile_xy(box.south, box.east, zoom)
    return math.floor(xw), math.floor(yn), math.floor(xe), math.floor(ys)


def _choose_zoom(box: _Box, requested: int | None) -> int:
    if requested is not None:
        if not MIN_ZOOM <= requested <= MAX_ZOOM:
            raise ValueError(f"zoom must be in {MIN_ZOOM}..{MAX_ZOOM}: {requested}")
        return requested
    for zoom in range(MAX_ZOOM, MIN_ZOOM - 1, -1):
        x0, y0, x1, y1 = _tile_ranges(box, zoom)
        if (x1 - x0 + 1) * (y1 - y0 + 1) <= MAX_TILES:
            return zoom
    return MIN_ZOOM


def _cache_path(cache_dir: Path, zoom: int, x: int, y: int) -> Path:
    return cache_dir / f"{zoom}_{x}_{y}.jpg"


def _decode(body: bytes, url: str) -> np.ndarray:
    block = np.frombuffer(body, dtype=np.uint8)
    image = cv2.imdecode(block, cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (TILE_SIZE, TILE_SIZE):
        raise SatGridError(f"tile is not a {TILE_SIZE}px image: {url}")
    return image


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".jpg", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _fetch_tile(
    zoom: int, x: int, y: int, cache: Path, timeout: float, fetch: Fetcher
) -> np.ndarray:
    if cache.is_file():
        return _decode(cache.read_bytes(), str(cache))
    last_exc: Exception | None = None
    for provider in PROVIDERS:
        url = satellite.tile_url(provider, zoom, x, y)
        try:
            body = fetch(url, timeout)
            image = _decode(body, url)
        except (satellite.SatelliteError, SatGridError) as exc:
            last_exc = exc
            continue
        _write_atomic(cache, body)
        return image
    if isinstance(last_exc, SatGridError):
        raise last_exc
    raise SatGridError(f"tile fetch failed: {last_exc}") from last_exc


def _fetch_grid(
    zoom: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    out_dir: Path,
    timeout: float,
    fetch: Fetcher,
) -> dict[tuple[int, int], np.ndarray]:
    cache_dir = out_dir / "sat_tiles"
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    images: dict[tuple[int, int], np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(
                _fetch_tile,
                zoom,
                x,
                y,
                _cache_path(cache_dir, zoom, x, y),
                timeout,
                fetch,
            ): (x, y)
            for x, y in jobs
        }
        for future, key in futures.items():
            images[key] = future.result()
    return images


def _stitch(
    images: dict[tuple[int, int], np.ndarray], x0: int, y0: int, x1: int, y1: int
) -> np.ndarray:
    cols = x1 - x0 + 1
    rows = y1 - y0 + 1
    mosaic = np.zeros((rows * TILE_SIZE, cols * TILE_SIZE, 3), dtype=np.uint8)
    for (x, y), image in images.items():
        top = (y - y0) * TILE_SIZE
        left = (x - x0) * TILE_SIZE
        mosaic[top : top + TILE_SIZE, left : left + TILE_SIZE] = image
    return mosaic


def _crop_to_box(
    mosaic: np.ndarray, box: _Box, zoom: int, x0: int, y0: int
) -> np.ndarray:
    xw, yn = satellite.tile_xy(box.north, box.west, zoom)
    xe, ys = satellite.tile_xy(box.south, box.east, zoom)
    left = int(round((xw - x0) * TILE_SIZE))
    top = int(round((yn - y0) * TILE_SIZE))
    right = int(round((xe - x0) * TILE_SIZE))
    bottom = int(round((ys - y0) * TILE_SIZE))
    height, width = mosaic.shape[:2]
    crop = mosaic[
        max(0, top) : min(height, bottom), max(0, left) : min(width, right)
    ]
    if crop.size == 0:
        raise SatGridError("box crop is empty")
    return cv2.resize(crop, (TARGET_PX, TARGET_PX), interpolation=cv2.INTER_AREA)


def _draw_grid(image: np.ndarray, grid_size: int) -> None:
    step = TARGET_PX / grid_size
    for index in range(1, grid_size):
        pos = int(round(index * step))
        cv2.line(image, (pos, 0), (pos, TARGET_PX), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.line(image, (pos, 0), (pos, TARGET_PX), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.line(image, (0, pos), (TARGET_PX, pos), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.line(image, (0, pos), (TARGET_PX, pos), (255, 255, 255), 2, cv2.LINE_AA)
    for row in range(grid_size):
        label = chr(ord("A") + row)
        for col in range(grid_size):
            text = f"{label}{col + 1}"
            origin = (int(col * step) + 10, int(row * step) + 30)
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)


def _nice_metres(target: float) -> float:
    for value in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000):
        if value >= target:
            return float(value)
    return 10_000.0


def _draw_orientation(image: np.ndarray, radius_m: float) -> None:
    top = (TARGET_PX - 22, 72)
    tip = (TARGET_PX - 22, 20)
    cv2.arrowedLine(image, top, tip, (0, 0, 0), 7, cv2.LINE_AA, tipLength=0.35)
    cv2.arrowedLine(image, top, tip, (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.35)
    cv2.putText(image, "N", (TARGET_PX - 38, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, "N", (TARGET_PX - 38, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    bar_m = _nice_metres(radius_m / 2.0)
    bar_px = max(20, int(round(bar_m / (2.0 * radius_m) * TARGET_PX)))
    y = TARGET_PX - 26
    cv2.line(image, (18, y), (18 + bar_px, y), (0, 0, 0), 8, cv2.LINE_AA)
    cv2.line(image, (18, y), (18 + bar_px, y), (255, 255, 255), 4, cv2.LINE_AA)
    text = f"{bar_m / 1000:.0f} km" if bar_m >= 1000 else f"{bar_m:.0f} m"
    cv2.putText(image, text, (18, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (18, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)


def _cell_latlon(box: _Box, zoom: int, px: float, py: float) -> tuple[float, float]:
    xw, yn = satellite.tile_xy(box.north, box.west, zoom)
    xe, ys = satellite.tile_xy(box.south, box.east, zoom)
    xf = xw + (px / TARGET_PX) * (xe - xw)
    yf = yn + (py / TARGET_PX) * (ys - yn)
    n = 2.0**zoom
    lon = xf / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * yf / n))))
    return lat, lon


def _cells(
    box: _Box, zoom: int, radius_m: float, grid_size: int
) -> dict[str, GridCell]:
    step = TARGET_PX / grid_size
    cell_radius = 2.0 * radius_m / grid_size / 2.0
    cells: dict[str, GridCell] = {}
    for row in range(grid_size):
        for col in range(grid_size):
            px, py = (col + 0.5) * step, (row + 0.5) * step
            lat, lon = _cell_latlon(box, zoom, px, py)
            cells[f"{chr(ord('A') + row)}{col + 1}"] = GridCell(
                round(lat, 6), round(lon, 6), round(cell_radius, 1)
            )
    return cells


def _write_png(path: Path, image: np.ndarray) -> None:
    try:
        satellite.write_png(path, image)
    except satellite.SatelliteError as exc:
        raise SatGridError(f"PNG encode failed: {path}") from exc


def _safe_name(lat: float, lon: float) -> str:
    return f"{lat:.6f}_{lon:.6f}".replace("-", "m").replace(".", "p")


def build_sat_grid(
    lat: float,
    lon: float,
    radius_m: float,
    out_dir: Path,
    grid_size: int = 4,
    zoom: int | None = None,
    timeout: float = 15.0,
    *,
    fetch: Fetcher | None = None,
) -> dict[str, object]:
    """Fetch, stitch, crop and label a satellite mosaic; return cell centres."""
    _validate(lat, lon, radius_m, grid_size)
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError(f"timeout must be positive: {timeout}")
    box = _box(lat, lon, radius_m)
    level = _choose_zoom(box, zoom)
    x0, y0, x1, y1 = _tile_ranges(box, level)
    images = _fetch_grid(
        level, x0, y0, x1, y1, Path(out_dir), timeout, fetch or satellite.http_get
    )
    mosaic = _crop_to_box(_stitch(images, x0, y0, x1, y1), box, level, x0, y0)
    _draw_grid(mosaic, grid_size)
    _draw_orientation(mosaic, radius_m)
    path = Path(out_dir) / f"sat_grid_{_safe_name(lat, lon)}_r{radius_m:.0f}.png"
    _write_png(path, mosaic)
    return {
        "ok": True,
        "image_path": str(path),
        "zoom": level,
        "radius_m": radius_m,
        "grid_size": grid_size,
        "cells": {name: cell.to_dict() for name, cell in _cells(
            box, level, radius_m, grid_size
        ).items()},
    }
