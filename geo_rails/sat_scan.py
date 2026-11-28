"""Aerial grid scanner: overlap a bbox, fetch satellite cells, rank with zero-shot CLIP.

Only the top few cells are meant for human inspection; the score orders "looks
like", it is not a verdict.  All I/O is injected so grid math and ranking are
testable offline.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import satellite
from ._zeroshot import ZeroShotError, score_prompts, validate_scores

DEFAULT_ZOOM = 17
CELL_PIXELS = 256
MIN_STD = 4.0
CACHE_ROOT = Path.home() / ".cache/geo_rails/sat_tiles"
EARTH_M_PER_DEG = 111_320.0
DEFAULT_NEGATIVES = (
    "a satellite image of empty residential streets",
    "a satellite image of dense forest",
    "a satellite image of open farmland",
    "a satellite image of open water",
)
Scorer = Callable[[Path, Sequence[str]], Sequence[float]]
Fetcher = Callable[[str, float], bytes]


class ScanError(RuntimeError):
    """The bbox, tile set, or zero-shot scorer did not yield a usable cell."""


@dataclass(frozen=True)
class BBox:
    min_lat: float
    min_lon: float
    max_lat: float
    max_lon: float

    @classmethod
    def parse(cls, value: Sequence[float]) -> BBox:
        if len(value) != 4:
            raise ValueError("bbox must be (min_lat, min_lon, max_lat, max_lon)")
        box = cls(*(float(v) for v in value))
        if not all(math.isfinite(v) for v in value):
            raise ValueError(f"bbox values must be finite: {value!r}")
        if not (-85.0 <= box.min_lat < box.max_lat <= 85.0):
            raise ValueError(f"bbox latitudes invalid: {value!r}")
        if not (-180.0 <= box.min_lon < box.max_lon <= 180.0):
            raise ValueError(f"bbox longitudes invalid: {value!r}")
        return box


@dataclass(frozen=True)
class CellSpec:
    lat: float
    lon: float
    bounds: BBox
    z: int
    x: int
    y: int


@dataclass(frozen=True)
class CellScore:
    lat: float
    lon: float
    bbox: tuple[float, float, float, float]
    score: float
    margin: float
    tile_path: str
    z: int
    x: int
    y: int

    def to_dict(self) -> dict[str, object]:
        return {
            "lat": self.lat,
            "lon": self.lon,
            "bbox": list(self.bbox),
            "score": self.score,
            "margin": self.margin,
            "tile_path": self.tile_path,
            "z": self.z,
            "x": self.x,
            "y": self.y,
        }


def _decode(body: bytes, label: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (satellite.TILE_SIZE, satellite.TILE_SIZE):
        raise ScanError(f"tile is not a 256px image: {label}")
    return image


def _atomic_write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".png", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(body)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load_tile(
    root: Path,
    provider: str,
    z: int,
    x: int,
    y: int,
    *,
    fetcher: Fetcher,
    timeout: float,
) -> np.ndarray:
    path = root / f"{provider}_{z}_{x}_{y}.png"
    if path.is_file():
        try:
            return _decode(path.read_bytes(), str(path))
        except ScanError:
            path.unlink(missing_ok=True)  # corrupt cache entry: refetch once
    url = satellite.tile_url(provider, z, x, y)
    body = fetcher(url, timeout)
    image = _decode(body, url)
    _atomic_write(path, body)
    return image


def _cell_image(
    spec: CellSpec,
    root: Path,
    provider: str,
    size: int,
    *,
    fetcher: Fetcher,
    timeout: float,
) -> tuple[np.ndarray, int, int]:
    xf, yf = satellite.tile_xy(spec.lat, spec.lon, spec.z)
    left = xf * satellite.TILE_SIZE - size / 2.0
    top = yf * satellite.TILE_SIZE - size / 2.0
    canvas = np.full((size, size, 3), 128, dtype=np.uint8)
    missing = 0
    needed = 0
    first = math.floor(left / satellite.TILE_SIZE)
    last = math.floor((left + size - 1) / satellite.TILE_SIZE)
    for tx in range(first, last + 1):
        for ty in range(
            math.floor(top / satellite.TILE_SIZE),
            math.floor((top + size - 1) / satellite.TILE_SIZE) + 1,
        ):
            needed += 1
            try:
                tile = _load_tile(
                    root, provider, spec.z, tx, ty, fetcher=fetcher, timeout=timeout
                )
            except (satellite.SatelliteError, ScanError, OSError):
                missing += 1
                continue
            ox = int(round(tx * satellite.TILE_SIZE - left))
            oy = int(round(ty * satellite.TILE_SIZE - top))
            x0, y0 = max(0, -ox), max(0, -oy)
            x1, y1 = min(size, tile.shape[1] - ox), min(size, tile.shape[0] - oy)
            if x1 > x0 and y1 > y0:
                canvas[y0:y1, x0:x1] = tile[y0 + oy : y1 + oy, x0 + ox : x1 + ox]
    return canvas, missing, needed


def cell_specs(
    bbox: BBox, zoom: int, cell_px: int = CELL_PIXELS, overlap: float = 0.15,
    max_cells: int = 400,
) -> list[CellSpec]:
    if not 0 <= zoom <= 20:
        raise ValueError(f"zoom must be in 0..20: {zoom}")
    if cell_px < 32 or not 0.0 <= overlap < 1.0 or max_cells < 1:
        raise ValueError("cell_px>=32, 0<=overlap<1, max_cells>=1 required")
    lat_mid = (bbox.min_lat + bbox.max_lat) / 2.0
    cos_lat = max(math.cos(math.radians(lat_mid)), 1e-6)
    metres_px = 156543.03392 * cos_lat / (2**zoom)
    cell_m = cell_px * metres_px
    step_m = max(cell_m * (1.0 - overlap), 1e-3)
    dlat, dlon = cell_m / EARTH_M_PER_DEG, cell_m / (EARTH_M_PER_DEG * cos_lat)
    step_lat, step_lon = step_m / EARTH_M_PER_DEG, step_m / (EARTH_M_PER_DEG * cos_lat)
    rows = max(1, math.ceil((bbox.max_lat - bbox.min_lat - dlat) / step_lat) + 1)
    cols = max(1, math.ceil((bbox.max_lon - bbox.min_lon - dlon) / step_lon) + 1)
    if rows * cols > max_cells:
        raise ValueError(f"grid would need {rows * cols} cells > max_cells={max_cells}")
    specs: list[CellSpec] = []
    for row in range(rows):
        lat = bbox.min_lat + dlat / 2.0 + row * step_lat
        lat = min(max(lat, bbox.min_lat), bbox.max_lat)
        for col in range(cols):
            lon = bbox.min_lon + dlon / 2.0 + col * step_lon
            lon = min(max(lon, bbox.min_lon), bbox.max_lon)
            xf, yf = satellite.tile_xy(lat, lon, zoom)
            bounds = BBox(lat - dlat / 2, lon - dlon / 2, lat + dlat / 2, lon + dlon / 2)
            specs.append(CellSpec(lat, lon, bounds, zoom, int(xf), int(yf)))
    return specs


def _cell_path(root: Path, spec: CellSpec, provider: str) -> Path:
    name = f"{spec.lat:.6f}_{spec.lon:.6f}".replace("-", "m").replace(".", "p")
    return root / "cells" / f"{provider}_z{spec.z}_{spec.x}_{spec.y}_{name}.png"


def _score_cells(
    specs: Sequence[CellSpec],
    images: Sequence[tuple[np.ndarray, int, int]],
    positives: Sequence[str],
    negatives: Sequence[str],
    root: Path,
    provider: str,
    scorer: Scorer,
) -> list[CellScore]:
    prompts = list(positives) + list(negatives)
    n_pos = len(positives)
    ranked: list[CellScore] = []
    for spec, (image, _missing, _needed) in zip(specs, images, strict=True):
        if float(np.std(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))) < MIN_STD:
            continue
        path = _cell_path(root, spec, provider)
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ScanError(f"PNG encode failed: {path}")
        _atomic_write(path, encoded.tobytes())
        try:
            probs = validate_scores(scorer(path, prompts), len(prompts))
        except (ZeroShotError, OSError, TypeError, ValueError) as exc:
            raise ScanError(f"scorer rejected {path}: {exc}") from exc
        positive = sum(probs[:n_pos])
        negative = max(probs[n_pos:]) if negatives else 0.0
        bounds = spec.bounds
        ranked.append(
            CellScore(
                round(spec.lat, 6),
                round(spec.lon, 6),
                (bounds.min_lat, bounds.min_lon, bounds.max_lat, bounds.max_lon),
                round(positive, 6),
                round(positive - negative, 6),
                str(path),
                spec.z,
                spec.x,
                spec.y,
            )
        )
    return sorted(ranked, key=lambda item: (-item.score, -item.margin))


def scan_bbox(
    bbox: Sequence[float] | BBox,
    *,
    zoom: int = DEFAULT_ZOOM,
    provider: str = "google",
    query: str | None = None,
    prompts: Sequence[str] | None = None,
    negatives: Sequence[str] = DEFAULT_NEGATIVES,
    cell_px: int = CELL_PIXELS,
    overlap: float = 0.15,
    max_cells: int = 400,
    top_k: int = 5,
    cache_dir: str | os.PathLike[str] | None = None,
    fetcher: Fetcher = satellite.http_get,
    scorer: Scorer = score_prompts,
    timeout: float = satellite.FETCH_TIMEOUT,
) -> tuple[CellScore, ...]:
    """Rank overlapping satellite cells against aerial feature prompts."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    box = bbox if isinstance(bbox, BBox) else BBox.parse(bbox)
    positives = list(prompts or ([f"a satellite image of {query}"] if query else []))
    if not positives or any(not p.strip() for p in positives):
        raise ValueError("give a non-empty query or prompts")
    if any(not p.strip() for p in negatives):
        raise ValueError("negative prompts must be non-empty")
    root = Path(cache_dir) if cache_dir is not None else CACHE_ROOT
    specs = cell_specs(box, zoom, cell_px, overlap, max_cells)
    images = [
        _cell_image(
            spec, root, provider, cell_px, fetcher=fetcher, timeout=timeout
        )
        for spec in specs
    ]
    if all(missing == needed for _img, missing, needed in images):
        raise ScanError("every cell failed to fetch any tile")
    ranked = _score_cells(specs, images, positives, negatives, root, provider, scorer)
    return tuple(ranked[:top_k])
