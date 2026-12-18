"""AWS Terrarium DEM horizons and photo-ridge skyline matching.

The tile grid is kept in Web-Mercator pixel space; network access is isolated
to ``fetch_dem_mosaic`` and accepts an injected session for offline tests.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import requests

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
TILE_SIZE = 256
R_EARTH_M = 6_371_008.8
MAX_TILES = 400
DEFAULT_CACHE = Path.home() / ".cache" / "geo_rails" / "dem"

class SkylineError(RuntimeError):
    """A DEM tile or image was missing, malformed or unreachable."""

@dataclass(frozen=True)
class DEMGrid:
    """Elevation mosaic indexed by Web-Mercator pixels."""

    elevations: np.ndarray
    zoom: int
    tile_x0: int
    tile_y0: int

    def __post_init__(self) -> None:
        if self.elevations.ndim != 2 or min(self.elevations.shape) < 2:
            raise ValueError("DEM elevations must be a 2D array larger than one pixel")
        if not 0 <= self.zoom <= 20:
            raise ValueError("zoom must be in 0..20")

    def sample(self, lat: np.ndarray | float, lon: np.ndarray | float) -> np.ndarray:
        """Bilinear elevation lookup; NaN where the point falls outside the mosaic."""
        lat_arr = np.asarray(lat, dtype=np.float64)
        lon_arr = np.asarray(lon, dtype=np.float64)
        world = TILE_SIZE * 2**self.zoom
        x = (lon_arr + 180.0) / 360.0 * world - self.tile_x0 * TILE_SIZE
        y = (
            (1.0 - np.arcsinh(np.tan(np.radians(lat_arr))) / np.pi) / 2.0 * world
            - self.tile_y0 * TILE_SIZE
        )
        x = np.where(x < 0, x + world, x)
        x = np.where(x >= world, x - world, x)
        height, width = self.elevations.shape
        outside = (x < 0) | (x > width - 1) | (y < 0) | (y > height - 1)
        x0 = np.clip(np.floor(x).astype(int), 0, width - 2)
        y0 = np.clip(np.floor(y).astype(int), 0, height - 2)
        fx, fy = x - x0, y - y0
        a = self.elevations[y0, x0]
        b = self.elevations[y0, x0 + 1]
        c = self.elevations[y0 + 1, x0]
        d = self.elevations[y0 + 1, x0 + 1]
        result = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
        return np.where(outside, np.nan, result)

def _validate(lat: float, lon: float, radius_km: float, zoom: int) -> None:
    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError("lat/lon must be finite")
    if not -85.05112878 <= lat <= 85.05112878:
        raise ValueError("lat outside Web-Mercator range")
    if not -180.0 <= lon <= 180.0:
        raise ValueError("lon out of range")
    if not math.isfinite(radius_km) or radius_km <= 0:
        raise ValueError("radius_km must be positive")
    if not 0 <= zoom <= 20:
        raise ValueError("zoom must be in 0..20")

def decode_terrarium(data: bytes | np.ndarray) -> np.ndarray:
    """Decode a Terrarium PNG/array to metres with the exact RGB formula."""
    if isinstance(data, bytes):
        block = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(block, cv2.IMREAD_COLOR)
        if image is None:
            raise SkylineError("DEM tile is not a decodable image")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        rgb = np.asarray(data)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise SkylineError("Terrarium array must be HxWx3")
    rgb = rgb[..., :3].astype(np.float32)
    return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0

def _atomic_write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(body)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _http_get(session: requests.Session, url: str, timeout: float) -> bytes:
    try:
        reply = session.get(url, timeout=timeout)
    except requests.RequestException as exc:
        raise SkylineError(f"DEM tile request failed: {exc}") from exc
    if reply.status_code != 200:
        raise SkylineError(f"DEM tile returned HTTP {reply.status_code}: {url}")
    return reply.content


def _tile_array(
    session: requests.Session,
    zoom: int,
    x: int,
    y: int,
    cache: Path,
    timeout: float,
) -> np.ndarray:
    path = cache / f"terrarium_{zoom}_{x}_{y}.png"
    if path.exists():
        try:
            array = decode_terrarium(path.read_bytes())
        except (OSError, SkylineError):
            path.unlink(missing_ok=True)
        else:
            if array.shape == (TILE_SIZE, TILE_SIZE):
                return array
            path.unlink(missing_ok=True)
    body = _http_get(session, TILE_URL.format(z=zoom, x=x, y=y), timeout)
    array = decode_terrarium(body)
    if array.shape != (TILE_SIZE, TILE_SIZE):
        raise SkylineError(f"DEM tile {zoom}/{x}/{y} is {array.shape}, not 256x256")
    _atomic_write(path, body)
    return array


def _ll_to_px(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    world = TILE_SIZE * 2**zoom
    x = (lon + 180.0) / 360.0 * world
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * world
    return x, y


def fetch_dem_mosaic(
    lat: float,
    lon: float,
    radius_km: float = 15.0,
    zoom: int = 11,
    cache_dir: str | os.PathLike[str] = DEFAULT_CACHE,
    session: requests.Session | None = None,
    timeout: float = 20.0,
) -> DEMGrid:
    """Fetch and cache the Terrarium tiles covering a local radius."""
    _validate(lat, lon, radius_km, zoom)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    centre_x, centre_y = _ll_to_px(lat, lon, zoom)
    metres_per_px = 156543.03392 * math.cos(math.radians(lat)) / 2**zoom
    radius_px = radius_km * 1000.0 / max(1e-9, metres_per_px) + TILE_SIZE
    tile_x0 = int(math.floor((centre_x - radius_px) / TILE_SIZE))
    tile_y0 = int(math.floor((centre_y - radius_px) / TILE_SIZE))
    tile_x1 = int(math.floor((centre_x + radius_px) / TILE_SIZE))
    tile_y1 = int(math.floor((centre_y + radius_px) / TILE_SIZE))
    nx, ny = tile_x1 - tile_x0 + 1, tile_y1 - tile_y0 + 1
    if nx * ny > MAX_TILES:
        raise ValueError(f"area needs {nx * ny} tiles; reduce radius or zoom")
    client = session or requests.Session()
    try:
        mosaic = np.full((ny * TILE_SIZE, nx * TILE_SIZE), np.nan, dtype=np.float32)
        for row, tile_y in enumerate(range(tile_y0, tile_y1 + 1)):
            for col, tile_x in enumerate(range(tile_x0, tile_x1 + 1)):
                tile = _tile_array(client, zoom, tile_x % 2**zoom, tile_y, cache, timeout)
                mosaic[
                    row * TILE_SIZE : (row + 1) * TILE_SIZE,
                    col * TILE_SIZE : (col + 1) * TILE_SIZE,
                ] = tile
    finally:
        if session is None:
            client.close()
    return DEMGrid(mosaic, zoom, tile_x0, tile_y0)


def _destination(
    lat: float, lon: float, bearing_rad: np.ndarray, distance_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    phi1, lambda1 = math.radians(lat), math.radians(lon)
    angular = distance_m / R_EARTH_M
    phi2 = np.arcsin(
        math.sin(phi1) * np.cos(angular) + math.cos(phi1) * np.sin(angular) * np.cos(bearing_rad)
    )
    lambda2 = lambda1 + np.arctan2(
        np.sin(bearing_rad) * np.sin(angular) * math.cos(phi1),
        np.cos(angular) - math.sin(phi1) * np.sin(phi2),
    )
    return np.degrees(phi2), (np.degrees(lambda2) + 540.0) % 360.0 - 180.0


def raycast_horizon(
    dem_grid: DEMGrid,
    origin_lat: float,
    origin_lon: float,
    observer_height_m: float = 2.0,
    n_az: int = 360,
    max_dist_km: float = 15.0,
    refraction_k: float = 0.13,
) -> np.ndarray:
    """Maximum apparent horizon angle in each azimuth bin, degrees."""
    _validate(origin_lat, origin_lon, max_dist_km, dem_grid.zoom)
    if not isinstance(n_az, int) or n_az < 1:
        raise ValueError("n_az must be a positive integer")
    if not math.isfinite(observer_height_m):
        raise ValueError("observer_height_m must be finite")
    if not math.isfinite(refraction_k):
        raise ValueError("refraction_k must be finite")
    distance = np.geomspace(10.0, max_dist_km * 1000.0, 640)
    bearings = np.radians(np.arange(n_az, dtype=np.float64) * 360.0 / n_az)
    lats, lons = _destination(
        origin_lat, origin_lon, bearings[:, None], distance[None, :]
    )
    terrain = dem_grid.sample(lats, lons)
    ground = float(dem_grid.sample(np.array([origin_lat]), np.array([origin_lon]))[0])
    if not math.isfinite(ground):
        raise SkylineError("origin lies outside the DEM mosaic")
    drop = (1.0 - refraction_k) * distance**2 / (2.0 * R_EARTH_M)
    angles = np.degrees(
        np.arctan2(terrain - drop[None, :] - ground - observer_height_m, distance[None, :])
    )
    angles = np.where(np.isnan(angles), -90.0, angles)
    return np.max(angles, axis=1)


def _sky_mask(rgb: np.ndarray) -> np.ndarray:
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    bright = (red + green + blue) / 3.0
    saturation = (np.max(rgb, axis=2) - np.min(rgb, axis=2)) / np.maximum(
        np.max(rgb, axis=2), 1e-6
    )
    blue_sky = (blue > red + 0.03) & (blue > green + 0.01)
    bright_sky = (bright > 0.65) & (saturation < 0.22)
    return blue_sky | bright_sky


def _night_edge(gradient: np.ndarray, column: int, height: int) -> int:
    """Night skies hide the colour cue, so fall back to the strongest ridge edge."""
    limit = max(2, int(height * 0.82))
    return int(np.argmax(gradient[:limit, column]))


def _photo_edge(
    sky: np.ndarray, gradient: np.ndarray, column: int, height: int, night: bool
) -> int:
    if night:
        return _night_edge(gradient, column, height)
    column_sky = sky[:, max(0, column - 1) : column + 2].mean(axis=1) > 0.5
    ground_rows = np.flatnonzero(~column_sky)
    if not ground_rows.size:
        return 0
    edge = int(ground_rows[0])
    for candidate in ground_rows:
        if candidate + 2 < height and not column_sky[candidate : candidate + 3].any():
            return int(candidate)
    return edge


def extract_photo_ridge(image_path: str, n_samples: int = 120) -> np.ndarray:
    """Normalized 0..1 skyline height per sampled column (0 ground, 1 top)."""
    if not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError("n_samples must be an integer >= 2")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {image_path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    height, width = rgb.shape[:2]
    sky = _sky_mask(rgb)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gradient = np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3))
    gradient = cv2.GaussianBlur(gradient, (0, 0), 1.0)
    night = float(np.median(grey)) < 0.28
    columns = np.linspace(0, width - 1, n_samples).round().astype(int)
    rows = np.zeros(n_samples, dtype=np.float64)
    for index, column in enumerate(columns):
        edge = _photo_edge(sky, gradient, column, height, night)
        low = max(0, edge - 12)
        high = min(height, edge + 13)
        if high > low:
            rows[index] = low + int(np.argmax(gradient[low:high, column]))
        else:
            rows[index] = edge
    ridge = 1.0 - rows / max(1, height - 1)
    return np.clip(ridge, 0.0, 1.0)


def _zscore(values: np.ndarray) -> np.ndarray:
    centred = values - values.mean()
    spread = float(centred.std())
    if spread < 1e-9:
        return np.zeros_like(centred)
    return centred / spread


def _window(horizon: np.ndarray, heading: float, fov: float, samples: int) -> np.ndarray:
    bearings = heading + np.linspace(-fov / 2.0, fov / 2.0, samples)
    base = np.arange(horizon.size) * 360.0 / horizon.size
    wrapped = bearings % 360.0
    extended = np.concatenate([horizon, horizon[:1]])
    return np.interp(wrapped, np.append(base, 360.0), extended)


def match_skyline(
    photo_ridge: np.ndarray,
    horizon_360: np.ndarray,
    fov_candidates: tuple[float, ...] = (45.0, 60.0, 75.0),
) -> dict[str, float]:
    """Scan headings/FOVs, correlating the photo ridge with the DEM horizon."""
    photo = np.asarray(photo_ridge, dtype=np.float64).ravel()
    horizon = np.asarray(horizon_360, dtype=np.float64).ravel()
    if photo.size < 3 or horizon.size < 3:
        raise ValueError("ridge and horizon need at least three samples")
    if not np.all(np.isfinite(photo)) or not np.all(np.isfinite(horizon)):
        raise ValueError("ridge and horizon must be finite")
    if len(fov_candidates) == 0 or any(not 0 < fov <= 360 for fov in fov_candidates):
        raise ValueError("fov_candidates must be in (0, 360]")
    photo_z = _zscore(photo)
    best = {"best_heading_deg": 0.0, "best_fov_deg": 0.0, "corr": -1.0, "rms_deg": 90.0, "score": 0.0}
    for fov in fov_candidates:
        for heading in np.arange(0.0, 360.0, 1.0):
            window = _window(horizon, heading, fov, photo.size)
            window_z = _zscore(window)
            denominator = float(np.linalg.norm(photo_z) * np.linalg.norm(window_z))
            corr = 0.0 if denominator < 1e-9 else float(np.dot(photo_z, window_z) / denominator)
            rms = float(np.sqrt(np.mean((photo_z - window_z) ** 2)))
            score = max(0.0, corr) * math.exp(-rms)
            if score > best["score"]:
                best = {
                    "best_heading_deg": float(heading),
                    "best_fov_deg": float(fov),
                    "corr": corr,
                    "rms_deg": rms * 30.0,
                    "score": score,
                }
    return best


from ._skyline_fit import (  # noqa: E402
    CorridorCluster,
    match_skyline_roll,
    rank_skyline_sites,
    render_skyline_overlay,
    scan_terrain_corridor,
)

__all__ = [
    "CorridorCluster",
    "DEMGrid",
    "SkylineError",
    "decode_terrarium",
    "extract_photo_ridge",
    "fetch_dem_mosaic",
    "match_skyline",
    "match_skyline_roll",
    "rank_skyline_sites",
    "raycast_horizon",
    "render_skyline_overlay",
    "scan_terrain_corridor",
]
