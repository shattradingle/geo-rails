"""Urban 1m LiDAR DSM courtyard skyline raycasting and sky-view factor (England EA WCS)."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import numpy as np
import requests
from PIL import Image

from . import skyline
from ._offstreet_safe import GEO_HEADERS, safe_get, validate_geo

EA_DSM_WCS_URL = (
    "https://environment.data.gov.uk/spatialdata/"
    "lidar-composite-digital-surface-model-last-return-dsm-1m/wcs"
)
EA_DSM_COVERAGE = "9ba4d5ac-d596-445a-9056-dae3ddec0178__Lidar_Composite_Elevation_LZ_DSM_1m"
TIMEOUT = 18.0


def in_england_bounds(lat: float, lon: float) -> bool:
    return 49.8 <= lat <= 55.9 and -6.5 <= lon <= 1.85


def _wgs84_to_bng(lat: float, lon: float) -> tuple[float, float]:
    try:
        from pyproj import Transformer
    except ImportError as exc:
        raise RuntimeError(f"EA LiDAR BNG projection requires pyproj: {exc}") from exc

    tr = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    easting, northing = tr.transform(lon, lat)
    return float(easting), float(northing)


def fetch_ea_dsm_patch(
    lat: float,
    lon: float,
    *,
    half_size_m: int = 75,
    session: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fetch a 1m-resolution EA DSM elevation patch centered on (lat, lon) in England."""
    validate_geo(lat, lon)
    if not in_england_bounds(lat, lon):
        raise ValueError(f"EA 1m LiDAR DSM only covers England: ({lat:.4f}, {lon:.4f})")
    half = max(15, min(200, int(half_size_m)))
    easting, northing = _wgs84_to_bng(lat, lon)
    e0, e1 = int(round(easting)) - half, int(round(easting)) + half
    n0, n1 = int(round(northing)) - half, int(round(northing)) + half
    qs = urlencode([
        ("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"),
        ("coverageId", EA_DSM_COVERAGE),
        ("subset", f"E({e0},{e1})"), ("subset", f"N({n0},{n1})"),
        ("format", "image/tiff"),
    ])
    url = f"{EA_DSM_WCS_URL}?{qs}"
    http = session or requests.Session()
    _, raw = safe_get(
        http, url, headers=GEO_HEADERS, timeout=TIMEOUT,
        allowed_hosts=("environment.data.gov.uk",), max_bytes=12 * 1024 * 1024,
    )
    with Image.open(io.BytesIO(raw)) as im:
        arr = np.asarray(im, dtype=np.float32).copy()
    bad = (~np.isfinite(arr)) | (arr < -50.0) | (arr > 1500.0)
    arr[bad] = np.nan
    meta = {
        "easting": round(easting, 1), "northing": round(northing, 1),
        "shape": list(arr.shape), "pixel_m": round((2.0 * half) / max(1, arr.shape[0]), 3),
    }
    return arr, meta


def raycast_urban_skyline(
    dsm: np.ndarray,
    *,
    eye_height_m: float = 1.6,
    pixel_m: float = 1.0,
    max_range_m: float = 70.0,
) -> dict[str, Any]:
    """Raycast 360-deg rooftop elevation angles and sky-view factor from DSM center."""
    if dsm.ndim != 2 or min(dsm.shape) < 9:
        raise ValueError(f"DSM patch too small: {dsm.shape}")
    if not (math.isfinite(eye_height_m) and math.isfinite(pixel_m) and pixel_m > 0.0 and math.isfinite(max_range_m) and max_range_m > 0.0):
        raise ValueError(f"invalid raycast params: eye={eye_height_m}, pixel={pixel_m}, range={max_range_m}")
    h, w = dsm.shape
    cy, cx = h // 2, w // 2
    center_win = dsm[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3]
    valid_center = center_win[np.isfinite(center_win)]
    if valid_center.size == 0:
        raise ValueError("DSM center has no valid elevation data")
    ground_z = float(np.nanpercentile(valid_center, 15))
    eye_z = ground_z + float(eye_height_m)
    max_steps = max(4, min(int(max_range_m / max(pixel_m, 0.2)), min(cy, cx) - 1))
    dists = np.arange(2, max_steps + 1, dtype=np.float64) * pixel_m
    horizon = np.zeros(360, dtype=np.float64)
    for az in range(360):
        rad = math.radians(az)
        # Bearing 0 = North (-row), 90 = East (+col)
        xs = np.rint(cx + np.sin(rad) * (dists / pixel_m)).astype(int)
        ys = np.rint(cy - np.cos(rad) * (dists / pixel_m)).astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if not np.any(ok):
            continue
        zs = dsm[ys[ok], xs[ok]]
        finite = np.isfinite(zs)
        if not np.any(finite):
            continue
        angles = np.degrees(np.arctan2(zs[finite] - eye_z, dists[ok][finite]))
        horizon[az] = max(0.0, float(np.max(angles)))
    # Sky-view factor on hemisphere: mean(cos^2(horizon_angle))
    svf = float(np.mean(np.cos(np.radians(horizon)) ** 2))
    mean_ang = float(np.mean(horizon))
    if svf < 0.48:
        canyon = "enclosed_court"
    elif svf < 0.72:
        canyon = "mews_canyon"
    else:
        canyon = "open_street"
    return {
        "horizon_deg": [round(float(a), 2) for a in horizon],
        "sky_view_factor": round(svf, 4),
        "mean_obstruction_deg": round(mean_ang, 2),
        "max_obstruction_deg": round(float(np.max(horizon)), 2),
        "ground_elev_m": round(ground_z, 2),
        "canyon_class": canyon,
    }


def match_courtyard_skyline(
    photo_path: str | Path,
    horizon_deg: list[float] | np.ndarray,
    *,
    fovs: tuple[float, ...] = (45.0, 60.0, 75.0),
) -> dict[str, Any]:
    """Correlate a photo's roofline ridge against a 1m LiDAR urban horizon profile."""
    ridge = skyline.extract_photo_ridge(photo_path)
    arr = np.asarray(horizon_deg, dtype=np.float64)
    return skyline.match_skyline(ridge, arr, fovs)
