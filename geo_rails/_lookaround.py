"""Apple Look Around cubemap fetching and pure-PIL equirectangular stitching."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

from ._offstreet_safe import (
    decode_image_bytes,
    safe_float,
    safe_output_path,
    safe_stem,
    validate_geo,
)
from ._street_errors import StreetApiError
from ._street_render import _save_ok, equirect_to_perspective
from .geo_math import distance_m


def _load_lookaround_module() -> Any:
    try:
        import pillow_heif
        from streetlevel import lookaround
    except ImportError as exc:
        raise StreetApiError(
            "Apple Look Around requires optional packages: streetlevel, pillow-heif"
        ) from exc
    pillow_heif.register_heif_opener()
    return lookaround


def stitch_lookaround_sides(
    faces: Sequence[Image.Image],
    camera_metadata: Sequence[Any],
    *,
    full_width: int = 2048,
) -> Image.Image:
    """Stitch the 4 Look Around side faces into a 2:1 equirectangular RGB canvas."""
    if len(faces) != 4 or len(camera_metadata) < 4:
        raise ValueError(f"Look Around side stitching requires 4 faces, got {len(faces)}")
    width = max(512, int(full_width) - (int(full_width) % 2))
    height = width // 2
    stitched = Image.new("RGB", (width, height))
    scale = height / math.pi
    for face, meta in zip(faces, camera_metadata[:4], strict=True):
        proj = meta.lens_projection
        phi_start = math.pi + float(meta.position.yaw) - float(proj.fov_s) / 2.0
        if phi_start < 0.0:
            phi_start += 2.0 * math.pi
        theta_start = (math.pi / 2.0) - float(proj.fov_h) / 2.0 - float(proj.cy)
        fw = max(1, math.ceil(float(proj.fov_s) * scale))
        fh = max(1, math.ceil(float(proj.fov_h) * scale))
        x = math.ceil(phi_start * scale)
        y = math.ceil(theta_start * scale)
        scaled = face.convert("RGB").resize((fw, fh), Image.Resampling.BILINEAR)
        stitched.paste(scaled, (x, y))
        if x + scaled.width > width:
            stitched.paste(scaled, (x - width, y))
    return stitched


def _pick_pano(
    panos: Sequence[Any], lat: float, lon: float, radius_m: float, prefer_backpack: bool
) -> tuple[Any, float] | None:
    nearby: list[tuple[Any, float, bool]] = []
    for pano in panos:
        plat = safe_float(getattr(pano, "lat", None))
        plon = safe_float(getattr(pano, "lon", None))
        if plat is None or plon is None or not (-90.0 <= plat <= 90.0 and -180.0 <= plon <= 180.0):
            continue
        dist = distance_m(lat, lon, plat, plon)
        if dist <= radius_m:
            ctype = getattr(getattr(pano, "coverage_type", None), "name", "")
            nearby.append((pano, dist, str(ctype).upper() == "BACKPACK"))
    if not nearby:
        return None
    if prefer_backpack:
        backpacks = [item for item in nearby if item[2]]
        if backpacks:
            best = min(backpacks, key=lambda item: item[1])
            return best[0], best[1]
    best = min(nearby, key=lambda item: item[1])
    return best[0], best[1]


def _validate_lens(headings: Sequence[float], pitch: float, fov: float) -> list[float]:
    if not (isinstance(pitch, int | float) and not isinstance(pitch, bool) and math.isfinite(pitch) and -90.0 <= pitch <= 90.0):
        raise ValueError(f"pitch must be finite and within +/-90: {pitch}")
    if not (isinstance(fov, int | float) and not isinstance(fov, bool) and math.isfinite(fov) and 10.0 <= fov <= 150.0):
        raise ValueError(f"fov must be finite and within 10..150: {fov}")
    bearings: list[float] = []
    for raw_h in headings:
        num = safe_float(raw_h)
        if num is None:
            raise ValueError(f"heading must be finite: {headings}")
        bearings.append(round(num % 360.0, 4))
    unique = list(dict.fromkeys(bearings))
    if not unique:
        raise ValueError(f"headings must be non-empty: {headings}")
    return unique


def _heading_tag(heading: float) -> str:
    whole = round(heading) % 360
    if abs(heading - whole) < 1e-3:
        return str(whole)
    return f"{heading:.2f}".replace(".", "p")


def fetch_lookaround_views(
    lat: float,
    lon: float,
    out_dir: str | Path,
    headings: Sequence[float] = (0, 60, 120, 180, 240, 300),
    radius_m: float = 80.0,
    *,
    pitch: float = 0.0,
    fov: float = 90.0,
    zoom: int = 3,
    prefer_backpack: bool = True,
    _lookaround: Any = None,
) -> list[dict[str, Any]]:
    """Fetch Apple Look Around cubemap faces (preferring backpack alleys) and project."""
    validate_geo(lat, lon, radius_m)
    bearings = _validate_lens(headings, pitch, fov)
    la = _lookaround if _lookaround is not None else _load_lookaround_module()
    try:
        tile = la.get_coverage_tile_by_latlon(lat, lon)
    except (requests.RequestException, OSError, RuntimeError, ValueError) as exc:
        raise StreetApiError(f"Look Around tile lookup failed: {exc}") from exc
    picked = _pick_pano(getattr(tile, "panos", None) or [], lat, lon, radius_m, prefer_backpack)
    if picked is None:
        return []
    pano, dist = picked
    auth = la.Authenticator()
    faces: list[Image.Image] = []
    for face_idx in range(4):
        try:
            raw = la.get_panorama_face(pano, face_idx, zoom=zoom, auth=auth)
        except (requests.RequestException, OSError, RuntimeError, ValueError) as exc:
            raise StreetApiError(f"Look Around face {face_idx} failed: {exc}") from exc
        faces.append(decode_image_bytes(raw))
    arr = np.asarray(stitch_lookaround_sides(faces, pano.camera_metadata))
    center_deg = (math.degrees(safe_float(getattr(pano, "heading", 0.0)) or 0.0) + 180.0) % 360.0
    ctype = getattr(getattr(pano, "coverage_type", None), "name", None)
    date_val = getattr(pano, "date", None)
    date_str = str(date_val)[:10] if date_val is not None else None
    pano_stem = safe_stem(getattr(pano, "id", "pano"), 32, "pano")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    views: list[dict[str, Any]] = []
    for idx, heading in enumerate(bearings):
        yaw_offset = (heading - center_deg) % 360.0
        rendered = Image.fromarray(equirect_to_perspective(arr, yaw_offset, fov, -pitch))
        target = safe_output_path(root, f"lookaround_{pano_stem}_{_heading_tag(heading)}_{idx}.jpg")
        if _save_ok(target, rendered):
            views.append({
                "source": "lookaround", "path": str(target),
                "lat": float(pano.lat), "lon": float(pano.lon), "heading": heading,
                "panoid": str(pano.id), "date": date_str, "distance_m": round(dist, 2),
                "coverage_type": ctype, "status": "ok",
            })
    return views
