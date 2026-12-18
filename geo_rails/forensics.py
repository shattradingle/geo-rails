"""Forensic image metadata, embedded-thumbnail crop detection, filename & C2PA checks.

Extracts zero-cost OSINT intelligence before running any remote API or VLM call:
- EXIF GPS (lat, lon, altitude, camera heading) and camera intrinsics (35mm focal -> FOV)
- Capture timestamp + UTC offset -> compatible longitudinal timezone band
- Embedded EXIF thumbnail extraction & dHash/aspect comparison to catch uncropped originals
- Smartphone/camera/messenger filename pattern parsing (Pixel UTC, IMG_, WhatsApp, DJI)
- C2PA / AI-generation marker scanning in JPEG/PNG/WebP headers
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image

from . import photogrammetry

__all__ = [
    "analyze_image_forensics",
    "parse_filename_metadata",
    "scan_provenance_markers",
    "utc_offset_longitude_band",
]

_TAG_BY_NAME = {name: tag for tag, name in ExifTags.TAGS.items()}
_GPS_TAG_BY_ID = dict(ExifTags.GPSTAGS)

_FILENAME_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("google_pixel_utc", "UTC", re.compile(r"PXL_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})")),
    ("android_img", "local", re.compile(r"(?:IMG|VID|MVIMG)_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})")),
    ("whatsapp", "local", re.compile(r"WhatsApp (?:Image|Video) (\d{4})-(\d{2})-(\d{2}) at (\d{2})\.(\d{2})\.(\d{2})")),
    ("screenshot", "local", re.compile(r"Screenshot[_-](\d{4})-?(\d{2})-?(\d{2})[_-](\d{2})[-.]?(\d{2})[-.]?(\d{2})")),
    ("compact_ts", "unknown", re.compile(r"(?<!\d)(20\d{2})(0[1-9]|1[0-2])([0-2]\d|3[01])[_-]([01]\d|2[0-3])([0-5]\d)([0-5]\d)(?!\d)")),
)

_DEVICE_PREFIXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("DJI drone", re.compile(r"^DJI_\d{4}", re.IGNORECASE)),
    ("GoPro", re.compile(r"^(?:GOPR|GH\d{2}|GX\d{2})\d{4}", re.IGNORECASE)),
    ("Sony/Nikon DSLR", re.compile(r"^DSC[F_]?\d{4}", re.IGNORECASE)),
    ("Apple iPhone/iPad", re.compile(r"^IMG_\d{4}\.(?:heic|jpg|jpeg|mov)$", re.IGNORECASE)),
)

_AI_HINTS = (
    b"c2pa",
    b"jumb",
    b"trainedAlgorithmicMedia",
    b"compositeWithTrainedAlgorithmicMedia",
    b"Midjourney",
    b"Stable Diffusion",
    b"ComfyUI",
    b"DALL-E",
    b"SynthID",
)


def _rational_to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else None
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        den = float(val.denominator)
        return float(val.numerator) / den if abs(den) > 1e-12 else None
    if isinstance(val, tuple) and len(val) == 2:
        den = float(val[1])
        return float(val[0]) / den if abs(den) > 1e-12 else None
    return None


def _dms_to_deg(dms: Any, ref: str | None) -> float | None:
    if not isinstance(dms, (list, tuple)) or len(dms) != 3:
        return None
    vals = [_rational_to_float(x) for x in dms]
    if any(v is None for v in vals):
        return None
    deg = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
    if ref and ref.strip().upper() in {"S", "W"}:
        deg = -deg
    return round(deg, 7)


def _extract_gps(exif: Image.Exif) -> dict[str, Any]:
    try:
        gps_ifd = exif.get_ifd(ExifTags.IFD.GPSInfo)
    except (KeyError, AttributeError, ValueError):
        return {}
    if not gps_ifd:
        return {}
    named = {_GPS_TAG_BY_ID.get(k, str(k)): v for k, v in gps_ifd.items()}
    lat = _dms_to_deg(named.get("GPSLatitude"), named.get("GPSLatitudeRef"))
    lon = _dms_to_deg(named.get("GPSLongitude"), named.get("GPSLongitudeRef"))
    out: dict[str, Any] = {}
    if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
        out["lat"] = lat
        out["lon"] = lon
    alt = _rational_to_float(named.get("GPSAltitude"))
    if alt is not None:
        if named.get("GPSAltitudeRef") in (1, b"\x01"):
            alt = -alt
        out["altitude_m"] = round(alt, 2)
    heading = _rational_to_float(named.get("GPSImgDirection"))
    if heading is not None:
        out["img_direction_deg"] = round(heading % 360.0, 2)
    return out


def utc_offset_longitude_band(offset_str: str) -> dict[str, Any] | None:
    """Map an EXIF UTC offset like '+09:00' or '-05:00' to a solar longitude band."""
    m = re.match(r"^\s*([+-])(\d{2}):?(\d{2})\s*$", offset_str or "")
    if not m:
        return None
    sign = 1.0 if m.group(1) == "+" else -1.0
    hours = sign * (int(m.group(2)) + int(m.group(3)) / 60.0)
    if not -12.0 <= hours <= 14.0:
        return None
    center_lon = hours * 15.0
    if center_lon > 180.0:
        center_lon -= 360.0
    return {
        "utc_offset_hours": round(hours, 2),
        "center_lon": round(center_lon, 1),
        "lon_band": [round(max(-180.0, center_lon - 22.5), 1), round(min(180.0, center_lon + 22.5), 1)],
    }


def parse_filename_metadata(path: str | Path) -> dict[str, Any]:
    """Infer timestamp and device hints from standard camera/messenger filenames."""
    name = Path(path).name
    out: dict[str, Any] = {"filename": name}
    for source, tz_kind, pat in _FILENAME_PATTERNS:
        m = pat.search(name)
        if not m:
            continue
        y, mo, d, hh, mm, ss = (int(x) for x in m.groups())
        try:
            iso = datetime(y, mo, d, hh, mm, ss).isoformat()
        except ValueError:
            continue
        out["timestamp_inferred"] = iso
        out["timestamp_source"] = source
        out["timestamp_tz_kind"] = tz_kind
        break
    for device, pat in _DEVICE_PREFIXES:
        if pat.search(name):
            out["device_pattern"] = device
            break
    return out


def _scan_provenance_bytes(raw: bytes) -> dict[str, Any]:
    window = raw[:131_072] + (raw[-65_536:] if len(raw) > 131_072 else b"")
    low = window.lower()
    hits = [marker.decode("ascii") for marker in _AI_HINTS if marker.lower() in low]
    has_c2pa = any(h.lower() in {"c2pa", "jumb"} for h in hits)
    ai_markers = [h for h in hits if h.lower() not in {"c2pa", "jumb"}]
    return {
        "has_c2pa_box": has_c2pa,
        "ai_markers": ai_markers,
        "likely_synthetic": bool(ai_markers),
    }


def scan_provenance_markers(path: str | Path) -> dict[str, Any]:
    """Scan file header/tail bytes for C2PA content credentials and AI-tool markers."""
    return _scan_provenance_bytes(Path(path).read_bytes())


def _dhash64_pil(im: Image.Image) -> np.ndarray:
    small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    return (small[:, 1:] > small[:, :-1]).ravel()


def _extract_embedded_thumbnail(raw_bytes: bytes, main_im: Image.Image, save_thumb: Path | None) -> dict[str, Any]:
    """Find embedded JPEG thumbnail inside EXIF APP1 and check for crop/edit mismatch."""
    # Look for a second JPEG SOI (FFD8) inside the APP1 segment (first 64 KB).
    head = raw_bytes[:65_536]
    if not head.startswith(b"\xff\xd8"):
        return {"present": False}
    soi = head.find(b"\xff\xd8", 4)
    if soi < 0:
        return {"present": False}
    eoi = head.find(b"\xff\xd9", soi + 2)
    if eoi < 0:
        return {"present": False}
    thumb_bytes = head[soi : eoi + 2]
    try:
        with Image.open(BytesIO(thumb_bytes)) as thumb:
            thumb_rgb = thumb.convert("RGB")
            tw, th = thumb_rgb.size
            mw, mh = main_im.size
            dist = int(np.count_nonzero(_dhash64_pil(main_im) != _dhash64_pil(thumb_rgb)))
            aspect_main = mw / max(1.0, float(mh))
            aspect_thumb = tw / max(1.0, float(th))
            aspect_diff = abs(aspect_main - aspect_thumb) / max(aspect_main, 1e-4)
            mismatch = dist >= 16 or aspect_diff >= 0.12
            saved = ""
            if save_thumb is not None:
                save_thumb.parent.mkdir(parents=True, exist_ok=True)
                thumb_rgb.save(save_thumb, format="JPEG", quality=92)
                saved = str(save_thumb)
            return {
                "present": True,
                "size": [tw, th],
                "dhash_dist": dist,
                "aspect_diff_ratio": round(aspect_diff, 3),
                "possible_crop_or_edit": mismatch,
                "saved_path": saved,
            }
    except (OSError, ValueError):
        return {"present": False}


def _extract_camera_and_time(exif: Image.Exif, width: int, height: int) -> dict[str, Any]:
    sub = {}
    try:
        sub = dict(exif.get_ifd(ExifTags.IFD.Exif))
    except (KeyError, AttributeError, ValueError):
        sub = {}
    merged = {**dict(exif), **sub}

    def get_str(name: str) -> str | None:
        val = merged.get(_TAG_BY_NAME.get(name, -1))
        return str(val).strip() if val is not None and str(val).strip() else None

    f35 = _rational_to_float(merged.get(_TAG_BY_NAME.get("FocalLengthIn35mmFilm", -1)))
    focal_mm = _rational_to_float(merged.get(_TAG_BY_NAME.get("FocalLength", -1)))
    hfov = vfov = None
    if f35 and 5.0 <= f35 <= 2000.0:
        hfov, vfov = photogrammetry.fov_from_equiv_focal(f35, (float(width), float(height)))
    offset_str = get_str("OffsetTimeOriginal") or get_str("OffsetTime")
    return {
        "make": get_str("Make"),
        "model": get_str("Model"),
        "software": get_str("Software"),
        "datetime_original": get_str("DateTimeOriginal") or get_str("DateTime"),
        "utc_offset": offset_str,
        "timezone_band": utc_offset_longitude_band(offset_str) if offset_str else None,
        "focal_length_mm": None if focal_mm is None else round(focal_mm, 2),
        "focal_length_35mm": None if f35 is None else round(f35, 1),
        "hfov_deg": hfov,
        "vfov_deg": vfov,
    }


def analyze_image_forensics(
    image_path: str | Path, *, save_thumbnail_to: str | Path | None = None
) -> dict[str, Any]:
    """Run full zero-network forensic extraction on a local image file."""
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"image not found: {src}")
    raw_bytes = src.read_bytes()
    with Image.open(BytesIO(raw_bytes)) as im:
        width, height = im.size
        fmt = im.format or src.suffix.lstrip(".").upper()
        exif = im.getexif()
        gps = _extract_gps(exif)
        camera = _extract_camera_and_time(exif, width, height)
        thumb = _extract_embedded_thumbnail(
            raw_bytes, im, Path(save_thumbnail_to) if save_thumbnail_to else None
        )
    return {
        "path": str(src),
        "format": fmt,
        "size": [width, height],
        "gps": gps,
        "has_gps": "lat" in gps and "lon" in gps,
        "camera": camera,
        "filename_clues": parse_filename_metadata(src),
        "embedded_thumbnail": thumb,
        "provenance": _scan_provenance_bytes(raw_bytes),
    }
