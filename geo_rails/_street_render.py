"""Image decode/save helpers plus equirect projection for street imagery."""

from __future__ import annotations

import io
import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from ._street_errors import StreetApiError

TIMEOUT, MIN_STD = 15.0, 10.0
DEFAULT_W, DEFAULT_H = 1024, 768


def _image_ok(image: Image.Image) -> bool:
    array = np.asarray(image.convert("RGB"))
    return array.ndim == 3 and min(array.shape[:2]) >= 32 and float(array.std()) > MIN_STD


def _fetch_image(session: requests.Session, url: str,
                 headers: dict[str, str] | None = None) -> Image.Image:
    reply = session.get(url, headers=headers, timeout=TIMEOUT)
    reply.raise_for_status()
    if not reply.content:
        raise StreetApiError(f"empty image body: {url}")
    try:
        image = Image.open(io.BytesIO(reply.content))
        image.load()
    except OSError as exc:
        raise StreetApiError(f"cannot decode image: {url}") from exc
    return image.convert("RGB")


def _save_ok(target: Path, image: Image.Image) -> bool:
    if not _image_ok(image):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".jpg", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            image.save(handle, format="JPEG", quality=92)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return True


def equirect_to_perspective(image: np.ndarray, yaw_deg: float,
                            fov_deg: float = 90.0,
                            pitch_deg: float = 0.0) -> np.ndarray:
    """Project an equirect pano; positive pitch looks upward (camera tilts up)."""
    height, width = image.shape[:2]
    focal = (DEFAULT_W / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    x = (np.arange(DEFAULT_W, dtype=np.float32)[None, :]
         + np.zeros((DEFAULT_H, 1), dtype=np.float32) - DEFAULT_W / 2.0)
    y = (np.arange(DEFAULT_H, dtype=np.float32)[:, None]
         + np.zeros((1, DEFAULT_W), dtype=np.float32) - DEFAULT_H / 2.0)
    z = np.full_like(x, focal, dtype=np.float32)
    pitch = math.radians(pitch_deg)
    y_rot = y * math.cos(pitch) - z * math.sin(pitch)
    z_rot = y * math.sin(pitch) + z * math.cos(pitch)
    lon = math.radians(yaw_deg) + np.arctan2(x, z_rot)
    lat = np.arctan2(-y_rot, np.sqrt(x * x + z_rot * z_rot))
    map_x = ((np.degrees(lon) + 180.0) % 360.0) / 360.0 * (width - 1)
    map_y = (0.5 - np.degrees(lat) / 180.0) * (height - 1)
    return cv2.remap(image, map_x.astype(np.float32), map_y.astype(np.float32),
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
