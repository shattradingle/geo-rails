"""Image decode/save helpers plus equirect projection for street imagery."""

from __future__ import annotations

import io
import math
import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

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


_STAGE_LOCK = threading.Lock()


def _seq_num(name: str, prefix: str) -> int | None:
    for tag in (prefix, f"_{prefix}"):
        if name.startswith(tag) and name[len(tag) : len(tag) + 2].isdigit():
            return int(name[len(tag) : len(tag) + 2])
    return None


def next_seq(out_dir: Path, prefix: str) -> int:
    """Return the next 1-based sequence for files/stages matching ``<prefix>NN``."""
    with _STAGE_LOCK:
        if not out_dir.is_dir():
            return 1
        seqs = [num for entry in out_dir.iterdir()
                if (num := _seq_num(entry.name, prefix)) is not None]
        return max(seqs, default=0) + 1


def stage_views(out_dir: Path, stage_name: str, prefix: str,
                fetch: Callable[[Path], list[dict[str, Any]]]
                ) -> list[dict[str, Any]]:
    """Fetch into a private stage, then prefix-move files up to ``out_dir``."""
    with _STAGE_LOCK:
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = {p.name for p in out_dir.iterdir()}
        stage = out_dir / stage_name
        actual_prefix = prefix
        bump = 2
        while stage.exists() or any(name.startswith(actual_prefix) for name in existing):
            stage = out_dir / f"{stage_name}_{bump}"
            actual_prefix = f"{prefix.rstrip('_')}_{bump}_"
            bump += 1
        stage.mkdir()
    try:
        views = fetch(stage)
        moved: dict[Path, Path] = {}
        for src in stage.iterdir():
            if src.is_file():
                dest = out_dir / f"{actual_prefix}{src.name}"
                src.replace(dest)
                moved[src.resolve()] = dest
        for view in views:
            raw_path = view.get("path")
            if isinstance(raw_path, str):
                moved_path = moved.get(Path(raw_path).resolve())
                if moved_path is not None:
                    view["path"] = str(moved_path)
    finally:
        # Leave externally-created paths alone; only clean an empty private stage.
        if stage.is_dir() and not any(stage.iterdir()):
            stage.rmdir()
    return views


def zoom_center(image: Image.Image, fov: float,
                base_fov: float = 90.0) -> Image.Image:
    """Center-crop a rectilinear frame to emulate a narrower lens.

    ggpht tiles are rendered at a fixed base FOV, so a requested narrower FOV
    must be simulated by cropping the projection centre.
    """
    if not 10.0 <= fov <= 150.0:
        raise ValueError(f"fov must be within 10..150: {fov}")
    if not 10.0 <= base_fov <= 150.0:
        raise ValueError(f"base_fov must be within 10..150: {base_fov}")
    if fov >= base_fov - 5.0:
        return image
    scale = math.tan(math.radians(fov / 2.0)) / math.tan(
        math.radians(base_fov / 2.0))
    width, height = image.size
    box_w, box_h = width * scale, height * scale
    left, top = round((width - box_w) / 2.0), round((height - box_h) / 2.0)
    right = min(width, max(left + 1, round((width + box_w) / 2.0)))
    bottom = min(height, max(top + 1, round((height + box_h) / 2.0)))
    crop = image.crop((left, top, right, bottom))
    return crop.resize(image.size, Image.Resampling.LANCZOS)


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
