"""Structured full/road/mid crops for zero-shot street-furniture probes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2

NIGHT_LUMA = 40.0


class ProbeError(ValueError):
    """The source image cannot be decoded or a probe crop cannot be encoded."""


@dataclass(frozen=True)
class Probe:
    name: str
    path: Path


def _write_crop(path: Path, image: object) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ProbeError(f"cannot encode crop {path}")
    path.write_bytes(encoded.tobytes())


def _night_enhanced(frame: object) -> object:
    """Lift shadow detail only on genuinely dark frames; daytime crops stay raw."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(grey.mean()) >= NIGHT_LUMA:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    light, a, b = cv2.split(lab)
    light = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(light)
    return cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)


def build_probes(image_path: str | os.PathLike[str], out_dir: Path) -> list[Probe]:
    """Full frame plus lower-half road/lines and mid-band poles/signs/plates."""
    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"image missing: {source}")
    frame = cv2.imread(str(source))
    if frame is None:
        raise ProbeError(f"cannot read image: {source}")
    frame = _night_enhanced(frame)
    height, width = frame.shape[:2]
    road = frame[height // 2 :, :]
    mid = frame[height // 4 : (3 * height) // 4, :]
    full_path, road_path, mid_path = (
        out_dir / "full.png", out_dir / "road.png", out_dir / "mid.png"
    )
    _write_crop(full_path, frame)
    _write_crop(road_path, road)
    _write_crop(mid_path, mid)
    return [Probe("full", full_path), Probe("road", road_path), Probe("mid", mid_path)]
