"""Reverse-image query prep: exact quarter turns, pre-RIS upscaling, optional mask.

Reverse engines key on edges, so a 64px phone thumbnail returns nothing useful
and a sideways photo returns the wrong scene entirely.  Both fixes are applied
here, before any engine sees the bytes, and every step degrades to the plain
source image instead of failing the tool call.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

DEFAULT_MIN_SIDE = 220
UPSCALED_NAME = "reverse_up.png"
# Pillow's transpose operations are lossless quarter turns; no pixels are cropped.
TRANSPOSE = {
    90: Image.Transpose.ROTATE_90,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_270,
}
ROTATIONS = frozenset({0, 90, 180, 270})


def rotation_deg(value: object) -> int:
    """Boundary parse: only exact quarter turns keep the scene axis-aligned."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in ROTATIONS:
        raise ValueError(f"rotate_deg must be one of 0/90/180/270: {value!r}")
    return value


def rotate_pil(image: Image.Image, rotate_deg: int) -> Image.Image:
    """Quarter-turn an image counter-clockwise (matching Pillow's transpose)."""
    transpose = TRANSPOSE.get(rotation_deg(rotate_deg))
    return image if transpose is None else image.transpose(transpose)


def _validate_min_side(min_side: int) -> int:
    if isinstance(min_side, bool) or not isinstance(min_side, int) or min_side < 1:
        raise ValueError(f"min_side must be a positive int: {min_side!r}")
    return min_side


def _upscaled(image: Image.Image, min_side: int) -> Image.Image:
    width, height = image.size
    short = min(width, height)
    if short >= min_side:
        return image
    scale = min_side / short
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def _atomic_png(image: Image.Image, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=".png", dir=dest.parent)
    os.close(fd)
    try:
        image.save(tmp, format="PNG")
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return dest


def _masked(path: Path, out_dir: Path) -> Path | None:
    """Foreground mask when cv2 + the YOLO weights are available, else None.

    Masking is an optimisation: a missing optional dependency must fall back to
    the unmasked (but upscaled) query rather than abort the reverse search.
    """
    try:
        from . import _match_mask

        masked = _match_mask.prepare_match_query(path, out_dir, auto_mask=True)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None
    return None if masked == path else masked


def prepare_reverse_image(
    source: Path, out_dir: Path, min_side: int = DEFAULT_MIN_SIDE,
) -> Path:
    """Return the bytes to upload: upscaled, and masked when a person is obvious."""
    src = Path(source).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"reverse query missing: {src}")
    limit = _validate_min_side(min_side)
    out = Path(out_dir).expanduser()
    with Image.open(src) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        small = min(image.size) < limit
        resized = _upscaled(image, limit)
    working = _atomic_png(resized, out / UPSCALED_NAME) if small else src
    return _masked(working, out) or working
