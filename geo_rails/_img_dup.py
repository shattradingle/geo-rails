"""Exact and perceptual near-duplicate detection for reference-image self-match guards."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

DHASH_SIZE = 8
MAX_DHASH_HAMMING = 6
MIN_IMAGE_STD = 4.0
MIN_HASH_BITS = 4
MAX_HASH_BITS = 60
SAME_IMAGE_DINO_SIM = 0.97


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gray_stats(path: Path) -> tuple[int | None, float]:
    """Compute a 64-bit dHash and grayscale std-dev; skip flat degenerate images."""
    try:
        with Image.open(path) as opened:
            gray = ImageOps.exif_transpose(opened).convert("L").resize(
                (DHASH_SIZE + 1, DHASH_SIZE), Image.Resampling.BILINEAR
            )
            pixels = gray.tobytes()
    except (OSError, ValueError):
        return None, 0.0
    n = len(pixels)
    mean = sum(pixels) / n if n else 0.0
    std = math.sqrt(sum((p - mean) ** 2 for p in pixels) / n) if n else 0.0
    bits = 0
    for row in range(DHASH_SIZE):
        base = row * (DHASH_SIZE + 1)
        for col in range(DHASH_SIZE):
            bits = (bits << 1) | (1 if pixels[base + col] > pixels[base + col + 1] else 0)
    return bits, std


def compute_dhash(path: Path) -> int | None:
    """Compute a 64-bit difference hash (dHash); return None if unreadable."""
    bits, _std = _gray_stats(path)
    return bits


def detect_same_image(
    query_path: str | Path,
    candidate_path: str | Path,
    *,
    dinov2_sim: float | None = None,
    max_hamming: int = MAX_DHASH_HAMMING,
    dino_threshold: float = SAME_IMAGE_DINO_SIM,
) -> dict[str, Any]:
    """Flag exact-byte, dHash near-duplicate, or near-identical embedding self-matches."""
    q_path, c_path = Path(query_path), Path(candidate_path)
    out: dict[str, Any] = {
        "same_image_match": False,
        "same_image_reason": None,
        "dhash_hamming": None,
    }
    if q_path.is_file() and c_path.is_file():
        try:
            if q_path.resolve() == c_path.resolve():
                return {**out, "same_image_match": True, "same_image_reason": "same_path", "dhash_hamming": 0}
            qh, q_std = _gray_stats(q_path)
            ch, c_std = _gray_stats(c_path)
            non_flat = q_std >= MIN_IMAGE_STD and c_std >= MIN_IMAGE_STD
            if non_flat and _sha256_file(q_path) == _sha256_file(c_path):
                return {**out, "same_image_match": True, "same_image_reason": "exact_sha256", "dhash_hamming": 0}
        except OSError:
            qh = ch = None
            non_flat = False
        if (
            non_flat
            and qh is not None
            and ch is not None
            and MIN_HASH_BITS <= qh.bit_count() <= MAX_HASH_BITS
            and MIN_HASH_BITS <= ch.bit_count() <= MAX_HASH_BITS
        ):
            dist = (qh ^ ch).bit_count()
            out["dhash_hamming"] = dist
            if dist <= max_hamming:
                out["same_image_match"] = True
                out["same_image_reason"] = f"dhash_hamming<={max_hamming}"
                return out
    if dinov2_sim is not None and dinov2_sim >= dino_threshold:
        out["same_image_match"] = True
        out["same_image_reason"] = f"dinov2_sim>={dino_threshold}"
    return out
