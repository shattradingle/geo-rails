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


def _comparable_hash(stats: tuple[int | None, float]) -> int | None:
    bits, std = stats
    if bits is None or std < MIN_IMAGE_STD or not MIN_HASH_BITS <= bits.bit_count() <= MAX_HASH_BITS:
        return None
    return bits


class ReferenceGuard:
    """Compare indexed files against one query. Never carry decisions to another search."""

    def __init__(self, query: Path):
        self.digest = _sha256_file(query)
        stats = _gray_stats(query)
        if stats[0] is None:
            raise ValueError("unreadable query image")
        self._hash = _comparable_hash(stats)
        self._checked: dict[tuple[str, str], bool] = {}

    def accepts(self, path: str, expected: str) -> bool:
        if expected == self.digest:
            return False
        key = (path, expected)
        if key not in self._checked:
            self._checked[key] = self._check(Path(path), expected)
        return self._checked[key]

    def _check(self, path: Path, expected: str) -> bool:
        try:
            if not path.is_file() or _sha256_file(path) != expected:
                return False
            stats = _gray_stats(path)
        except OSError:
            return False
        if stats[0] is None:
            return False
        other = _comparable_hash(stats)
        return (self._hash is None or other is None
                or (self._hash ^ other).bit_count() > MAX_DHASH_HAMMING)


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
            if _sha256_file(q_path) == _sha256_file(c_path):
                return {**out, "same_image_match": True, "same_image_reason": "exact_sha256", "dhash_hamming": 0}
            qh = _comparable_hash(_gray_stats(q_path))
            ch = _comparable_hash(_gray_stats(c_path))
        except OSError:
            qh = ch = None
        if qh is not None and ch is not None:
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
