"""Query-side VPR variants: 80% centre crop and mirrored view, blended in.

A blind query drifts from the Street View reference (person or lyric overlay,
tighter framing), and field retrievers recover pairs by mixing the centre crop
back into the global vector and by also testing the mirrored photo. Both stages
reuse the one embedding batch that is already being paid for.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = (
    "FLIP_KEY", "MIN_SIDE_PX", "QueryVariants", "blend_query_vector", "blend_target",
    "query_variant_paths", "stage",
)

MIN_SIDE_PX = 40
MIN_CROP_SIDE_PX = 32
DEFAULT_CENTER_FRAC = 0.80
DEFAULT_BLEND_WEIGHT = 0.35
FLIP_KEY = "::flip"  # suffix that marks the stashed mirrored query vector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryVariants:
    """Staged query images; ``None`` means that variant was unusable."""

    center: Path | None = None
    flip: Path | None = None

    def paths(self) -> tuple[Path, ...]:
        return tuple(p for p in (self.center, self.flip) if p is not None)

    def flip_key(self, target: Path | str) -> str:
        """Vector-dict key for the mirrored query, popped before ranking."""
        return f"{target}{FLIP_KEY}"


def query_variant_paths(
    target: Path | str, tmp_dir: Path | str, center_frac: float = DEFAULT_CENTER_FRAC
) -> tuple[Path | None, Path | None]:
    """Write the centre crop and the horizontal flip; (None, None) when unusable."""
    import cv2

    if not 0.2 <= center_frac < 1.0:
        raise ValueError(f"center_frac must be in [0.2, 1.0): {center_frac}")
    src, out_dir = Path(target), Path(tmp_dir)
    image = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if image is None:
        return None, None
    height, width = image.shape[:2]
    if min(height, width) < MIN_SIDE_PX:
        return None, None
    out_dir.mkdir(parents=True, exist_ok=True)
    crop_h = max(MIN_CROP_SIDE_PX, min(height, int(height * center_frac)))
    crop_w = max(MIN_CROP_SIDE_PX, min(width, int(width * center_frac)))
    top, left = (height - crop_h) // 2, (width - crop_w) // 2
    center = out_dir / f"center_{src.stem}.jpg"
    if not cv2.imwrite(str(center), image[top : top + crop_h, left : left + crop_w]):
        center = None
    flip = out_dir / f"flip_{src.stem}.jpg"
    if not cv2.imwrite(str(flip), cv2.flip(image, 1)):
        flip = None
    return center, flip


def _unit(vector: np.ndarray) -> np.ndarray | None:
    """L2-normalise, or None when the vector is unusable (non-finite/zero)."""
    flat = np.asarray(vector, dtype=np.float64).reshape(-1)
    if flat.size == 0 or not np.all(np.isfinite(flat)):
        return None
    norm = float(np.linalg.norm(flat))
    return None if norm <= 1e-12 else flat / norm


def blend_query_vector(
    full_vec: np.ndarray, center_vec: np.ndarray | None, weight: float = DEFAULT_BLEND_WEIGHT
) -> np.ndarray:
    """Mix the centre-crop descriptor into the full-frame one; unit length out."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"blend weight must be in [0, 1]: {weight}")
    full = _unit(full_vec)
    if full is None:
        raise ValueError("full query vector must be finite and non-zero")
    center = None if center_vec is None else _unit(center_vec)
    if center is None or center.size != full.size:
        return full
    blended = _unit((1.0 - weight) * full + weight * center)
    if blended is None:  # mirrored pair cancels exactly; keep the plain frame
        logger.debug("query blend degenerated to a zero vector; keeping full frame")
        return full
    return blended


def stage(
    target: Path | str, tmp_dir: Path | str, center_frac: float = DEFAULT_CENTER_FRAC
) -> QueryVariants:
    """Stage both variants under one name so callers can add them to a batch."""
    center, flip = query_variant_paths(target, tmp_dir, center_frac)
    return QueryVariants(center=center, flip=flip)


def blend_target(
    vecs: dict[str, np.ndarray],
    target: Path,
    staged: QueryVariants,
    weight: float = DEFAULT_BLEND_WEIGHT,
) -> None:
    """Rewrite the target vector to the blend and stash the mirrored copy."""
    key = str(target)
    full = vecs.get(key)
    if full is None:
        return  # caller reports the omission loudly; nothing to blend here
    center = vecs.get(str(staged.center)) if staged.center is not None else None
    vecs[key] = blend_query_vector(full, center, weight)
    flip = vecs.get(str(staged.flip)) if staged.flip is not None else None
    if flip is not None:
        vecs[staged.flip_key(key)] = flip
