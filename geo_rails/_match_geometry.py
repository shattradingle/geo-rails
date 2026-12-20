"""Independent spatial support for sparse feature matches."""

import cv2
import numpy as np


def spatial_inliers(src: np.ndarray, dst: np.ndarray, src_area: float, dst_area: float,
                    ransac_px: float) -> int:
    """Count each image pixel once. Reject fits supported by a tiny patch or line."""
    if len(src) < 8 or len(src) != len(dst) or min(src_area, dst_area) <= 0:
        return 0
    src, dst = np.float32(src).reshape(-1, 2), np.float32(dst).reshape(-1, 2)
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        return 0
    # SIFT may assign several orientations to the same keypoint. One repeated
    # window corner must not cast multiple votes for a homography.
    used_src, used_dst, keep = set(), set(), []
    for i, (a, b) in enumerate(zip(np.rint(src), np.rint(dst), strict=True)):
        left, right = tuple(a), tuple(b)
        if left not in used_src and right not in used_dst:
            keep.append(i)
            used_src.add(left)
            used_dst.add(right)
    if len(keep) < 8:
        return 0
    src, dst = src[keep], dst[keep]
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return 0
    support = mask.ravel().astype(bool)
    if support.sum() < 8:
        return 0
    for points, area in ((src, src_area), (dst, dst_area)):
        pts = points[support]
        # A few large-scale keypoints can sit outside a tiny matched patch.
        # Require spread in the central 80% too, independent of those extremes.
        lo, hi = np.percentile(pts, [10, 90], axis=0)
        if min(float(np.prod(hi - lo)), cv2.contourArea(cv2.convexHull(pts))) < 0.01 * area:
            return 0
    return int(support.sum())
