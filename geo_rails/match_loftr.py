"""Dense detector-free LoFTR matcher fallback for dark/dusk or steeply tilted facades."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import match_lg, rectify
from ._geoclip_assets import AIDET_PYTHON as AIDET_PYTHON

ROOT = Path(__file__).resolve().parents[1]
MAX_SIDE = 640
RANSAC_PX = 4.0
CONF_MIN = 0.70
MIN_SPREAD_AREA = 0.08
MIN_MATCHES = 8


def _load_gray(path: Path, max_side: int = MAX_SIDE) -> np.ndarray:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise OSError(f"cannot decode image: {path}")
    h, w = gray.shape[:2]
    if min(h, w) < 16:
        raise OSError(f"image too small for LoFTR ({w}x{h}): {path}")
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        gray = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    # LoFTR requires dimensions divisible by 8.
    nh, nw = (gray.shape[0] // 8) * 8, (gray.shape[1] // 8) * 8
    return gray[:nh, :nw]


def _gray_tensor(gray: np.ndarray) -> Any:
    import torch

    return torch.from_numpy(gray).float().div(255.0)[None, None]


def _verified_inliers(kp0: np.ndarray, kp1: np.ndarray, shape: tuple[int, int]) -> int:
    """Compute RANSAC homography inliers and reject tightly clustered repetitive texture."""
    if len(kp0) < MIN_MATCHES:
        return 0
    src = np.float32(kp0).reshape(-1, 1, 2)
    dst = np.float32(kp1).reshape(-1, 1, 2)
    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX)
    if matrix is None or mask is None:
        return 0
    inlier_mask = mask.ravel().astype(bool)
    count = int(inlier_mask.sum())
    if count < MIN_MATCHES:
        return 0
    pts = kp0[inlier_mask]
    h, w = max(1, shape[0]), max(1, shape[1])
    span_w = float(pts[:, 0].max() - pts[:, 0].min()) / w
    span_h = float(pts[:, 1].max() - pts[:, 1].min()) / h
    if span_w * span_h < MIN_SPREAD_AREA:
        return 0
    return count


def _load_loftr() -> Any:
    import kornia.feature as kfeat

    return kfeat.LoFTR(pretrained="outdoor").eval()


def _match_pair(target_t: Any, cand_t: Any, shape: tuple[int, int], matcher: Any, conf_min: float) -> tuple[int, int]:
    try:
        import torch
        ctx = torch.no_grad()
    except ImportError:
        import contextlib
        ctx = contextlib.nullcontext()
    with ctx:
        out = matcher({"image0": target_t, "image1": cand_t})
    kp0 = out["keypoints0"].detach().cpu().numpy()
    kp1 = out["keypoints1"].detach().cpu().numpy()
    conf = out["confidence"].detach().cpu().numpy()
    keep = conf >= conf_min
    kp0_k, kp1_k = kp0[keep], kp1[keep]
    return int(len(kp0_k)), _verified_inliers(kp0_k, kp1_k, shape)


def run_worker(
    target: Path,
    candidates: list[Path],
    *,
    matcher: Any = None,
    conf_min: float = CONF_MIN,
    max_side: int = MAX_SIDE,
    _tensor_fn: Any = None,
) -> dict[str, object]:
    """Run dense LoFTR matching inside the aidet worker process."""
    model = matcher if matcher is not None else _load_loftr()
    to_t = _tensor_fn if _tensor_fn is not None else _gray_tensor
    target_gray = _load_gray(target, max_side)
    target_t = to_t(target_gray)
    results: list[dict[str, object]] = []
    for path in candidates:
        try:
            cand_gray = _load_gray(path, max_side)
            good, inliers = _match_pair(target_t, to_t(cand_gray), target_gray.shape[:2], model, conf_min)
        except (OSError, RuntimeError, cv2.error, ValueError) as exc:
            results.append(asdict(match_lg.LightGlueMatch(str(path), 0, 0, f"{type(exc).__name__}: {exc}")))
            continue
        results.append(asdict(match_lg.LightGlueMatch(str(path), good, inliers)))
    return {"feature": "loftr", "target": str(target), "results": results}


def worker_op(cache: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Warm-daemon handler registered in geo_rails._aidet_worker."""
    target = str(payload.get("target") or "")
    cands = payload.get("candidates")
    if not target or not isinstance(cands, list) or not all(isinstance(p, str) for p in cands):
        raise ValueError("loftr op requires target and candidate path strings")
    model = cache.get("loftr:outdoor", _load_loftr)
    return run_worker(Path(target), [Path(p) for p in cands], matcher=model)


def match_loftr(
    target_path: str | os.PathLike[str],
    candidate_paths: list[str | os.PathLike[str]],
    *,
    timeout: float = 120.0,
    python_exe: Path | None = None,
) -> list[match_lg.LightGlueMatch]:
    """Batch candidates into one LoFTR worker call (daemon first, subprocess fallback)."""
    target = Path(target_path)
    if not target.is_file():
        raise FileNotFoundError(f"target image missing: {target}")
    candidates = [Path(p) for p in candidate_paths]
    if not candidates:
        raise ValueError("no candidate images supplied")
    if python_exe is None:
        from . import _aidet_client
        daemon_res = _aidet_client.call_aidet(
            "loftr", {"target": str(target), "candidates": [str(p) for p in candidates]},
            timeout=timeout,
        )
        if isinstance(daemon_res, dict) and isinstance(daemon_res.get("results"), list) and daemon_res["results"]:
            return [match_lg._parse_result(item) for item in daemon_res["results"]]
    exe = python_exe or AIDET_PYTHON
    if not exe.is_file():
        raise match_lg.LightGlueError(f"aidet interpreter missing: {exe}")
    cmd = [str(exe), "-m", "geo_rails.match_loftr", "--worker", "--target", str(target), "--candidates", *map(str, candidates)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT, env=os.environ | {"PYTHONPATH": str(ROOT)}, check=False)
    except subprocess.TimeoutExpired as exc:
        raise match_lg.LightGlueError(f"LoFTR worker exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise match_lg.LightGlueError(f"LoFTR worker rc={proc.returncode}: {proc.stderr.strip()[-300:]}")
    return match_lg.parse_payload(proc.stdout)


def dense_rescue(
    target: Path, sparse: list[match_lg.LightGlueMatch], *,
    timeout: float = 120.0, python_exe: Path | None = None,
) -> list[match_lg.LightGlueMatch]:
    """Rescue gray-zone sparse matches (<12 inliers) on dark or steeply tilted queries."""
    if not sparse or max(m.inliers for m in sparse) >= 12:
        return sparse
    bgr = cv2.imread(str(target), cv2.IMREAD_COLOR)
    if bgr is None:
        return sparse
    is_dark = float(bgr.mean()) < 85.0
    top_cands = [Path(m.path) for m in sorted(sparse, key=lambda r: (r.inliers, r.matches), reverse=True)[:4] if Path(m.path).is_file()]
    if not top_cands:
        return sparse
    with tempfile.TemporaryDirectory() as tmp:
        try:
            rect_info = rectify.rectify_facade(target, Path(tmp) / "rect.jpg")
        except (OSError, ValueError, RuntimeError, cv2.error):
            rect_info = {"rectified": False, "path": str(target)}
        query_for_dense = Path(rect_info["path"]) if rect_info.get("rectified") else target
        if not is_dark and not rect_info.get("rectified"):
            return sparse
        try:
            dense_rows = match_loftr(query_for_dense, top_cands, timeout=timeout, python_exe=python_exe)
        except (match_lg.LightGlueError, OSError, RuntimeError, ValueError):
            return sparse
    by_path = {str(Path(r.path).resolve()): r for r in dense_rows}
    merged: list[match_lg.LightGlueMatch] = []
    for row in sparse:
        alt = by_path.get(str(Path(row.path).resolve()))
        if alt is not None and (alt.inliers, alt.matches) > (row.inliers, row.matches):
            merged.append(match_lg.LightGlueMatch(row.path, alt.matches, alt.inliers, alt.error))
        else:
            merged.append(row)
    return merged


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="geo-rails.match_loftr")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--target", required=True)
    parser.add_argument("--candidates", nargs="+", required=True)
    args = parser.parse_args(argv)
    try:
        payload = run_worker(Path(args.target), [Path(p) for p in args.candidates])
    except (match_lg.LightGlueError, OSError, RuntimeError, ValueError) as exc:
        print(f"match_loftr: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
