"""GeoCLIP continuous global geolocation with Haversine hotspot clustering.

Torch/CLIP inference runs in the aidet venv; this module imports safely under the
zero venv so the CLI can delegate to a subprocess worker.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._aidet_client import call_aidet
from ._geoclip_assets import (
    AIDET_PYTHON,
    ASSETS,
    CLIP_MODEL,
    GALLERY_CACHE,
    GALLERY_SIZE,
    LOGIT_SCALE_CACHE,
    cache_dir,
    ensure_weights,
    image_features_path,
    load_gallery,
)
from ._geoclip_types import (
    GeoClipResult,
    Hotspot,
    Prediction,
    parse_worker_output,
    parse_worker_payload,
)

__all__ = (
    "ASSETS", "CLIP_MODEL", "GALLERY_CACHE", "GALLERY_SIZE", "GeoClipResult",
    "Hotspot", "LOGIT_SCALE_CACHE", "Prediction", "cache_dir", "cluster_hotspots",
    "ensure_weights", "haversine_km", "image_features_path", "load_gallery",
    "parse_worker_output", "parse_worker_payload", "predict_geoclip",
)

ROOT = Path(__file__).resolve().parents[1]
EARTH_RADIUS_KM = 6371.0088
DEFAULT_CANDIDATES = 200

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km, used by the hotspot clusterer."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, max(0.0, h))))

def _pairwise_km(points: np.ndarray) -> np.ndarray:
    p1 = np.radians(points[:, 0])[:, None]
    p2 = np.radians(points[:, 0])[None, :]
    dp = p2 - p1
    dl = np.radians(points[:, 1][None, :] - points[:, 1][:, None])
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))

def _centroid(points: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Weighted spherical centroid so dateline-adjacent clusters stay sane."""
    lat, lon = np.radians(points[:, 0]), np.radians(points[:, 1])
    vec = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1
    )
    mean = np.average(vec, axis=0, weights=weights)
    norm = np.linalg.norm(mean)
    if norm == 0:
        return float(points[0, 0]), float(points[0, 1])
    mean /= norm
    return (
        float(np.degrees(np.arcsin(np.clip(mean[2], -1.0, 1.0)))),
        float(np.degrees(np.arctan2(mean[1], mean[0]))),
    )

def _check_cluster_inputs(
    points: np.ndarray, weights: np.ndarray, radius_km: float, max_points: int, top_k: int
) -> None:
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"gps must have shape (n, 2), got {points.shape}")
    if weights.shape != (points.shape[0],):
        raise ValueError("weights must match gps length")
    if not np.isfinite(points).all() or not np.isfinite(weights).all():
        raise ValueError("gps and weights must be finite")
    if not np.all(points[:, 0] >= -90) or not np.all(points[:, 0] <= 90):
        raise ValueError("latitude out of range")
    if not np.all(points[:, 1] >= -180) or not np.all(points[:, 1] <= 180):
        raise ValueError("longitude out of range")
    if (weights < 0).any() or radius_km <= 0 or max_points < 1 or top_k < 1:
        raise ValueError("weights must be non-negative and radius/limits positive")

def cluster_hotspots(
    gps: np.ndarray,
    weights: np.ndarray,
    *,
    radius_km: float = 100.0,
    max_points: int = DEFAULT_CANDIDATES,
    top_k: int = 5,
) -> tuple[Hotspot, ...]:
    """Union-find connected components within ``radius_km`` -> ranked hotspots."""
    points = np.asarray(gps, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if points.size == 0:
        return ()
    _check_cluster_inputs(points, w, radius_km, max_points, top_k)
    order = np.argsort(-w, kind="stable")[:max_points]
    pts, ws = points[order], w[order]
    parent = list(range(len(pts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    dist = _pairwise_km(pts)
    for i in range(len(pts)):
        for j in np.nonzero(dist[i, i + 1 :] <= radius_km)[0]:
            root_i, root_j = find(i), find(int(i + 1 + j))
            if root_i != root_j:
                parent[root_j] = root_i

    groups: dict[int, list[int]] = {}
    for i in range(len(pts)):
        groups.setdefault(find(i), []).append(i)
    hotspots: list[Hotspot] = []
    for members in groups.values():
        idx = np.asarray(members)
        total = float(ws[idx].sum())
        if total <= 0:
            continue
        lat, lon = _centroid(pts[idx], ws[idx])
        ranked = idx[np.argsort(-ws[idx], kind="stable")][:5]
        hotspots.append(
            Hotspot(
                lat=lat,
                lon=lon,
                probability=total,
                count=len(idx),
                bbox=(
                    float(pts[idx, 0].min()),
                    float(pts[idx, 1].min()),
                    float(pts[idx, 0].max()),
                    float(pts[idx, 1].max()),
                ),
                top_points=tuple(
                    Prediction(float(pts[k, 0]), float(pts[k, 1]), float(ws[k]))
                    for k in ranked
                ),
            )
        )
    hotspots.sort(key=lambda h: (-h.probability, -h.count))
    return tuple(hotspots[:top_k])

def _result_from_probs(image_path: str | os.PathLike[str], coords: np.ndarray,
                       probs: np.ndarray, chosen: np.ndarray, *,
                       backend: str, started: float, top_k: int,
                       radius_km: float) -> GeoClipResult:
    predictions = tuple(
        Prediction(float(coords[i, 0]), float(coords[i, 1]), float(probs[i]))
        for i in chosen[:top_k]
    )
    hotspots = cluster_hotspots(
        coords[chosen], probs[chosen], radius_km=radius_km, top_k=top_k
    )
    return GeoClipResult(str(image_path), backend, time.monotonic() - started,
                         predictions, hotspots)


def _torch_components() -> dict[str, Any]:
    """Expose the aidet-venv torch stack for the determinism regression test."""
    from ._geoclip_torch import COMPONENTS
    return COMPONENTS

def _cached_inference(
    image_path: str | os.PathLike[str], top_k: int, radius_km: float, root: Path
) -> GeoClipResult | None:
    """Numpy-only replay when gallery/CLIP features/logit scale are cached."""
    started = time.monotonic()
    image_path = Path(image_path)
    image_features = image_features_path(image_path, root)
    required = (root / GALLERY_CACHE, image_features, root / LOGIT_SCALE_CACHE)
    if not all(path.is_file() for path in required):
        return None
    coords = load_gallery(root)
    gallery = np.load(required[0])
    image = np.load(image_features)
    if gallery.shape != (len(coords), GALLERY_SIZE) or image.shape != (1, GALLERY_SIZE):
        return None
    gallery = gallery / np.linalg.norm(gallery, axis=1, keepdims=True)
    image = image / np.linalg.norm(image, axis=1, keepdims=True)
    logit_scale = float(np.load(required[2]).reshape(-1)[0])
    logits = math.exp(logit_scale) * (image @ gallery.T)[0]
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    chosen = np.argsort(-probs, kind="stable")[: max(DEFAULT_CANDIDATES, top_k)]
    return _result_from_probs(image_path, coords, probs, chosen, backend="cached-npy",
                              started=started, top_k=top_k, radius_km=radius_km)

def _local_stack() -> bool:
    return all(importlib.util.find_spec(name) is not None
               for name in ("torch", "transformers", "PIL"))

def _infer_local(
    image_path: str | os.PathLike[str], top_k: int, radius_km: float, root: Path
) -> GeoClipResult:
    cached = _cached_inference(image_path, top_k, radius_km, root)
    if cached is not None:
        return cached
    from ._geoclip_torch import predict_local

    return predict_local(image_path, top_k, radius_km, root, DEFAULT_CANDIDATES)

def _predict_worker(
    image_path: str | os.PathLike[str], top_k: int, radius_km: float,
    root: Path, timeout: float,
) -> GeoClipResult | None:
    """Warm-daemon attempt; None means the caller should run the subprocess."""
    started = time.monotonic()
    cached = call_aidet("geoclip", {
        "image": str(image_path), "top_k": top_k,
        "radius_km": radius_km, "cache_dir": str(root),
    }, timeout=timeout)
    if cached is None:
        return None
    try:
        result = parse_worker_payload(cached)
    except (TypeError, ValueError):
        return None  # bad payload must not mask a working subprocess
    return GeoClipResult(result.image, "aidet-worker",
                         round(time.monotonic() - started, 2),
                         result.predictions[:top_k],
                         result.hotspots[:top_k])

def run_worker(cmd: list[str], *, timeout: float, label: str) -> str:
    """Run a one-shot aidet worker; return stdout or raise a labelled error."""
    env = os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              cwd=ROOT, env=env, check=False)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"{label} worker exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"{label} worker rc={proc.returncode}: "
                           f"{proc.stderr.strip()[-300:]}")
    return proc.stdout


def predict_geoclip(
    image_path: str | os.PathLike[str],
    top_k: int = 5,
    radius_km: float = 100.0,
    *,
    timeout: float = 900.0,
    python_exe: str | os.PathLike[str] | None = None,
    force_subprocess: bool = False,
    weights_dir: str | os.PathLike[str] | None = None,
) -> GeoClipResult:
    """Predict via aidet when torch is absent (the zero venv default)."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not math.isfinite(radius_km) or radius_km <= 0:
        raise ValueError("radius_km must be positive and finite")
    if not Path(image_path).is_file():
        raise FileNotFoundError(f"image missing: {image_path}")
    root = ensure_weights(weights_dir)

    if force_subprocess or not _local_stack():
        exe = Path(python_exe or AIDET_PYTHON)
        if not exe.is_file():
            raise FileNotFoundError(f"aidet interpreter missing: {exe}")
        worker = _predict_worker(image_path, top_k, radius_km, root, timeout)
        if worker is not None:
            return worker
        started = time.monotonic()
        cmd = [
            str(exe), "-m", "geo_rails.geoclip", str(image_path),
            "--top-k", str(top_k), "--radius-km", str(radius_km),
            "--json", "--worker", "--cache-dir", str(root),
        ]
        result = parse_worker_output(
            run_worker(cmd, timeout=timeout, label="geoclip")
        )
        return GeoClipResult(
            result.image,
            "aidet-subprocess",
            round(time.monotonic() - started, 2),
            result.predictions[:top_k],
            result.hotspots[:top_k],
        )

    local = _infer_local(image_path, top_k, radius_km, root)
    return GeoClipResult(
        local.image,
        local.backend,
        round(local.latency_s, 2),
        local.predictions[:top_k],
        local.hotspots[:top_k],
    )

def _print_result(result: GeoClipResult, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result.to_dict()))
        return
    print(f"{result.image}  ({result.backend}, {result.latency_s:.2f}s)")
    for pin in result.hotspots:
        print(
            f"  {pin.lat:.4f},{pin.lon:.4f}  p={pin.probability:.3f}"
            f"  n={pin.count}"
        )

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GeoCLIP global geolocation")
    parser.add_argument("image")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--radius-km", type=float, default=100.0)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cache-dir", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            result = _infer_local(
                args.image, args.top_k, args.radius_km, cache_dir(args.cache_dir)
            )
        else:
            result = predict_geoclip(
                args.image, args.top_k, args.radius_km, weights_dir=args.cache_dir
            )
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        if not args.worker:
            print(json.dumps({"error": str(exc)}))
            return 2
        raise
    _print_result(result, args.json)
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
