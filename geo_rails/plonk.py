"""PLONK_OSV_5M global geolocation: S^2 Riemannian flow -> Haversine hotspots.

Torch runs in the aidet venv as a subprocess; this module stays importable in
the fast zero venv and only reuses numpy + the GeoCLIP clusterer.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._aidet_client import call_aidet
from ._geoclip_assets import AIDET_PYTHON
from ._geoclip_types import Hotspot
from .geoclip import cluster_hotspots

__all__ = (
    "PLONK_WEIGHTS", "PlonkResult", "cache_dir", "ensure_weights", "euler_step",
    "predict_plonk", "project_sphere", "sample_to_latlon", "scheduler_gammas",
)

ROOT = Path(__file__).resolve().parents[1]
REPO = "nicolas-dufour/PLONK_OSV_5M"
HF = f"https://huggingface.co/{REPO}/resolve/main"
PLONK_WEIGHTS = {"model.safetensors": f"{HF}/model.safetensors", "config.json": f"{HF}/config.json"}
DEFAULT_SAMPLES = 64
DEFAULT_STEPS = 32
DEFAULT_RADIUS_KM = 100.0
START, END = -7.0, 3.0


@dataclass(frozen=True)
class PlonkResult:
    image: str
    backend: str
    latency_s: float
    samples: np.ndarray
    hotspots: tuple[Hotspot, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "image": self.image,
            "backend": self.backend,
            "latency_s": round(self.latency_s, 2),
            "samples": self.samples.round(6).tolist(),
            "hotspots": [h.to_dict() for h in self.hotspots],
        }


def cache_dir(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None:
        return Path(path)
    default = Path.home() / ".cache/geo_rails/plonk"
    return Path(os.environ.get("GEO_RAILS_PLONK_DIR", default))


def _download(name: str, dest: Path, root: Path, timeout: float) -> None:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - zero venv ships requests
        raise RuntimeError(f"PLONK weights unavailable offline; requests missing ({name})") from exc
    try:
        with requests.get(PLONK_WEIGHTS[name], stream=True, timeout=timeout) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"PLONK download {name} HTTP {resp.status_code}")
            fd, tmp = tempfile.mkstemp(dir=root, prefix=name, suffix=".part")
            try:
                with os.fdopen(fd, "wb") as handle:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            handle.write(chunk)
                if os.path.getsize(tmp) == 0:
                    raise RuntimeError(f"PLONK download {name} was empty")
                os.replace(tmp, dest)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
    except (OSError, requests.RequestException) as exc:
        raise RuntimeError(f"PLONK weights unavailable: cannot download {name}: {exc}") from exc


def ensure_weights(
    path: str | os.PathLike[str] | None = None, *, timeout: float = 120.0
) -> Path:
    """Download config + 144 MB safetensors atomically; clear error when offline."""
    root = cache_dir(path)
    root.mkdir(parents=True, exist_ok=True)
    for name in PLONK_WEIGHTS:
        dest = root / name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        _download(name, dest, root, timeout)
    return root


def project_sphere(points: np.ndarray) -> np.ndarray:
    """Retraction used by every Euler step: x <- x / |x|."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape (n, 3), got {points.shape}")
    norm = np.linalg.norm(points, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm)) or np.any(norm <= 1e-12):
        raise ValueError("cannot project zero or non-finite vectors")
    return points / norm


def euler_step(points: np.ndarray, velocity: np.ndarray, dt: float) -> np.ndarray:
    """One explicit flow step on S^2, mirroring the torch sampler."""
    if velocity.shape != points.shape:
        raise ValueError("velocity shape must match points")
    if not math.isfinite(dt):
        raise ValueError("dt must be finite")
    return project_sphere(points + dt * velocity)


def sample_to_latlon(points: np.ndarray) -> np.ndarray:
    """(x, y, z) on unit sphere -> (lat, lon) degrees, matching CartesiantoGPS."""
    points = project_sphere(points)
    lat = np.degrees(np.arcsin(np.clip(points[:, 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    return np.stack([lat, lon], axis=1)


def scheduler_gammas(num_steps: int) -> np.ndarray:
    """Upstream SigmoidScheduler(-7, 3, 1) on the 1 -> 0 grid; gammas ramp up."""
    if num_steps < 2:
        raise ValueError("num_steps must be >= 2")
    v_start, v_end = 0.000911051, 0.952574127
    steps = 1.0 - np.arange(num_steps + 1, dtype=np.float64) / num_steps
    raw = -1.0 / (1.0 + np.exp(-(steps * (END - START) + START))) + v_end
    return np.clip(raw / (v_end - v_start), 1e-9, 1.0)


def _parse_payload(payload: object) -> tuple[np.ndarray, str, float]:
    if not isinstance(payload, dict):
        raise TypeError("PLONK worker payload is not an object")
    raw = payload.get("samples")
    if not isinstance(raw, list) or not raw:
        raise ValueError("PLONK worker returned no samples")
    samples = np.asarray(raw, dtype=np.float64)
    if samples.shape != (len(raw), 2) or not np.isfinite(samples).all():
        raise ValueError(f"PLONK samples malformed: {samples.shape}")
    if np.any(np.abs(samples[:, 0]) > 90) or np.any(np.abs(samples[:, 1]) > 180):
        raise ValueError("PLONK sample coordinate out of range")
    latency = payload.get("latency_s", 0.0)
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise TypeError("PLONK latency is not numeric")
    return samples, str(payload.get("backend", "aidet-plonk")), float(latency)


def _parse_worker(stdout: str) -> tuple[np.ndarray, str, float]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("PLONK worker printed nothing")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"PLONK worker output not JSON: {exc}") from exc
    return _parse_payload(payload)


def _local_stack() -> bool:
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("torch", "safetensors", "transformers")
    )


def predict_plonk(
    image_path: str | os.PathLike[str],
    *,
    num_samples: int = DEFAULT_SAMPLES,
    num_steps: int = DEFAULT_STEPS,
    top_k: int = 5,
    radius_km: float = DEFAULT_RADIUS_KM,
    timeout: float = 900.0,
    python_exe: str | os.PathLike[str] | None = None,
    weights_dir: str | os.PathLike[str] | None = None,
) -> PlonkResult:
    """Sample S^2, convert to lat/lon, cluster with the shared Haversine logic."""
    if num_samples < 1 or num_steps < 2 or top_k < 1:
        raise ValueError("num_samples/top_k >= 1 and num_steps >= 2")
    if not math.isfinite(radius_km) or radius_km <= 0:
        raise ValueError("radius_km must be positive and finite")
    if not Path(image_path).is_file():
        raise FileNotFoundError(f"image missing: {image_path}")
    root = ensure_weights(weights_dir)
    exe = Path(python_exe or AIDET_PYTHON)
    if not exe.is_file():
        raise FileNotFoundError(f"aidet interpreter missing: {exe}")
    started = time.monotonic()
    cached = call_aidet(
        "plonk",
        {
            "image": str(image_path),
            "weights_dir": str(root),
            "num_samples": num_samples,
            "num_steps": num_steps,
            "seed": 0,
        },
        timeout=timeout,
    )
    if cached is not None:
        try:
            samples, backend, _ = _parse_payload(cached)
            weights = np.full(len(samples), 1.0 / len(samples))
            hotspots = cluster_hotspots(
                samples, weights, radius_km=radius_km, top_k=top_k
            )
            return PlonkResult(
                str(image_path), backend,
                round(time.monotonic() - started, 2), samples, hotspots,
            )
        except (TypeError, ValueError):
            pass  # transport succeeded but the payload was bad; use subprocess
    cmd = [
        str(exe), "-m", "geo_rails._plonk_torch", str(image_path),
        "--weights", str(root / "model.safetensors"),
        "--num-samples", str(num_samples), "--num-steps", str(num_steps),
        "--offline",
    ]
    env = os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            cwd=ROOT, env=env, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"PLONK worker exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"PLONK worker rc={proc.returncode}: {proc.stderr.strip()[-300:]}")
    samples, backend, _ = _parse_worker(proc.stdout)
    weights = np.full(len(samples), 1.0 / len(samples))
    hotspots = cluster_hotspots(samples, weights, radius_km=radius_km, top_k=top_k)
    return PlonkResult(str(image_path), backend, round(time.monotonic() - started, 2), samples, hotspots)


def _print(result: PlonkResult, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result.to_dict()))
        return
    print(f"{result.image}  ({result.backend}, {result.latency_s:.2f}s)")
    for pin in result.hotspots:
        print(f"  {pin.lat:.4f},{pin.lon:.4f}  p={pin.probability:.3f}  n={pin.count}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PLONK OSV5M global geolocation")
    parser.add_argument("image")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--radius-km", type=float, default=DEFAULT_RADIUS_KM)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--num-steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--cache-dir")
    args = parser.parse_args(argv)
    try:
        result = predict_plonk(
            args.image, num_samples=args.num_samples, num_steps=args.num_steps,
            top_k=args.top_k, radius_km=args.radius_km, weights_dir=args.cache_dir,
        )
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    _print(result, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
