"""Universal VPR descriptors: MegaLoc first, cached DINOv2-small fallback.

MegaLoc runs in the aidet venv; the returned NxD matrix is L2-normalized so
callers can use a plain dot product for night/season/viewpoint retrieval.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ._aidet_client import call_aidet
from ._geoclip_assets import AIDET_PYTHON
from .state import atomic_stream

__all__ = (
    "MEGALOC_FILES", "MegaConfig", "VprError", "VprEmbeddings", "cache_dir", "embed_vpr",
    "ensure_weights", "parse_worker_output",
)

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/gberton/MegaLoc/resolve/main"
MEGALOC_FILES = {
    "config.json": f"{HF}/config.json",
    "megaloc_model.py": f"{HF}/megaloc_model.py",
    "model.safetensors": f"{HF}/model.safetensors",
}
DEFAULT_DIM = 8448

logger = logging.getLogger(__name__)


class VprError(RuntimeError):
    """No usable VPR backend could encode the requested images."""


@dataclass(frozen=True)
class MegaConfig:
    feat_dim: int = 8448
    num_clusters: int = 64
    cluster_dim: int = 256
    token_dim: int = 256
    mlp_dim: int = 512

    @classmethod
    def from_file(cls, path: Path) -> MegaConfig:
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise VprError(f"bad MegaLoc config: {exc}") from exc
        if not isinstance(raw, dict):
            raise VprError("MegaLoc config is not an object")
        values = {}
        for entry in fields(cls):
            value = raw.get(entry.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise VprError(f"MegaLoc config {entry.name} invalid: {value!r}")
            values[entry.name] = value
        return cls(**values)


@dataclass(frozen=True)
class VprEmbeddings:
    vectors: np.ndarray
    backend_used: str
    paths: tuple[str, ...]
    latency_s: float = 0.0

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend_used,
            "latency_s": round(self.latency_s, 2),
            "dim": self.dim,
            "vectors": {path: self.vectors[i].round(6).tolist()
                        for i, path in enumerate(self.paths)},
        }


def cache_dir(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None:
        return Path(path)
    default = Path.home() / ".cache/geo_rails/megaloc"
    return Path(os.environ.get("GEO_RAILS_VPR_DIR", default))


def _fetch(name: str, url: str, dest: Path, _root: Path, timeout: float) -> None:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - zero venv ships requests
        raise VprError(f"MegaLoc weights offline; requests missing ({name})") from exc
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            if resp.status_code != 200:
                raise VprError(f"MegaLoc download {name} HTTP {resp.status_code}")
            atomic_stream(
                dest, resp.iter_content(chunk_size=1 << 20),
                error=VprError, label=f"MegaLoc download {name}",
            )
    except (OSError, requests.RequestException) as exc:
        raise VprError(f"MegaLoc weights unavailable: cannot download {name}: {exc}") from exc


def ensure_weights(
    path: str | os.PathLike[str] | None = None, *, timeout: float = 120.0
) -> Path:
    root = cache_dir(path)
    root.mkdir(parents=True, exist_ok=True)
    for name, url in MEGALOC_FILES.items():
        dest = root / name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        _fetch(name, url, dest, root, timeout)
    return root


def _vectors_from_payload(payload: object, paths: list[str]) -> tuple[np.ndarray, str]:
    if not isinstance(payload, dict):
        raise VprError("VPR worker payload is not an object")
    raw = payload.get("vectors")
    if not isinstance(raw, dict) or not raw:
        raise VprError("VPR worker returned no vectors")
    rows: list[np.ndarray] = []
    width: int | None = None
    for path in paths:
        values = raw.get(path)
        if not isinstance(values, list) or not values:
            raise VprError(f"VPR worker omitted {path}")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise VprError(f"non-numeric VPR descriptor for {path}")
        row = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(row)):
            raise VprError(f"non-finite VPR descriptor for {path}")
        norm = float(np.linalg.norm(row))
        if norm <= 1e-12:
            raise VprError(f"zero-length VPR descriptor for {path}")
        if width is None:
            width = row.size
        elif row.size != width:
            raise VprError("VPR descriptor dimensions differ")
        rows.append(row / norm)
    backend = str(payload.get("backend") or "megaloc")
    return np.vstack(rows), backend


def parse_worker_output(stdout: str, paths: list[str]) -> tuple[np.ndarray, str]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise VprError("VPR worker printed nothing")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise VprError(f"VPR worker output not JSON: {exc}") from exc
    return _vectors_from_payload(payload, paths)


def _run(cmd: list[str], *, timeout: float, env: dict[str, str]) -> str:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            cwd=ROOT, env=env, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VprError(f"VPR worker exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise VprError(f"VPR worker rc={proc.returncode}: {proc.stderr.strip()[-300:]}")
    return proc.stdout


def _run_megaloc(paths: list[Path], exe: Path, root: Path, timeout: float) -> tuple[np.ndarray, str]:
    names = [str(p) for p in paths]
    cached = call_aidet("vpr", {"images": names, "cache_dir": str(root)},
                        timeout=timeout)
    if cached is not None:
        try:
            return _vectors_from_payload(cached, names)
        except VprError as exc:
            logger.debug("aidet MegaLoc payload unusable; live fallback: %s", exc)
    env = os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
    cmd = [str(exe), "-m", "geo_rails._vpr_torch", *map(str, paths),
           "--cache-dir", str(root)]
    stdout = _run(cmd, timeout=timeout, env=env)
    return parse_worker_output(stdout, names)


def _run_dino(paths: list[Path], exe: Path, timeout: float) -> tuple[np.ndarray, str]:
    names = [str(p) for p in paths]
    cached = call_aidet("vpr", {"images": names, "backend": "dinov2"},
                        timeout=timeout)
    if cached is not None:
        try:
            return _vectors_from_payload(cached, names)
        except VprError as exc:
            logger.debug("aidet DINO payload unusable; live fallback: %s", exc)
    env = os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
    cmd = [str(exe), "-m", "geo_rails.embed_dino", *map(str, paths),
           "--model", "dinov2", "--offline"]
    stdout = _run(cmd, timeout=timeout, env=env)
    return parse_worker_output(stdout, names)


def embed_vpr(
    paths: list[str | os.PathLike[str]],
    backend: str = "auto",
    *,
    timeout: float = 600.0,
    python_exe: str | os.PathLike[str] | None = None,
    weights_dir: str | os.PathLike[str] | None = None,
) -> VprEmbeddings:
    """Encode paths in input order; ``auto`` tries MegaLoc then DINOv2-small."""
    if backend not in {"auto", "megaloc", "dinov2"}:
        raise ValueError(f"unknown VPR backend: {backend}")
    if not paths:
        raise ValueError("no image paths supplied")
    chosen = [Path(p) for p in paths]
    missing = [str(p) for p in chosen if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"image missing: {missing[0]}")
    exe = Path(python_exe or AIDET_PYTHON)
    if not exe.is_file():
        raise FileNotFoundError(f"aidet interpreter missing: {exe}")
    started = time.monotonic()
    errors: list[str] = []
    if backend in {"auto", "megaloc"}:
        try:
            root = ensure_weights(weights_dir)
            vectors, used = _run_megaloc(chosen, exe, root, timeout)
            return VprEmbeddings(vectors, used, tuple(map(str, chosen)),
                                 round(time.monotonic() - started, 2))
        except (VprError, OSError) as exc:
            if backend == "megaloc":
                raise
            errors.append(f"megaloc: {exc}")
    try:
        vectors, used = _run_dino(chosen, exe, timeout)
        return VprEmbeddings(vectors, used, tuple(map(str, chosen)),
                             round(time.monotonic() - started, 2))
    except (VprError, OSError) as exc:
        errors.append(f"dinov2: {exc}")
        raise VprError("VPR backends failed: " + "; ".join(errors)) from exc


def upper_crop_paths(paths: list[Path], tmp_dir: Path, frac: float = 0.62) -> dict[str, Path]:
    """Save upper-band street-view crops to lift brick/upper-facade VPR recall."""
    import cv2

    if not 0.2 <= frac < 1.0:
        raise ValueError(f"upper crop frac must be in [0.2, 1.0): {frac}")
    mapping: dict[str, Path] = {}
    for idx, src in enumerate(paths):
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            continue
        cut = max(32, int(img.shape[0] * frac))
        if cut >= img.shape[0]:
            continue
        dest = tmp_dir / f"upper_{idx}_{src.stem}.jpg"
        if cv2.imwrite(str(dest), img[:cut, :]):
            mapping[str(src)] = dest
    return mapping


def top_vpr_paths(
    target_vector: np.ndarray,
    usable: list[Path],
    vectors: dict[str, np.ndarray],
    upper_vectors: dict[str, np.ndarray],
    top_k: int,
    *,
    target_flip_vector: np.ndarray | None = None,
) -> tuple[dict[str, float], set[str]]:
    """Score max(full, upper_band, mirrored query) and return the top_k for geometry."""
    sims: dict[str, float] = {}
    queries = [target_vector]
    if target_flip_vector is not None:
        queries.append(target_flip_vector)
    for path in usable:
        key = str(path)
        sim = max(float(np.dot(query, vectors[key])) for query in queries)
        if key in upper_vectors:
            sim = max(sim, *(float(np.dot(query, upper_vectors[key])) for query in queries))
        sims[key] = sim
    if len(usable) <= top_k:
        return sims, set(sims)
    ranked = sorted(sims, key=lambda p: sims[p], reverse=True)
    return sims, set(ranked[:top_k])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Universal VPR descriptors")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--backend", choices=("auto", "megaloc", "dinov2"), default="auto")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--cache-dir")
    args = parser.parse_args(argv)
    try:
        result = embed_vpr(args.images, args.backend, weights_dir=args.cache_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps(result.to_dict()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
