"""GeoCLIP weight download + gallery parsing, safe under the zero venv."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np

from .state import atomic_stream

try:
    import requests
except ImportError:  # aidet worker only reads cached files
    requests = None

RAW = "https://raw.githubusercontent.com/VicenteVivan/geo-clip/main/geoclip/model"
ASSETS = {
    "image_encoder_mlp_weights.pth": f"{RAW}/weights/image_encoder_mlp_weights.pth",
    "location_encoder_weights.pth": f"{RAW}/weights/location_encoder_weights.pth",
    "logit_scale_weights.pth": f"{RAW}/weights/logit_scale_weights.pth",
    "coordinates_100K.csv": f"{RAW}/gps_gallery/coordinates_100K.csv",
}
GALLERY_CACHE = "gallery_location_features_v1.npy"
LOGIT_SCALE_CACHE = "logit_scale_v1.npy"
CLIP_MODEL = "openai/clip-vit-large-patch14"
_worker = Path.home() / ".venvs/aidet/bin/python"


def resolve_worker_python() -> Path:
    """Resolve the ML worker Python executable from env overrides or fallback."""
    for env_key in ("GEO_RAILS_WORKER_PYTHON", "GEO_AIDET_PYTHON"):
        override = os.environ.get(env_key, "").strip()
        if override:
            return Path(override)
    if os.environ.get("GEO_DISABLE_AIDET_PYTHON") != "1" and _worker.is_file():
        return _worker
    return Path(sys.executable)


AIDET_PYTHON = resolve_worker_python()
GALLERY_SIZE = 512


def cache_dir(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None:
        return Path(path)
    return Path(
        os.environ.get(
            "GEO_RAILS_GEOCLIP_DIR", Path.home() / ".cache/geo_rails/geoclip"
        )
    )


def _cached(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _fetch_asset(name: str, url: str, dest: Path, _root: Path, timeout: float) -> None:
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"GeoCLIP download {name} HTTP {resp.status_code}")
            atomic_stream(
                dest, resp.iter_content(chunk_size=1 << 20),
                error=RuntimeError, label=f"GeoCLIP download {name}",
            )
    except requests.RequestException as exc:
        raise RuntimeError(
            f"GeoCLIP weights unavailable offline; cannot download {name}: {exc}"
        ) from exc


def ensure_weights(
    path: str | os.PathLike[str] | None = None, *, timeout: float = 20.0
) -> Path:
    """Download the four official files atomically; raise clearly when offline."""
    root = cache_dir(path)
    root.mkdir(parents=True, exist_ok=True)
    pending = [(name, url) for name, url in ASSETS.items()
               if not _cached(root / name)]
    if pending and requests is None:
        raise RuntimeError("GeoCLIP weights unavailable offline; requests missing")
    for name, url in pending:
        _fetch_asset(name, url, root / name, root, timeout)
    return root


def image_features_path(
    image_path: str | os.PathLike[str], root: Path
) -> Path:
    digest = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()[:16]
    return root / f"image_features_v1_{digest}.npy"


def valid_features(values: np.ndarray, rows: int) -> bool:
    """Cosines require real vectors with finite, nonzero lengths."""
    if values.shape != (rows, GALLERY_SIZE) or values.dtype != np.float32:
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        norm2 = np.einsum("ij,ij->i", values, values)
    return bool(np.isfinite(norm2).all() and (norm2 > 0).all())


def cached_features(path: Path, rows: int) -> np.ndarray | None:
    try:
        with path.open("rb") as stream:
            values = np.lib.format.read_array(stream, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    return values if valid_features(values, rows) else None


def load_gallery(path: str | os.PathLike[str] | None = None) -> np.ndarray:
    root = ensure_weights(path)
    coords = np.loadtxt(
        root / "coordinates_100K.csv", delimiter=",", skiprows=1, dtype=np.float32
    )
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] == 0:
        raise ValueError(f"GeoCLIP gallery has unexpected shape: {coords.shape}")
    if not np.isfinite(coords).all():
        raise ValueError("GeoCLIP gallery contains non-finite coordinates")
    return coords
