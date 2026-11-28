"""GeoCLIP weight download + gallery parsing, safe under the zero venv."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np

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
AIDET_PYTHON = Path.home() / ".venvs/aidet/bin/python"
GALLERY_SIZE = 512


def cache_dir(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None:
        return Path(path)
    return Path(
        os.environ.get(
            "GEO_RAILS_GEOCLIP_DIR", Path.home() / ".cache/geo_rails/geoclip"
        )
    )


def ensure_weights(
    path: str | os.PathLike[str] | None = None, *, timeout: float = 20.0
) -> Path:
    """Download the four official files atomically; raise clearly when offline."""
    root = cache_dir(path)
    root.mkdir(parents=True, exist_ok=True)
    for name, url in ASSETS.items():
        dest = root / name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        if requests is None:
            raise RuntimeError("GeoCLIP weights unavailable offline; requests missing")
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"GeoCLIP download {name} HTTP {resp.status_code}"
                    )
                fd, tmp = tempfile.mkstemp(dir=root, prefix=name, suffix=".part")
                try:
                    with os.fdopen(fd, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            if chunk:
                                fh.write(chunk)
                    if os.path.getsize(tmp) == 0:
                        raise RuntimeError(f"GeoCLIP download {name} was empty")
                    os.replace(tmp, dest)
                finally:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
        except requests.RequestException as exc:
            raise RuntimeError(
                f"GeoCLIP weights unavailable offline; cannot download {name}: {exc}"
            ) from exc
    return root


def image_features_path(
    image_path: str | os.PathLike[str], root: Path
) -> Path:
    digest = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()[:16]
    return root / f"image_features_v1_{digest}.npy"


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
