"""aidet-venv worker: DINOv2 / StreetCLIP image embeddings as one JSON line.

Runs in the torch venv because the fast zero venv has no torch. Embeddings are
cached by (path, mtime, model) so ranking ten candidates only encodes once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModel

MODELS = {
    "dinov2": "facebook/dinov2-small",
    "streetclip": "geolocal/StreetCLIP",
}
CACHE_ROOT = Path.home() / ".cache/geo_rails/embeddings"


class EmbedError(RuntimeError):
    """A model or image could not be turned into one finite vector."""


def _cache_file(model: str, image: Path) -> Path:
    stat = image.stat()
    key = f"{image.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    digest = hashlib.sha256(key.encode()).hexdigest()
    return CACHE_ROOT / model / f"{digest}.npy"


def _read_cache(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        vector = np.load(path)
    except (OSError, ValueError):
        return None
    if vector.ndim != 1 or not np.all(np.isfinite(vector)):
        return None
    return vector


def _write_cache(path: Path, vector: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npy", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, vector)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load(repo: str, offline: bool) -> tuple[AutoImageProcessor, torch.nn.Module]:
    try:
        processor = AutoImageProcessor.from_pretrained(repo, local_files_only=offline)
        model = AutoModel.from_pretrained(repo, local_files_only=offline)
    except (OSError, ValueError) as exc:
        raise EmbedError(f"cannot load {repo}: {exc}") from exc
    model.eval()
    return processor, model


def _vector(output: object) -> torch.Tensor:
    pooler = getattr(output, "pooler_output", None)
    if pooler is not None:
        return pooler[0]
    hidden = getattr(output, "last_hidden_state", None)
    if hidden is None:
        raise EmbedError("model output has no tensor to pool")
    # DINOv2's CLS token is the scene descriptor; mean pooling dilutes layout.
    return hidden[0, 0]


def _encode_one(
    path: Path,
    repo: str,
    processor: AutoImageProcessor,
    model: torch.nn.Module,
) -> torch.Tensor:
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        inputs = processor(images=rgb, return_tensors="pt")
        with torch.no_grad():
            if repo.endswith("StreetCLIP"):
                # transformers 5 returns a BaseModelOutput, not a bare tensor.
                output = model.get_image_features(**inputs)
                pooler = getattr(output, "pooler_output", None)
                if pooler is None:
                    raise EmbedError("StreetCLIP returned no pooled vision vector")
                return pooler[0]
            return _vector(model(**inputs))
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise EmbedError(f"cannot embed {path}: {exc}") from exc


def embed(
    paths: list[Path],
    model_key: str,
    offline: bool,
    loaded: tuple[AutoImageProcessor, torch.nn.Module] | None = None,
) -> dict[str, list[float]]:
    repo = MODELS[model_key]
    processor, model = loaded if loaded is not None else _load(repo, offline)
    vectors: dict[str, list[float]] = {}
    pending: list[tuple[Path, Path]] = []
    for path in paths:
        cache = _cache_file(model_key, path)
        cached = _read_cache(cache)
        if cached is not None:
            vectors[str(path)] = cached.tolist()
        else:
            pending.append((path, cache))
    for path, cache in pending:
        vector = _encode_one(path, repo, processor, model)
        vector = vector / vector.norm().clamp_min(1e-12)
        values = vector.detach().cpu().numpy().astype(np.float32)
        try:
            _write_cache(cache, values)
        except OSError:
            pass  # disk cache is optional; never fail matching on cache IO
        vectors[str(path)] = values.tolist()
    return vectors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geo-rails.embed_dino")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", choices=sorted(MODELS), default="dinov2")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    try:
        vectors = embed([Path(p) for p in args.images], args.model, args.offline)
    except EmbedError as exc:
        print(f"embed_dino: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"model": MODELS[args.model], "vectors": vectors}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
