"""aidet-venv worker: MegaLoc VPR descriptors as one JSON line.

MegaLoc's MIT model file is downloaded next to its weights and imported by path,
so no `torch.hub` clone or extra package is needed at inference time.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from safetensors.torch import load_file
from torchvision import transforms

from geo_rails.embed_vpr import MegaConfig


class VprError(RuntimeError):
    """MegaLoc could not be loaded or an image could not be encoded."""


def load_model(cache: Path) -> torch.nn.Module:
    source = cache / "megaloc_model.py"
    if not source.is_file():
        raise VprError(f"MegaLoc source missing: {source}")
    spec = importlib.util.spec_from_file_location("_geo_rails_megaloc", source)
    if spec is None or spec.loader is None:
        raise VprError("cannot import MegaLoc model source")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = MegaConfig.from_file(cache / "config.json")
    # Hybrid retrieval can evict MegaLoc between queries. Build just the
    # shapes, then bind the CPU checkpoint directly instead of allocating
    # and randomly initializing another complete set of parameters.
    with torch.device("meta"):
        model = module.MegaLoc(
            feat_dim=cfg.feat_dim, num_clusters=cfg.num_clusters,
            cluster_dim=cfg.cluster_dim, token_dim=cfg.token_dim, mlp_dim=cfg.mlp_dim,
        )
    state = load_file(str(cache / "model.safetensors"), device="cpu")
    # assign=True preserves the file dtype. Match the old copy-based loader
    # for lower precision checkpoints and integer buffers.
    for key, target in model.state_dict().items():
        if key in state:
            state[key] = state[key].to(dtype=target.dtype)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise VprError(f"MegaLoc weights mismatch: missing={missing[:3]} extra={unexpected[:3]}")
    if any(buf.is_meta for buf in model.buffers()):
        raise VprError("MegaLoc has uninitialized buffers outside its checkpoint")
    return model.eval().requires_grad_(False)


def _transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.Resize([322, 322], antialias=True),
    ])


def embed(model: torch.nn.Module, paths: list[Path]) -> dict[str, list[float]]:
    transform = _transform()
    vectors: dict[str, list[float]] = {}
    for path in paths:
        try:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise VprError(f"cannot embed {path}: {exc}") from exc
        with torch.inference_mode():
            vector = model(tensor)[0]
        vector = vector / vector.norm().clamp_min(1e-12)
        values = vector.numpy().astype(np.float32)
        if not np.all(np.isfinite(values)):
            raise VprError(f"non-finite MegaLoc descriptor for {path}")
        vectors[str(path)] = values.tolist()
    return vectors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geo-rails._vpr_torch")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--cache-dir", required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        cache = Path(args.cache_dir)
        vectors = embed(load_model(cache), [Path(p) for p in args.images])
    except VprError as exc:
        print(f"_vpr_torch: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "backend": "megaloc",
        "latency_s": round(time.monotonic() - started, 2),
        "vectors": vectors,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
