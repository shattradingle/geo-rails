"""aidet-venv worker: XFeat sparse matching pairs for Stage-1 screening.

XFeat's Apache-2.0 source ships next to its 2.6 MB weights in the cache; only
mutual-nearest-neighbour descriptors are produced here, RANSAC runs in the
zero venv so the expensive torch import happens once per candidate batch.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch


class XFeatError(RuntimeError):
    """XFeat source or weights could not be loaded."""


def _module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise XFeatError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_xfeat(cache: Path) -> object:
    """Recreate the upstream `modules.*` import layout without a git clone."""
    required = [cache / f for f in ("xfeat.py", "model.py", "interpolator.py", "xfeat.pt")]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise XFeatError(f"XFeat assets missing: {missing[0]}")
    package = types.ModuleType("modules")
    package.__path__ = [str(cache)]  # type: ignore[attr-defined]
    sys.modules["modules"] = package
    sys.modules["modules.model"] = _module("modules.model", cache / "model.py")
    sys.modules["modules.interpolator"] = _module(
        "modules.interpolator", cache / "interpolator.py"
    )
    xfeat = _module("modules.xfeat", cache / "xfeat.py")
    return xfeat.XFeat(weights=str(cache / "xfeat.pt"))


def _gray(path: Path, max_side: int = 900) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise XFeatError(f"cannot decode image: {path}")
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)),
                           interpolation=cv2.INTER_AREA)
    return image


def _pairs(model: object, target: np.ndarray, candidate: np.ndarray) -> list[list[float]]:
    tgt = model.detectAndCompute(torch.tensor(target)[None, None].float())[0]
    cand = model.detectAndCompute(torch.tensor(candidate)[None, None].float())[0]
    if len(tgt["descriptors"]) < 8 or len(cand["descriptors"]) < 8:
        return []
    idx0, idx1 = model.match(tgt["descriptors"], cand["descriptors"])
    left = tgt["keypoints"][idx0].cpu().numpy()
    right = cand["keypoints"][idx1].cpu().numpy()
    return [[float(a[0]), float(a[1]), float(b[0]), float(b[1])]
            for a, b in zip(left, right, strict=False)]


def screen(model: object, query: Path, candidates: list[Path]) -> dict[str, list[list[float]]]:
    target = _gray(query)
    pairs: dict[str, list[list[float]]] = {}
    for path in candidates:
        try:
            pairs[str(path)] = _pairs(model, target, _gray(path))
        except XFeatError:
            pairs[str(path)] = []
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geo-rails._xfeat_torch")
    parser.add_argument("query")
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--cache-dir", required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        model = load_xfeat(Path(args.cache_dir))
        pairs = screen(model, Path(args.query), [Path(p) for p in args.candidates])
    except XFeatError as exc:
        print(f"_xfeat_torch: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "backend": "xfeat",
        "latency_s": round(time.monotonic() - started, 2),
        "pairs": pairs,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
