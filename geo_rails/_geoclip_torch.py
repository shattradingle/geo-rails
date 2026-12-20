"""PyTorch GeoCLIP stack, imported only by the aidet venv worker."""

from __future__ import annotations

import math
import os
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch import nn
from transformers import CLIPImageProcessor, CLIPVisionModel

from ._geoclip_assets import (
    CLIP_MODEL,
    GALLERY_CACHE,
    LOGIT_SCALE_CACHE,
    cached_features,
    image_features_path,
    load_gallery,
    valid_features,
)
from ._geoclip_types import GeoClipResult, coord_pairs


class GaussianRFF(nn.Module):
    """3-scale Gaussian random Fourier features matching VicenteVivan/geo-clip."""

    def __init__(self, sigma: float, input_size: int = 2, encoded_size: int = 256):
        super().__init__()
        b = torch.randn(encoded_size, input_size) * sigma
        self.b = nn.Parameter(b, requires_grad=False)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        vp = 2 * math.pi * (v @ self.b.T)
        return torch.cat((torch.cos(vp), torch.sin(vp)), dim=-1)


def equal_earth(location: torch.Tensor) -> torch.Tensor:
    a1, a2, a3, a4 = 1.340264, -0.081106, 0.000893, 0.003796
    lat, lon = torch.deg2rad(location[:, 0]), torch.deg2rad(location[:, 1])
    theta = torch.asin((math.sqrt(3.0) / 2) * torch.sin(lat))
    denominator = 3 * (9 * a4 * theta**8 + 7 * a3 * theta**6 + 3 * a2 * theta**2 + a1)
    x = (2 * math.sqrt(3.0) * lon * torch.cos(theta)) / denominator
    y = a4 * theta**9 + a3 * theta**7 + a2 * theta**3 + a1 * theta
    return torch.stack((x, y), dim=1) * (66.50336 / 180)


class LocationCapsule(nn.Module):
    def __init__(self, sigma: float):
        super().__init__()
        self.capsule = nn.Sequential(
            GaussianRFF(sigma),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(1024, 512))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.capsule(x))


class LocationEncoder(nn.Module):
    def __init__(self, sigma: tuple[float, ...] = (2**0, 2**4, 2**8)):
        super().__init__()
        self.sigma = list(sigma)
        for i, s in enumerate(self.sigma):
            self.add_module(f"LocEnc{i}", LocationCapsule(s))

    def forward(self, location: torch.Tensor) -> torch.Tensor:
        projected = equal_earth(location)
        features = torch.zeros(projected.shape[0], 512)
        for i in range(len(self.sigma)):
            features += self._modules[f"LocEnc{i}"](projected)
        return features


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        offline = os.environ.get("HF_HUB_OFFLINE", "").strip() == "1"
        try:
            self.clip = CLIPVisionModel.from_pretrained(
                CLIP_MODEL, local_files_only=True
            )
        except OSError as exc:
            if offline:
                raise RuntimeError(
                    f"CLIP backbone '{CLIP_MODEL}' is not cached locally (HF_HUB_OFFLINE=1); "
                    "cache it once online before running GeoCLIP"
                ) from exc
            self.clip = CLIPVisionModel.from_pretrained(CLIP_MODEL)
        self.processor = CLIPImageProcessor()
        self.projection = nn.Linear(1024, 768, bias=False)
        try:
            checkpoint = hf_hub_download(
                CLIP_MODEL, "model.safetensors", local_files_only=True
            )
        except OSError as exc:
            if offline:
                raise RuntimeError(
                    f"CLIP backbone weights '{CLIP_MODEL}/model.safetensors' are not cached "
                    "locally (HF_HUB_OFFLINE=1); cache them once online before running GeoCLIP"
                ) from exc
            checkpoint = hf_hub_download(CLIP_MODEL, "model.safetensors")
        projection = load_file(checkpoint)["visual_projection.weight"]
        if projection.shape != self.projection.weight.shape:
            raise RuntimeError("CLIP visual projection shape mismatch")
        with torch.no_grad():
            self.projection.weight.copy_(projection)
        self.mlp = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, 512))
        for param in (*self.clip.parameters(), *self.projection.parameters()):
            param.requires_grad = False

    def preprocess(self, image: Any) -> torch.Tensor:
        return self.processor(images=image, return_tensors="pt")["pixel_values"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.clip(pixel_values=x)
        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            pooled = out.last_hidden_state[:, 0]
        return self.mlp(self.projection(pooled))


class GeoClipModel(nn.Module):
    def __init__(self, weights_dir: Path):
        super().__init__()
        self.image_encoder = ImageEncoder()
        self.location_encoder = LocationEncoder()
        self.image_encoder.mlp.load_state_dict(
            torch.load(
                weights_dir / "image_encoder_mlp_weights.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        self.location_encoder.load_state_dict(
            torch.load(
                weights_dir / "location_encoder_weights.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        scale = torch.load(
            weights_dir / "logit_scale_weights.pth",
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(scale, torch.Tensor):
            raise TypeError("logit_scale checkpoint is not a tensor")
        self.register_buffer("logit_scale", scale.float().reshape(()))
        self.eval()


COMPONENTS = {
    "RFF": GaussianRFF,
    "LocationEncoder": LocationEncoder,
    "ImageEncoder": ImageEncoder,
    "Model": GeoClipModel,
}


def _write_npy(path: Path, array: np.ndarray) -> None:
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npy")
    except OSError:
        return
    try:
        with os.fdopen(fd, "wb") as fh:
            np.save(fh, array)
        os.replace(tmp, path)
    except OSError:
        pass  # optional cache write; never crash inference on disk/IO error
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def gallery_features(model: Any, coords: np.ndarray, root: Path) -> torch.Tensor:
    """Cache all 100K gallery embeddings so reruns only run the image tower."""
    path = root / GALLERY_CACHE
    cached = cached_features(path, len(coords))
    if cached is not None:
        return torch.from_numpy(cached)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(coords), 8192):
            batch = torch.from_numpy(coords[start : start + 8192]).float()
            chunks.append(model.location_encoder(batch).cpu().numpy())
    features = np.concatenate(chunks).astype(np.float32)
    if not valid_features(features, len(coords)):
        raise ValueError("invalid GeoCLIP gallery features")
    _write_npy(path, features)
    return torch.from_numpy(features)


def _image_features(model: Any, image_path: str | os.PathLike[str], root: Path) -> Any:
    path = image_features_path(image_path, root)
    cached = cached_features(path, 1)
    if cached is not None:
        return torch.from_numpy(cached)
    with Image.open(image_path) as image:
        pixels = model.image_encoder.preprocess(image.convert("RGB"))
    with torch.inference_mode():
        features = model.image_encoder(pixels).cpu().numpy()
    if not valid_features(features, 1):
        raise ValueError("invalid GeoCLIP image features")
    _write_npy(path, features)
    return torch.from_numpy(features)


def score_coords_local(
    image_path: str | os.PathLike[str],
    coords: Sequence[tuple[float, float]],
    root: Path,
    model: Any = None,
) -> list[float]:
    """Cosine similarity between the photo and each candidate coordinate (G3).

    The location tower answers "does this pin look like this scene?" without any
    street-view coverage, which is exactly the signal a bare retrieval board lacks.
    """
    pairs = coord_pairs(coords)
    if not pairs:
        return []
    model = model if model is not None else COMPONENTS["Model"](root)
    image = functional.normalize(_image_features(model, image_path, root), dim=1)
    with torch.inference_mode():
        locations = model.location_encoder(torch.tensor(pairs, dtype=torch.float32))
        norms = locations.norm(dim=1, keepdim=True)
        if not torch.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("invalid GeoCLIP coordinate features")
        sims = (image @ (locations / norms).T)[0]
        # Python min/max can silently map NaN to a valid endpoint.
        if not torch.isfinite(sims).all():
            raise ValueError("invalid GeoCLIP similarity")
    return [round(min(1.0, max(-1.0, value)), 6) for value in sims.tolist()]


def predict_local(
    image_path: str | os.PathLike[str],
    top_k: int,
    radius_km: float,
    root: Path,
    candidates: int = 200,
    model: Any = None,
) -> GeoClipResult:
    from .geoclip import _result_from_probs

    started = time.monotonic()
    coords = load_gallery(root)
    model = model if model is not None else COMPONENTS["Model"](root)
    image_features = _image_features(model, image_path, root)
    gallery = gallery_features(model, coords, root)
    logit_path = root / LOGIT_SCALE_CACHE
    if not logit_path.is_file():
        _write_npy(logit_path, np.array([float(model.logit_scale)], dtype=np.float32))
    with torch.inference_mode():
        image_features = functional.normalize(image_features, dim=1)
        gallery_features_ = functional.normalize(gallery, dim=1)
        logits = model.logit_scale.exp() * (image_features @ gallery_features_.T)
        probs = logits.softmax(dim=-1)[0].cpu().numpy()
    chosen = np.argsort(-probs, kind="stable")[: max(candidates, top_k)]
    return _result_from_probs(
        image_path, coords, probs, chosen,
        backend="in-process", started=started, top_k=top_k,
        radius_km=radius_km,
    )
