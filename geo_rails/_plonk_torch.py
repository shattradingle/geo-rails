"""aidet-venv worker: PLONK_OSV_5M Riemannian flow samples as one JSON line.

The architecture is reimplemented here (81 M params) because the upstream
`plonk` package pulls Lightning/Hydra/geoopt, which the CPU aidet venv lacks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPProcessor, CLIPVisionModel

DIM = 512
DEPTH = 12
COND_DIM = 1024
EXPANSION = 4


class PositionalEmbedding(torch.nn.Module):
    def __init__(self, num_channels: int, max_positions: int = 10000) -> None:
        super().__init__()
        freqs = torch.arange(num_channels // 2, dtype=torch.float32)
        freqs = 2 * freqs / num_channels
        self.register_buffer("freqs", (1 / max_positions) ** freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.outer(x, self.freqs)
        return torch.cat([x.cos(), x.sin()], dim=1)


class TimeEmbedder(torch.nn.Module):
    def __init__(self, encode_dim: int) -> None:
        super().__init__()
        self.encode_time = PositionalEmbedding(encode_dim)
        width = encode_dim * EXPANSION
        self.map_time = torch.nn.Sequential(
            torch.nn.Linear(encode_dim, width),
            torch.nn.SiLU(),
            torch.nn.Linear(width, width),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        time = self.encode_time(t * 1000)
        time = (time - time.mean(-1, keepdim=True)) / time.std(-1, keepdim=True)
        return self.map_time(time)


class FusedMLP(torch.nn.Sequential):
    def __init__(self, dim: int) -> None:
        super().__init__(
            torch.nn.Linear(dim, dim * EXPANSION),
            torch.nn.GELU(),
            torch.nn.Dropout(0.0),
            torch.nn.Linear(dim * EXPANSION, dim),
        )


class Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = FusedMLP(DIM)
        self.ada_map = torch.nn.Sequential(
            torch.nn.SiLU(), torch.nn.Linear(DIM, DIM * 3)
        )
        self.ln = torch.nn.LayerNorm(DIM, elementwise_affine=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        gamma, mu, sigma = self.ada_map(y).chunk(3, dim=-1)
        return x + self.mlp((1 + gamma) * self.ln(x) + mu) * sigma


class GeoAdaLNMLP(torch.nn.Module):
    """Upstream plonk.models.networks.mlp.GeoAdaLNMLP, parameter-compatible."""

    def __init__(self) -> None:
        super().__init__()
        self.time_embedder = TimeEmbedder(DIM // 4)
        self.cond_mapper = torch.nn.Linear(COND_DIM, DIM)
        self.initial_mapper = torch.nn.Linear(3, DIM)
        self.blocks = torch.nn.ModuleList([Block() for _ in range(DEPTH)])
        self.final_adaln = torch.nn.Sequential(
            torch.nn.SiLU(), torch.nn.Linear(DIM, DIM * 2)
        )
        self.final_ln = torch.nn.LayerNorm(DIM, elementwise_affine=False)
        self.final_linear = torch.nn.Linear(DIM, 3)

    def forward(self, x: torch.Tensor, gamma: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        x = self.initial_mapper(x)
        cond = self.cond_mapper(emb) + self.time_embedder(gamma)
        for block in self.blocks:
            x = block(x, cond)
        last, mu = self.final_adaln(cond).chunk(2, dim=-1)
        return self.final_linear((1 + last) * self.final_ln(x) + mu)


def load_network(weights: Path) -> GeoAdaLNMLP:
    state = load_file(str(weights), device="cpu")
    net = GeoAdaLNMLP()
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"PLONK weights mismatch: missing={missing[:3]} extra={unexpected[:3]}")
    net.eval().requires_grad_(False)
    return net


def sigmoid_gammas(num_steps: int) -> torch.Tensor:
    """Exact upstream SigmoidScheduler(-7, 3, 1) over the 1 -> 0 step grid."""
    start, end = -7.0, 3.0
    v_start, v_end = torch.sigmoid(torch.tensor(start)), torch.sigmoid(torch.tensor(end))
    idx = torch.arange(num_steps + 1, dtype=torch.float32)
    steps = 1 - idx / num_steps
    raw = -torch.sigmoid(steps * (end - start) + start) + v_end
    return torch.clamp(raw / (v_end - v_start), min=1e-9, max=1.0)


def initial_noise(num_samples: int, generator: torch.Generator) -> torch.Tensor:
    noise = torch.randn(num_samples, 3, generator=generator)
    return noise / noise.norm(dim=-1, keepdim=True)


def sample_flow(net: GeoAdaLNMLP, emb: torch.Tensor, num_samples: int, num_steps: int, seed: int = 0) -> np.ndarray:
    generator = torch.Generator().manual_seed(seed)
    x = initial_noise(num_samples, generator)
    gammas = sigmoid_gammas(num_steps)
    with torch.no_grad():
        for now, nxt in zip(gammas[:-1], gammas[1:], strict=False):
            gamma = now.reshape(1)
            x = x + (nxt - now) * net(x, gamma, emb)
            x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    lat = torch.rad2deg(torch.asin(x[:, 2].clamp(-1, 1)))
    lon = torch.rad2deg(torch.atan2(x[:, 1], x[:, 0]))
    return torch.stack([lat, lon], dim=-1).numpy()


def condition_embedding(image_path: str, model: str, offline: bool) -> torch.Tensor:
    processor = CLIPProcessor.from_pretrained(model, local_files_only=offline)
    vision = CLIPVisionModel.from_pretrained(model, local_files_only=offline).eval()
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        inputs = processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        return vision(**inputs).last_hidden_state[:, 0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="geo-rails._plonk_torch")
    parser.add_argument("image")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embed-model", default="geolocal/StreetCLIP")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if args.num_samples < 1 or args.num_steps < 2:
        parser.error("num-samples >= 1 and num-steps >= 2")
    started = time.monotonic()
    emb = condition_embedding(args.image, args.embed_model, args.offline)
    net = load_network(Path(args.weights))
    samples = sample_flow(net, emb, args.num_samples, args.num_steps, args.seed)
    payload = {
        "image": str(args.image),
        "backend": "aidet-plonk",
        "latency_s": round(time.monotonic() - started, 2),
        "samples": samples.round(6).tolist(),
    }
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
