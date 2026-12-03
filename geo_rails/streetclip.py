"""StreetCLIP zero-shot region scoring, runnable under the aidet venv.

The heavy imports stay inside ``predict`` so the zero venv can import this module
(and the CLI) without torch. Inference is offline against the HuggingFace cache.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

MODEL = "geolocal/StreetCLIP"
PROMPT = "a street view photo of {label}."
CACHE_DIR = Path.home() / ".cache/huggingface/hub"

# Country + city candidates. Countries give robust national priors; cities sharpen
# the final ranking after a country is plausible.
DEFAULT_LABELS = (
    "United Kingdom",
    "London, United Kingdom",
    "Manchester, United Kingdom",
    "Edinburgh, United Kingdom",
    "Ireland",
    "Dublin, Ireland",
    "France",
    "Paris, France",
    "Germany",
    "Berlin, Germany",
    "Spain",
    "Madrid, Spain",
    "Barcelona, Spain",
    "Portugal",
    "Lisbon, Portugal",
    "Italy",
    "Rome, Italy",
    "Netherlands",
    "Amsterdam, Netherlands",
    "Belgium",
    "Brussels, Belgium",
    "Poland",
    "Warsaw, Poland",
    "Latvia",
    "Riga, Latvia",
    "Lithuania",
    "Vilnius, Lithuania",
    "Estonia",
    "Tallinn, Estonia",
    "Sweden",
    "Stockholm, Sweden",
    "Norway",
    "Oslo, Norway",
    "Denmark",
    "Copenhagen, Denmark",
    "United States",
    "New York City, United States",
    "San Francisco, United States",
    "Canada",
    "Toronto, Canada",
    "Japan",
    "Tokyo, Japan",
    "Australia",
    "Sydney, Australia",
)


class RegionError(RuntimeError):
    """StreetCLIP could not produce a usable ranking."""


@dataclass(frozen=True)
class RegionScore:
    label: str
    score: float


@dataclass(frozen=True)
class StreetClipResult:
    image: str
    model: str
    latency_s: float
    predictions: tuple[RegionScore, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "image": self.image,
            "model": self.model,
            "latency_s": round(self.latency_s, 2),
            "predictions": [
                {"label": p.label, "score": p.score} for p in self.predictions
            ],
        }


def build_prompts(labels: tuple[str, ...] | list[str]) -> list[str]:
    """Validate labels before spending a forward pass on them."""
    clean = [" ".join(label.split()) for label in labels]
    if not clean:
        raise ValueError("at least one region label is required")
    if any(not label for label in clean):
        raise ValueError("region labels must not be empty")
    if len(set(clean)) != len(clean):
        raise ValueError("region labels must be unique")
    return [PROMPT.format(label=label) for label in clean]


@lru_cache(maxsize=1)
def _load(model: str) -> tuple[object, object, object]:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model_obj = CLIPModel.from_pretrained(
        model, cache_dir=str(CACHE_DIR), local_files_only=True
    )
    processor = CLIPProcessor.from_pretrained(
        model, cache_dir=str(CACHE_DIR), local_files_only=True
    )
    model_obj.eval()
    return model_obj, processor, torch


def _score_with_loaded(
    src: Path, labels: tuple[str, ...] | list[str], model: str, top_k: int,
    loaded: tuple[object, object, object],
) -> StreetClipResult:
    from PIL import Image

    prompts = build_prompts(labels)
    started = time.monotonic()
    model_obj, processor, torch = loaded
    with Image.open(src) as opened:
        image = opened.convert("RGB")
    inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
    with torch.inference_mode():
        logits = model_obj(**inputs).logits_per_image
    scores = logits.softmax(dim=1)[0].tolist()
    ranked = sorted(zip(labels, scores, strict=True), key=lambda x: -x[1])[:top_k]
    return StreetClipResult(
        str(src),
        model,
        time.monotonic() - started,
        tuple(RegionScore(label, round(score, 6)) for label, score in ranked),
    )


def worker_predict(cache: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Run StreetCLIP inside the warm aidet daemon using its bounded LRU cache."""
    image = str(payload.get("image") or "").strip()
    if not image:
        raise ValueError("image must be non-blank text")
    raw_labels = payload.get("labels")
    labels = (
        tuple(str(v) for v in raw_labels)
        if isinstance(raw_labels, list) and raw_labels
        else DEFAULT_LABELS
    )
    model = str(payload.get("model") or MODEL)
    top_k = int(payload.get("top_k") or 5)
    loaded = cache.get(f"streetclip:{model}", lambda: _load(model))
    return _score_with_loaded(Path(image), labels, model, top_k, loaded).to_dict()


def predict(
    image_path: str | os.PathLike[str],
    labels: tuple[str, ...] | list[str] = DEFAULT_LABELS,
    model: str = MODEL,
    top_k: int = 5,
) -> StreetClipResult:
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"image missing: {src}")
    build_prompts(labels)
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    try:
        loaded = _load(model)
    except ImportError as exc:
        raise RegionError("StreetCLIP needs torch, transformers, pillow") from exc
    return _score_with_loaded(src, labels, model, top_k, loaded)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(json.dumps({"error": "usage: -m geo_rails.streetclip IMAGE [LABELS...]"}))
        return 2
    labels = tuple(argv[2:]) or DEFAULT_LABELS
    result = predict(argv[1], labels)
    print(json.dumps(result.to_dict()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
