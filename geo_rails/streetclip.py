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


def predict(
    image_path: str | os.PathLike[str],
    labels: tuple[str, ...] | list[str] = DEFAULT_LABELS,
    model: str = MODEL,
    top_k: int = 5,
) -> StreetClipResult:
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"image missing: {src}")
    prompts = build_prompts(labels)
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    try:
        import torch
        from PIL import Image
    except ImportError as exc:
        raise RegionError("StreetCLIP needs torch, transformers, pillow") from exc

    started = time.monotonic()
    model_obj, processor, _ = _load(model)
    image = Image.open(src).convert("RGB")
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
