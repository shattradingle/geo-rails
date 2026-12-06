"""Shared zero-shot CLIP prompt scorer, executed in the cached aidet venv.

The zero venv has no torch, so inference runs in the warm aidet daemon when it
is reachable and falls back to one JSON-ful subprocess otherwise.  Tests inject
their own scorer; this module owns both process boundaries and all parsing.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._aidet_client import call_aidet

MODEL = "geolocal/StreetCLIP"
AIDET_PYTHON = Path.home() / ".venvs/aidet/bin/python"
ROOT = Path(__file__).resolve().parents[1]
WORKER_TIMEOUT = 900.0
MAX_PROMPTS = 512

_SCRIPT = r"""
import json, sys
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
model = CLIPModel.from_pretrained("geolocal/StreetCLIP", local_files_only=True)
proc = CLIPProcessor.from_pretrained("geolocal/StreetCLIP", local_files_only=True)
image = Image.open(sys.argv[1]).convert("RGB")
prompts = json.loads(sys.argv[2])
inputs = proc(text=prompts, images=image, return_tensors="pt", padding=True)
with torch.inference_mode():
    logits = model(**inputs).logits_per_image
print(json.dumps(logits.softmax(dim=1)[0].tolist()))
"""


class ZeroShotError(RuntimeError):
    """The aidet worker could not return one finite probability per prompt."""


def normalize_prompts(prompts: Sequence[str]) -> tuple[str, ...]:
    """Trim prompts before any forward pass; blank or oversized input is a bug."""
    clean = tuple(str(prompt).strip() for prompt in prompts)
    if not clean or any(not prompt for prompt in clean):
        raise ValueError("prompts must be a non-empty list of non-empty strings")
    if len(clean) > MAX_PROMPTS:
        raise ValueError(f"at most {MAX_PROMPTS} prompts, got {len(clean)}")
    return clean


@dataclass(frozen=True)
class ScoreRequest:
    """One scored image, parsed from the worker payload at the socket boundary."""

    image: Path
    prompts: tuple[str, ...]
    model: str = MODEL

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ScoreRequest:
        image = payload.get("image")
        if not isinstance(image, str) or not image.strip():
            raise ValueError("image must be non-blank text")
        raw = payload.get("prompts")
        if not isinstance(raw, list) or not all(isinstance(v, str) for v in raw):
            raise ValueError("prompts must be a list of strings")
        model = payload.get("model", MODEL)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be non-blank text")
        # Allowlist: a stray id would pull unreviewed weights into the daemon.
        if model != MODEL:
            raise ValueError(f"model must be {MODEL!r}, got {model!r}")
        return cls(Path(image), normalize_prompts(raw), model)

    def to_payload(self) -> dict[str, Any]:
        return {"image": str(self.image), "prompts": list(self.prompts), "model": self.model}


def validate_scores(raw: object, expected: int) -> tuple[float, ...]:
    """Validate a score vector from either the worker or an injected scorer."""
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != expected:
        raise ZeroShotError(f"expected {expected} scores, got {raw!r}")
    scores: list[float] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ZeroShotError(f"score is not numeric: {value!r}")
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ZeroShotError(f"score out of [0,1]: {value!r}")
        scores.append(float(value))
    return tuple(scores)


def parse_scores(stdout: str, expected: int) -> tuple[float, ...]:
    """Parse the worker boundary; malformed or out-of-range scores are rejected."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ZeroShotError("zero-shot worker printed nothing")
    try:
        raw = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ZeroShotError(f"zero-shot output is not JSON: {exc}") from exc
    return validate_scores(raw, expected)


def _load_clip(model: str) -> tuple[Any, Any]:
    """Load evaluate-only weights; only ever called inside the aidet venv."""
    from transformers import CLIPModel, CLIPProcessor

    clip = CLIPModel.from_pretrained(model, local_files_only=True)
    processor = CLIPProcessor.from_pretrained(model, local_files_only=True)
    return clip.eval(), processor


def forward_scores(
    request: ScoreRequest, loaded: tuple[Any, Any]
) -> tuple[float, ...]:
    """Softmax each prompt against one image, reusing resident weights."""
    import torch
    from PIL import Image

    clip, processor = loaded
    with Image.open(request.image) as opened:
        rgb = opened.convert("RGB")
    inputs = processor(
        text=list(request.prompts), images=rgb, return_tensors="pt", padding=True
    )
    with torch.inference_mode():
        probs = clip(**inputs).logits_per_image.softmax(dim=1)[0]
    return validate_scores(probs.tolist(), len(request.prompts))


def worker_scores(cache: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Warm-worker op: score raw prompts, refusing every model but ``MODEL``."""
    request = ScoreRequest.from_payload(payload)
    if not request.image.is_file():
        raise FileNotFoundError(f"image missing: {request.image}")
    loaded = cache.get(
        f"zeroshot:{request.model}", lambda: _load_clip(request.model)
    )
    return {"scores": list(forward_scores(request, loaded))}


def warm_scores(
    request: ScoreRequest, timeout: float
) -> tuple[float, ...] | None:
    """Try the warm daemon; None means the one-shot worker must run instead."""
    result = call_aidet("streetclip_scores", request.to_payload(), timeout=timeout)
    if result is None:
        return None
    raw = result.get("scores")
    # The daemon is ours, so a malformed vector is a bug, never a soft miss.
    return validate_scores(raw, len(request.prompts))


def score_prompts(
    image_path: str | os.PathLike[str],
    prompts: Sequence[str],
    *,
    timeout: float = WORKER_TIMEOUT,
    python_exe: str | os.PathLike[str] | None = None,
) -> tuple[float, ...]:
    """Return softmax probability for each prompt, in prompt order.

    The warm daemon keeps StreetCLIP resident; an explicit ``python_exe`` (tests,
    callers pinning an interpreter) always takes the one-shot subprocess path.
    """
    chosen = normalize_prompts(prompts)
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"image missing: {image}")
    request = ScoreRequest(image, chosen)
    if python_exe is None:
        warm = warm_scores(request, timeout)
        if warm is not None:
            return warm
    exe = Path(python_exe or AIDET_PYTHON)
    if not exe.is_file():
        raise FileNotFoundError(f"aidet interpreter missing: {exe}")
    env = os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
    try:
        proc = subprocess.run(
            [str(exe), "-c", _SCRIPT, str(image), json.dumps(list(chosen))],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=ROOT,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"zero-shot worker exceeded {timeout}s") from exc
    if proc.returncode != 0:
        tail = proc.stderr.strip()[-300:]
        raise ZeroShotError(f"zero-shot worker rc={proc.returncode}: {tail}")
    return parse_scores(proc.stdout, len(chosen))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        print("usage: python -m geo_rails._zeroshot IMAGE PROMPT...", file=sys.stderr)
        return 2
    try:
        scores = score_prompts(args[0], args[1:])
    except (ZeroShotError, OSError, ValueError) as exc:
        print(f"zeroshot: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"scores": list(scores)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
