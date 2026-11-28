"""Shared zero-shot CLIP prompt scorer, executed in the cached aidet venv.

The zero venv has no torch, so inference runs as one JSON-ful subprocess.  Tests
inject their own scorer; this module only owns the process boundary and parsing.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

MODEL = "geolocal/StreetCLIP"
AIDET_PYTHON = Path.home() / ".venvs/aidet/bin/python"
ROOT = Path(__file__).resolve().parents[1]
WORKER_TIMEOUT = 900.0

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


def score_prompts(
    image_path: str | os.PathLike[str],
    prompts: Sequence[str],
    *,
    timeout: float = WORKER_TIMEOUT,
    python_exe: str | os.PathLike[str] | None = None,
) -> tuple[float, ...]:
    """Return softmax probability for each prompt, in prompt order."""
    chosen = tuple(p.strip() for p in prompts)
    if not chosen or any(not prompt for prompt in chosen):
        raise ValueError("prompts must be a non-empty list of non-empty strings")
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"image missing: {image}")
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
