"""Safe OSV-5M CLIP prior: a rural Turn-0 fallback for StreetCLIP misses.

``gips-mai/clip_finetuned_osv5m`` is street-level-tuned, so it disagrees with
StreetCLIP exactly where StreetCLIP is weakest (rural, non-urban frames). It is
only ever pulled through :func:`_safe_weights.pull_safe_hf_repo` — verified
safetensors, no pickle, no remote code — and only ever scores through the warm
aidet daemon, which reuses the zero-shot CLIP scorer instead of loading a second
copy of torch.

Everything here degrades to "unavailable": no weights staged, no worker, or a
failed pull all read as ``None``, and the deterministic gate keeps whatever
StreetCLIP already decided. Nothing in this module spawns a cold subprocess.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._aidet_client import call_aidet
from ._safe_weights import UnsafeWeightError, pull_safe_hf_repo
from ._zeroshot import ZeroShotError, normalize_prompts, validate_scores
from .streetclip import PROMPT

logger = logging.getLogger(__name__)

REPO = "gips-mai/clip_finetuned_osv5m"
OP = "osv5m_scores"
BACKEND = "aidet-osv5m"
DEFAULT_MODELS_ROOT = Path(
    os.environ.get("GEO_RAILS_MODELS_DIR", "./models/geo_rails_lab")
)
WORKER_TIMEOUT = 30.0
PULL_TIMEOUT = 120.0
CONFIDENCE_FLOOR = 0.55
BLEND_WEIGHT = 0.35
# Cue values a rural/non-urban frame reports; urban StreetCLIP is reliable here.
RURAL_TAGS = frozenset({
    "rural", "remote", "farmland", "farm", "wilderness", "agricultural",
    "rugged", "field", "fields", "moorland", "outback",
})
_CUE_WORDS = re.compile(r"[^a-z]+")


class OsvPriorError(ValueError):
    """The OSV-5M prior was asked for something it cannot score."""


def models_root(root: str | os.PathLike[str] | None = None) -> Path:
    if root is not None:
        return Path(root)
    override = os.environ.get("GEO_OSV5M_DIR") or os.environ.get("GEO_RAILS_MODELS_DIR")
    return Path(override).expanduser() if override else DEFAULT_MODELS_ROOT


def _verified(directory: Path) -> Path | None:
    """A staged repo is usable only with safetensors weights and a config."""
    if not directory.is_dir():
        return None
    if not (directory / "config.json").is_file():
        return None
    return directory if any(directory.glob("*.safetensors")) else None


def weights_path(root: str | os.PathLike[str] | None = None) -> Path | None:
    """The verified OSV-5M directory, or None when nothing is staged."""
    override = os.environ.get("GEO_OSV5M_WEIGHTS")
    if override and root is None:
        return _verified(Path(override))
    return _verified(models_root(root) / REPO.replace("/", "__"))


def ensure_weights(
    root: str | os.PathLike[str] | None = None,
    *,
    pull: bool = False,
    timeout: float = PULL_TIMEOUT,
    session: Any = None,
) -> Path | None:
    """Staged weights, pulling the allowlisted safetensors repo only when asked."""
    staged = weights_path(root)
    if staged is not None or not pull:
        return staged
    try:
        pull_safe_hf_repo(REPO, models_root(root), timeout=timeout, session=session)
    except (UnsafeWeightError, OSError, ValueError) as exc:
        logger.warning("OSV-5M pull refused or failed: %s: %s", type(exc).__name__, exc)
        return None
    return weights_path(root)


def prompts_for(labels: Sequence[str]) -> tuple[str, ...]:
    """Same prompt template as StreetCLIP so the two scoreings stay comparable."""
    return normalize_prompts([PROMPT.format(label=label) for label in labels])


@dataclass(frozen=True)
class OsvRequest:
    """One scoring job, parsed once at the socket/worker boundary."""

    image: Path
    prompts: tuple[str, ...]
    weights_dir: Path

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> OsvRequest:
        image = payload.get("image")
        if not isinstance(image, str) or not image.strip():
            raise OsvPriorError("image must be non-blank text")
        raw_prompts = payload.get("prompts")
        if not isinstance(raw_prompts, list) or not all(
            isinstance(value, str) for value in raw_prompts
        ):
            raise OsvPriorError("prompts must be a list of strings")
        staged = payload.get("weights_dir")
        if not isinstance(staged, str) or not staged.strip():
            raise OsvPriorError("weights_dir must be non-blank text")
        verified = _verified(Path(staged))
        if verified is None:
            raise OsvPriorError(f"OSV-5M weights not staged: {staged}")
        return cls(Path(image), normalize_prompts(raw_prompts), verified)

    def to_payload(self) -> dict[str, Any]:
        return {
            "image": str(self.image),
            "prompts": list(self.prompts),
            "weights_dir": str(self.weights_dir),
        }


def parse_scores(raw: Mapping[str, Any], expected: int) -> tuple[float, ...]:
    """Validate the daemon reply; a malformed vector is a bug, not a soft miss."""
    return validate_scores(raw.get("scores"), expected)


def score_labels(
    image: str | os.PathLike[str],
    labels: Sequence[str],
    *,
    root: str | os.PathLike[str] | None = None,
    timeout: float = WORKER_TIMEOUT,
    client: Callable[..., dict[str, Any] | None] = call_aidet,
) -> dict[str, float] | None:
    """OSV-5M probability per country label, or None when it cannot vote."""
    staged = weights_path(root)
    if staged is None:
        return None
    request = OsvRequest(Path(image), prompts_for(labels), staged)
    raw = client(OP, request.to_payload(), timeout=timeout)
    if raw is None:
        return None
    scores = parse_scores(raw, len(request.prompts))
    return {label: score for label, score in zip(labels, scores, strict=True)}


def worker_scores(cache: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Warm-daemon op: OSV-5M CLIP over the same prompts, weights kept resident."""
    from . import _zeroshot

    request = OsvRequest.from_payload(payload)
    if not request.image.is_file():
        raise FileNotFoundError(f"image missing: {request.image}")
    loaded = cache.get(
        f"osv5m:{request.weights_dir}",
        lambda: _zeroshot.load_clip(str(request.weights_dir)),
    )
    inner = _zeroshot.ScoreRequest(
        request.image, request.prompts, model=str(request.weights_dir)
    )
    return {
        "backend": BACKEND,
        "repo": REPO,
        "scores": list(_zeroshot.forward_scores(inner, loaded)),
    }


def rural_cues(observed: Sequence[str]) -> bool:
    """True when a Turn-0 cue says the frame is not a street-level urban scene."""
    for cue in observed:
        _, _, value = str(cue).partition(":")
        if RURAL_TAGS.intersection(_CUE_WORDS.split(value.lower())):
            return True
    return False


def needs_ensemble(scores: Sequence[tuple[str, float]], cues: Sequence[str]) -> bool:
    """StreetCLIP is trusted until it is unsure, or the frame is plainly rural."""
    if rural_cues(cues):
        return True
    return not scores or max(score for _, score in scores) < CONFIDENCE_FLOOR


def ensemble_country_scores(
    image: str | os.PathLike[str],
    scores: Sequence[tuple[str, float]],
    cues: Sequence[str],
    *,
    root: str | os.PathLike[str] | None = None,
    timeout: float = WORKER_TIMEOUT,
    scorer: Callable[..., dict[str, float] | None] | None = None,
) -> tuple[tuple[str, float], ...]:
    """Blend OSV-5M into weak StreetCLIP country rows; unchanged otherwise.

    Rows are ``(label, probability)`` pairs so this module never imports the
    caller's score type, which would make ``meta`` and this file import each other.
    """
    rows = tuple((str(label), float(score)) for label, score in scores)
    if not rows or not needs_ensemble(rows, cues):
        return rows
    try:
        prior = (scorer or score_labels)(
            image, [label for label, _ in rows], root=root, timeout=timeout)
    except (OsvPriorError, ZeroShotError, OSError, RuntimeError) as exc:
        logger.warning("OSV-5M prior unavailable: %s: %s", type(exc).__name__, exc)
        return rows
    if not prior:
        return rows
    blended = [
        (label, round((1.0 - BLEND_WEIGHT) * score + BLEND_WEIGHT * prior[label], 6))
        if label in prior
        else (label, score)
        for label, score in rows
    ]
    blended.sort(key=lambda row: row[1], reverse=True)
    return tuple(blended)
