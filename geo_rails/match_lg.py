"""LightGlue geometric stage: one aidet subprocess loads the model once for all pairs.

This module stays importable in the fast zero venv; torch/lightglue and weight
downloads happen only inside the worker process (:func:`main`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ._geoclip_assets import AIDET_PYTHON as AIDET_PYTHON
from ._match_geometry import spatial_inliers

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURE = "superpoint"
MAX_SIDE = 800
RANSAC_PX = 5.0
_DARK_LUMA = 80.0
CLAHE_INLIERS_FLOOR = 20


class LightGlueError(RuntimeError):
    """The LightGlue worker failed or returned untrustworthy counts."""


@dataclass(frozen=True)
class LightGlueMatch:
    path: str
    matches: int
    inliers: int
    error: str | None = None


def _load_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"cannot decode image: {path}")
    height, width = image.shape[:2]
    scale = min(1.0, MAX_SIDE / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _tensor(rgb: np.ndarray) -> Any:
    import torch

    return torch.from_numpy(rgb).float().permute(2, 0, 1).div(255.0)[None]


def _extractor_and_matcher(feature: str) -> tuple[Any, Any]:
    from lightglue import ALIKED, LightGlue, SuperPoint

    extractor = (
        SuperPoint(max_num_keypoints=1024)
        if feature == "superpoint"
        else ALIKED(max_num_keypoints=1024)
    )
    matcher = LightGlue(features=feature).eval()
    return extractor, matcher


def _clahe_rgb(rgb: np.ndarray) -> np.ndarray:
    """Boost local contrast on the L channel only, leaving colour intact."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lum, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    merged = cv2.merge((clahe.apply(lum), a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def _pair_counts(target: Any, candidate: Any, matcher: Any) -> LightGlueMatch:
    import torch

    with torch.no_grad():
        matches01 = matcher({"image0": target, "image1": candidate})
    pairs = matches01["matches"][0].detach().cpu().numpy()
    if not len(pairs):
        return LightGlueMatch("", 0, 0)
    kp0 = target["keypoints"][0].detach().cpu().numpy()
    kp1 = candidate["keypoints"][0].detach().cpu().numpy()
    chosen = (kp0[pairs[:, 0]], kp1[pairs[:, 1]])
    src_area = float(target["image_size"][0].prod().item())
    dst_area = float(candidate["image_size"][0].prod().item())
    inliers = spatial_inliers(*chosen, src_area, dst_area, RANSAC_PX)
    return LightGlueMatch("", int(len(pairs)), inliers)


def run_worker(
    target: Path,
    candidates: list[Path],
    feature: str,
    extractor: Any = None,
    matcher: Any = None,
) -> dict[str, object]:
    if candidate_feature_error := _validate_feature(feature):
        raise LightGlueError(candidate_feature_error)
    if extractor is None or matcher is None:
        extractor, matcher = _extractor_and_matcher(feature)
    target_rgb = _load_rgb(target)
    target_features = extractor.extract(_tensor(target_rgb))
    target_is_dark = float(target_rgb.mean()) < _DARK_LUMA
    clahe_target: Any = None
    results: list[dict[str, object]] = []
    for path in candidates:
        try:
            candidate_rgb = _load_rgb(path)
            candidate = extractor.extract(_tensor(candidate_rgb))
            matched = _pair_counts(target_features, candidate, matcher)
            if target_is_dark and matched.inliers < CLAHE_INLIERS_FLOOR:
                if clahe_target is None:
                    clahe_target = extractor.extract(
                        _tensor(_clahe_rgb(target_rgb)))
                boosted_candidate = (
                    extractor.extract(_tensor(_clahe_rgb(candidate_rgb)))
                    if float(candidate_rgb.mean()) < _DARK_LUMA
                    else candidate
                )
                boosted = _pair_counts(clahe_target, boosted_candidate, matcher)
                if (boosted.inliers, boosted.matches) > (matched.inliers, matched.matches):
                    matched = boosted
        except (OSError, RuntimeError, cv2.error) as exc:
            results.append(
                asdict(LightGlueMatch(str(path), 0, 0, f"{type(exc).__name__}: {exc}"))
            )
            continue
        results.append(
            asdict(LightGlueMatch(str(path), matched.matches, matched.inliers))
        )
    return {"feature": feature, "target": str(target), "results": results}


def _validate_feature(feature: str) -> str | None:
    if feature not in {"superpoint", "aliked"}:
        return f"unsupported feature: {feature}"
    return None


def _parse_result(item: object) -> LightGlueMatch:
    if not isinstance(item, dict):
        raise LightGlueError("LightGlue result is not an object")
    path = item.get("path")
    matches = item.get("matches")
    inliers = item.get("inliers")
    error = item.get("error")
    if not isinstance(path, str) or not path:
        raise LightGlueError("LightGlue result has no path")
    if (
        isinstance(matches, bool)
        or isinstance(inliers, bool)
        or not isinstance(matches, int)
        or not isinstance(inliers, int)
        or matches < 0
        or inliers < 0
        or inliers > matches
    ):
        raise LightGlueError(f"bad LightGlue counts for {path}")
    if error is not None and not isinstance(error, str):
        raise LightGlueError(f"bad LightGlue error for {path}")
    return LightGlueMatch(path, matches, inliers, error)


def parse_payload(stdout: str) -> list[LightGlueMatch]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise LightGlueError("LightGlue worker printed nothing")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise LightGlueError(f"LightGlue output is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise LightGlueError("LightGlue payload is not an object")
    raw = payload.get("results")
    if not isinstance(raw, list) or not raw:
        raise LightGlueError("LightGlue payload has no results")
    return [_parse_result(item) for item in raw]


def _call_daemon_lightglue(
    target: Path, candidates: list[Path], feature: str, timeout: float
) -> list[LightGlueMatch] | None:
    from . import _aidet_client

    daemon_res = _aidet_client.call_aidet(
        "lightglue",
        {
            "target": str(target),
            "candidates": [str(p) for p in candidates],
            "feature": feature,
        },
        timeout=timeout,
    )
    if not isinstance(daemon_res, dict):
        return None
    raw = daemon_res.get("results")
    if not isinstance(raw, list) or len(raw) != len(candidates):
        return None
    try:
        return [_parse_result(item) for item in raw]
    except LightGlueError:
        return None


def _run_raw_lightglue(
    target: Path, candidates: list[Path], feature: str, timeout: float, python_exe: Path | None
) -> list[LightGlueMatch]:
    if python_exe is None:
        warm = _call_daemon_lightglue(target, candidates, feature, timeout)
        if warm is not None:
            return warm
    exe = python_exe or AIDET_PYTHON
    if not exe.is_file():
        raise LightGlueError(f"aidet interpreter missing: {exe}")
    cmd = [
        str(exe), "-m", "geo_rails.match_lg", "--worker",
        "--target", str(target), "--feature", feature,
        "--candidates", *map(str, candidates),
    ]
    env = os.environ | {"PYTHONPATH": str(ROOT)}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT, env=env, check=False)
    except subprocess.TimeoutExpired as exc:
        raise LightGlueError(f"LightGlue worker exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise LightGlueError(f"LightGlue worker rc={proc.returncode}: {proc.stderr.strip()[-400:]}")
    return parse_payload(proc.stdout)


def match_lightglue(
    target_path: str | os.PathLike[str],
    candidate_paths: list[str | os.PathLike[str]],
    *,
    feature: str = DEFAULT_FEATURE,
    timeout: float = 120.0,
    python_exe: Path | None = None,
    dense_fallback: bool = True,
) -> list[LightGlueMatch]:
    """Batch every candidate into one worker call so the model loads exactly once."""
    target = Path(target_path)
    if not target.is_file():
        raise FileNotFoundError(f"target image missing: {target}")
    candidates = [Path(p) for p in candidate_paths]
    if not candidates:
        raise ValueError("no candidate images supplied")
    if candidate_feature_error := _validate_feature(feature):
        raise LightGlueError(candidate_feature_error)
    results = _run_raw_lightglue(target, candidates, feature, timeout, python_exe)
    if dense_fallback and results and max(r.inliers for r in results) < 12:
        from . import match_loftr
        return match_loftr.dense_rescue(target, results, timeout=timeout, python_exe=python_exe)
    return results


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="geo-rails.match_lg")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--target", required=True)
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument(
        "--feature", choices=["superpoint", "aliked"], default=DEFAULT_FEATURE
    )
    args = parser.parse_args(argv)
    try:
        payload = run_worker(
            Path(args.target), [Path(p) for p in args.candidates], args.feature
        )
    except (LightGlueError, OSError, RuntimeError, ValueError) as exc:
        print(f"match_lg: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
