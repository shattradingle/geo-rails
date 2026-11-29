"""Fast CPU Stage-1 geometric screening: XFeat, AKAZE fallback.

Designed to cut 25-100 Street View captures down to the top-10 before the
expensive LightGlue verification pass.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ._aidet_client import call_aidet
from ._geoclip_assets import AIDET_PYTHON

__all__ = (
    "XFEAT_FILES", "ScreenError", "ScreenResult", "cache_dir", "ensure_assets",
    "parse_pairs", "screen_candidates_xfeat",
)

ROOT = Path(__file__).resolve().parents[1]
GH = "https://raw.githubusercontent.com/verlab/accelerated_features/main"
XFEAT_FILES = {
    "xfeat.py": f"{GH}/modules/xfeat.py",
    "model.py": f"{GH}/modules/model.py",
    "interpolator.py": f"{GH}/modules/interpolator.py",
    "xfeat.pt": f"{GH}/weights/xfeat.pt",
}
INLIER_SATURATION = 250.0


class ScreenError(RuntimeError):
    """Candidate screening could not produce a trustworthy ranking."""


@dataclass(frozen=True)
class ScreenResult:
    path: str
    matches: int
    inliers: int
    score: float
    backend: str
    error: str | None = None

    def to_tuple(self) -> tuple[str, int, int, float, str]:
        return (self.path, self.matches, self.inliers, self.score, self.backend)


def cache_dir(path: str | os.PathLike[str] | None = None) -> Path:
    if path is not None:
        return Path(path)
    default = Path.home() / ".cache/geo_rails/xfeat"
    return Path(os.environ.get("GEO_RAILS_XFEAT_DIR", default))


def _fetch(name: str, url: str, dest: Path, root: Path, timeout: float) -> None:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - zero venv ships requests
        raise ScreenError(f"XFeat assets offline; requests missing ({name})") from exc
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            if resp.status_code != 200:
                raise ScreenError(f"XFeat download {name} HTTP {resp.status_code}")
            fd, tmp = tempfile.mkstemp(dir=root, prefix=name, suffix=".part")
            try:
                with os.fdopen(fd, "wb") as handle:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            handle.write(chunk)
                if os.path.getsize(tmp) == 0:
                    raise ScreenError(f"XFeat download {name} was empty")
                os.replace(tmp, dest)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
    except (OSError, requests.RequestException) as exc:
        raise ScreenError(f"XFeat assets unavailable: cannot download {name}: {exc}") from exc


def ensure_assets(
    path: str | os.PathLike[str] | None = None, *, timeout: float = 60.0
) -> Path:
    root = cache_dir(path)
    root.mkdir(parents=True, exist_ok=True)
    for name, url in XFEAT_FILES.items():
        dest = root / name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        _fetch(name, url, dest, root, timeout)
    return root


def _gray(path: str | os.PathLike[str], max_side: int = 900) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"cannot decode image: {path}")
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)),
                           interpolation=cv2.INTER_AREA)
    return image


def _inliers(pairs: np.ndarray) -> int:
    if len(pairs) < 8:
        return 0
    src = pairs[:, :2].astype(np.float32).reshape(-1, 1, 2)
    dst = pairs[:, 2:4].astype(np.float32).reshape(-1, 1, 2)
    _matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return 0 if mask is None else int(mask.sum())


def _score(inliers: int, matches: int = 0) -> float:
    geometric = math.log1p(max(0, inliers)) / math.log1p(INLIER_SATURATION)
    support = math.log1p(max(0, matches)) / math.log1p(400)
    return round(min(1.0, 0.85 * geometric + 0.15 * support), 6)


def _fallback_name() -> str:
    return "akaze" if hasattr(cv2, "AKAZE_create") else "orb"


def _fallback_detector() -> cv2.Feature2D:
    # Some OpenCV builds (including this box's) omit AKAZE; ORB is binary too.
    if hasattr(cv2, "AKAZE_create"):
        return cv2.AKAZE_create()
    return cv2.ORB_create(nfeatures=2000)


def _akaze_pairs(target: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    detector = _fallback_detector()
    kp_t, des_t = detector.detectAndCompute(target, None)
    kp_c, des_c = detector.detectAndCompute(candidate, None)
    if des_t is None or des_c is None or len(kp_t) < 8 or len(kp_c) < 8:
        return np.empty((0, 4), dtype=np.float32)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_t, des_c, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    return np.asarray(
        [[kp_t[m.queryIdx].pt[0], kp_t[m.queryIdx].pt[1],
          kp_c[m.trainIdx].pt[0], kp_c[m.trainIdx].pt[1]] for m in good],
        dtype=np.float32,
    ).reshape(-1, 4)


def _parse_pairs(payload: object, candidates: list[str]) -> dict[str, np.ndarray]:
    if not isinstance(payload, dict):
        raise ScreenError("XFeat payload is not an object")
    raw = payload.get("pairs")
    if not isinstance(raw, dict):
        raise ScreenError("XFeat payload has no pairs mapping")
    parsed: dict[str, np.ndarray] = {}
    for path in candidates:
        rows = raw.get(path, [])
        if not isinstance(rows, list):
            raise ScreenError(f"XFeat pairs for {path} are not a list")
        for row in rows:
            if not isinstance(row, list) or len(row) != 4:
                raise ScreenError(f"XFeat pair for {path} is malformed")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in row):
                raise ScreenError(f"XFeat pair for {path} is not numeric")
        pairs = np.asarray(rows, dtype=np.float64).reshape(-1, 4)
        if not np.all(np.isfinite(pairs)):
            raise ScreenError(f"XFeat pair for {path} is non-finite")
        parsed[path] = pairs
    return parsed


def parse_pairs(stdout: str, candidates: list[str]) -> dict[str, np.ndarray]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ScreenError("XFeat worker printed nothing")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ScreenError(f"XFeat worker output not JSON: {exc}") from exc
    return _parse_pairs(payload, candidates)


def _run_xfeat(query: Path, candidates: list[Path], exe: Path, root: Path,
               timeout: float) -> dict[str, np.ndarray]:
    names = [str(p) for p in candidates]
    cached = call_aidet(
        "xfeat",
        {"query": str(query), "candidates": names, "cache_dir": str(root)},
        timeout=timeout,
    )
    if cached is not None:
        try:
            return _parse_pairs(cached, names)
        except ScreenError:
            pass  # malformed worker output falls back to the proven worker
    env = os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
    cmd = [str(exe), "-m", "geo_rails._xfeat_torch", str(query),
           *names, "--cache-dir", str(root)]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            cwd=ROOT, env=env, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ScreenError(f"XFeat worker exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise ScreenError(f"XFeat worker rc={proc.returncode}: {proc.stderr.strip()[-300:]}")
    return parse_pairs(proc.stdout, names)


def _rank(pairs: dict[str, np.ndarray], backend: str) -> list[ScreenResult]:
    results = []
    for path, rows in pairs.items():
        count = _inliers(rows)
        results.append(ScreenResult(path, len(rows), count, _score(count, len(rows)), backend))
    results.sort(key=lambda r: (r.score, r.inliers, r.matches), reverse=True)
    return results


def _decode_candidates(candidates: list[Path]) -> tuple[list[Path], list[ScreenResult]]:
    usable: list[Path] = []
    failed: list[ScreenResult] = []
    for path in candidates:
        try:
            _gray(path)
            usable.append(path)
        except FileNotFoundError as exc:
            failed.append(ScreenResult(str(path), 0, 0, 0.0, "none", str(exc)))
    return usable, failed


def _akaze_rank(query: Path, usable: list[Path]) -> list[ScreenResult]:
    target = _gray(query)
    pairs = {str(path): _akaze_pairs(target, _gray(path)) for path in usable}
    return _rank(pairs, _fallback_name())


def screen_candidates_xfeat(
    query_path: str | os.PathLike[str],
    candidate_paths: list[str | os.PathLike[str]],
    top_k: int = 10,
    *,
    timeout: float = 300.0,
    python_exe: str | os.PathLike[str] | None = None,
    allow_fallback: bool = True,
    assets_dir: str | os.PathLike[str] | None = None,
) -> list[ScreenResult]:
    """Rank candidates by geometric support; XFeat first, AKAZE when uncached."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    query = Path(query_path)
    if not query.is_file():
        raise FileNotFoundError(f"query image missing: {query}")
    candidates = [Path(p) for p in candidate_paths]
    if not candidates:
        raise ValueError("no candidate images supplied")
    usable, failed = _decode_candidates(candidates)
    if not usable:
        raise ScreenError("none of the candidate images could be decoded")
    exe = Path(python_exe or AIDET_PYTHON)
    errors: list[str] = []
    ranked: list[ScreenResult] = []
    if exe.is_file():
        try:
            root = ensure_assets(assets_dir)
            pairs = _run_xfeat(query, usable, exe, root, timeout)
            ranked = _rank(pairs, "xfeat")
        except (ScreenError, OSError, ValueError) as exc:
            errors.append(f"xfeat: {exc}")
    else:
        errors.append(f"xfeat: aidet interpreter missing: {exe}")
    if not ranked:
        if not allow_fallback:
            raise ScreenError("; ".join(errors))
        ranked = _akaze_rank(query, usable)
    ranked.extend(failed)
    return ranked[:top_k]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="XFeat Stage-1 screening")
    parser.add_argument("query")
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--cache-dir")
    args = parser.parse_args(argv)
    try:
        results = screen_candidates_xfeat(
            args.query, args.candidates, args.top_k, assets_dir=args.cache_dir
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    if args.json:
        print(json.dumps([r.__dict__ for r in results]))
    else:
        for hit in results:
            print(f"{hit.inliers:5d} {hit.score:.3f}  {hit.backend:6s} {hit.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
