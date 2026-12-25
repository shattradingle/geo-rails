"""Two-stage visual match: DINOv2 scene cosine + SIFT/RANSAC geometry.

The torch model runs in the aidet venv as a subprocess; the fast zero venv only
does OpenCV keypoints, so importing this module stays cheap.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from . import _vpr_query, embed_vpr, match_lg, match_xfeat
from ._match_geometry import spatial_inliers

ROOT = Path(__file__).resolve().parents[1]
AIDET_PYTHON = Path.home() / ".venvs/aidet/bin/python"
DEFAULT_MODEL = "dinov2"
GEOMETRY_WEIGHT = 0.45
SEMANTIC_WEIGHT = 0.55
INLIER_SATURATION = 250.0
DENSE_RESCUE_MIN_SIM = 0.25


def inlier_score(inliers: int) -> float:
    """Log saturation: LightGlue 450 inliers must clearly beat 40 noisy ones."""
    return min(1.0, math.log1p(max(0, inliers)) / math.log1p(INLIER_SATURATION))


def classify_match_decision(ranked: list[dict[str, object]]) -> dict[str, object]:
    """Apply the abstention gate before anyone turns a score into a pin.

    Twelve inliers with a clear margin may pass even when daytime DINOv2 is weak.
    """
    if not ranked:
        return {"decision": "ABSTAIN", "tier": "ABSTAIN", "margin": 0.0, "top1_inliers": 0, "top1_sim": 0.0, "reason": "no candidates"}
    top1, top2 = ranked[0], ranked[1] if len(ranked) > 1 else {}
    top1_inliers = int(top1.get("inliers") or 0)
    top1_sim = float(top1.get("dinov2_sim") or 0.0)
    margin = max(0.0, float(top1.get("combined_score") or 0.0) - float(top2.get("combined_score") or 0.0))
    if top1_inliers < 12:
        reason = "fewer than 12 geometric inliers"
        return {"decision": "ABSTAIN", "tier": "ABSTAIN", "margin": round(margin, 6), "top1_inliers": top1_inliers, "top1_sim": top1_sim, "reason": reason}
    if top1_sim < 0.55 and margin < 0.04 and top1_inliers < 35:
        reason = "low inliers + weak semantic"
        return {"decision": "ABSTAIN", "tier": "ABSTAIN", "margin": round(margin, 6), "top1_inliers": top1_inliers, "top1_sim": top1_sim, "reason": reason}
    if margin < 0.04 and top1_inliers < 35:
        reason = "flat margin with weak geometry"
        return {"decision": "ABSTAIN", "tier": "ABSTAIN", "margin": round(margin, 6), "top1_inliers": top1_inliers, "top1_sim": top1_sim, "reason": reason}
    if top1_inliers >= 120 and top1_sim >= 0.78 and margin >= 0.08:
        tier = "CONFIRMED"
    elif top1_inliers >= 50 and top1_sim >= 0.65:
        tier = "STRONG"
    else:
        tier = "PLAUSIBLE"
    return {"decision": tier, "tier": tier, "margin": round(margin, 6), "top1_inliers": top1_inliers, "top1_sim": top1_sim, "reason": "passes abstention gate"}


class MatchError(RuntimeError):
    """The visual scorer could not produce a trustworthy ranking."""


@dataclass(frozen=True)
class CandidateMatch:
    path: str
    dinov2_sim: float
    inliers: int
    combined_score: float
    good_matches: int = 0
    backend: str = DEFAULT_MODEL
    error: str | None = None
    matcher: str = "opencv"
    geometry_error: str | None = None


def _gray(path: str | os.PathLike[str], max_side: int = 900) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"cannot decode image: {path}")
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale < 1.0:
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return image


def _detector() -> cv2.Feature2D:
    try:
        return cv2.SIFT_create(nfeatures=1500)
    except cv2.error:
        return cv2.ORB_create(nfeatures=1500)

def _keypoints(image: np.ndarray, detector: cv2.Feature2D) -> tuple[object, object]:
    keypoints, descriptors = detector.detectAndCompute(image, None)
    return keypoints, descriptors


def _match_gray(
    target: np.ndarray, candidate: np.ndarray, detector: cv2.Feature2D, *,
    ratio: float = 0.75, ransac_px: float = 5.0, target_features: tuple | None = None,
) -> tuple[int, int]:
    kp_t, des_t = target_features if target_features is not None else _keypoints(target, detector)
    kp_c, des_c = _keypoints(candidate, detector)
    if des_t is None or des_c is None or len(kp_t) < 8 or len(kp_c) < 8:
        return 0, 0
    norm = cv2.NORM_HAMMING if detector.__class__.__name__.startswith("ORB") else cv2.NORM_L2
    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(des_t, des_c, k=2)
    good = [first for first, second in pairs if first.distance < ratio * second.distance]
    if len(good) < 8:
        return 0, len(good)
    good.sort(key=lambda m: m.distance)
    src = np.float32([kp_t[m.queryIdx].pt for m in good])
    dst = np.float32([kp_c[m.trainIdx].pt for m in good])
    return spatial_inliers(src, dst, target.size, candidate.size, ransac_px), len(good)


def geometric_score(target_path: str | os.PathLike[str], candidate_path: str | os.PathLike[str]) -> tuple[int, int]:
    """Return (RANSAC inliers, ratio-test good matches) for one pair."""
    return _match_gray(_gray(target_path), _gray(candidate_path), _detector())


def _worker_payload(stdout: str) -> dict[str, object]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise MatchError("embed worker printed nothing")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise MatchError(f"embed worker output is not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise MatchError("embed worker payload is not an object")
    if not isinstance(payload.get("model"), str):
        raise MatchError("embed worker returned no model name")
    raw_vectors = payload.get("vectors")
    if not isinstance(raw_vectors, dict) or not raw_vectors:
        raise MatchError("embed worker returned no vectors")
    return payload


def _worker_vector(path: object, values: object) -> np.ndarray:
    if not isinstance(path, str) or not isinstance(values, list) or not values:
        raise MatchError(f"bad vector for {path!r}")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        raise MatchError(f"non-numeric vector for {path}")
    vector = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise MatchError(f"non-finite vector for {path}")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise MatchError(f"zero-length vector for {path}")
    return vector / norm


def _parse_vectors(stdout: str) -> tuple[dict[str, np.ndarray], str]:
    payload = _worker_payload(stdout)
    raw_vectors = payload["vectors"]
    if not isinstance(raw_vectors, dict):
        raise MatchError("embed worker returned no vectors")
    vectors: dict[str, np.ndarray] = {}
    width: int | None = None
    for path, values in raw_vectors.items():
        vector = _worker_vector(path, values)
        if width is None:
            width = vector.size
        elif vector.size != width:
            raise MatchError("embedding dimensions differ")
        vectors[str(path)] = vector
    return vectors, str(payload["model"])


def _run_worker(paths: list[Path], model: str, *, offline: bool, timeout: float, python_exe: Path) -> tuple[dict[str, np.ndarray], str]:
    if not python_exe.is_file():
        raise MatchError(f"aidet interpreter missing: {python_exe}")
    cmd = [str(python_exe), "-m", "geo_rails.embed_dino", *map(str, paths)]
    cmd += ["--model", model]
    if offline:
        cmd.append("--offline")
    env = os.environ | {"PYTHONPATH": str(ROOT)}
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT, env=env, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MatchError(f"embed worker exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise MatchError(f"embed worker rc={proc.returncode}: {proc.stderr.strip()[-300:]}")
    return _parse_vectors(proc.stdout)


def _call_daemon_embed(
    paths: list[Path], backend: str, timeout: float
) -> tuple[dict[str, np.ndarray], str] | None:
    if backend != "dinov2":
        return None
    from . import _aidet_client

    daemon_res = _aidet_client.call_aidet(
        "vpr",
        {"images": [str(p) for p in paths], "backend": backend},
        timeout=timeout,
    )
    if not isinstance(daemon_res, dict):
        return None
    raw_vectors = daemon_res.get("vectors")
    if not isinstance(raw_vectors, dict) or not raw_vectors:
        return None
    try:
        vectors: dict[str, np.ndarray] = {}
        width: int | None = None
        for path, values in raw_vectors.items():
            vec = _worker_vector(path, values)
            if width is None:
                width = vec.size
            elif vec.size != width:
                return None
            vectors[str(path)] = vec
    except MatchError:
        return None
    if not all(str(p) in vectors for p in paths):
        return None
    return vectors, str(daemon_res.get("backend") or backend)


def embed_images(paths: list[Path], *, backend: str = DEFAULT_MODEL, timeout: float = 300.0, python_exe: Path | None = None, allow_fallback: bool = True) -> tuple[dict[str, np.ndarray], str]:
    """DINOv2 first (warm daemon when available); StreetCLIP vision tower fallback."""
    if python_exe is None:
        warm = _call_daemon_embed(paths, backend, timeout)
        if warm is not None:
            return warm
    exe = python_exe or AIDET_PYTHON
    try:
        return _run_worker(paths, backend, offline=False, timeout=timeout, python_exe=exe)
    except MatchError as first_error:
        if not allow_fallback:
            raise
        try:
            return _run_worker(paths, "streetclip", offline=True, timeout=timeout, python_exe=exe)
        except MatchError as second_error:
            raise MatchError(f"dinov2 failed ({first_error}); streetclip fallback failed ({second_error})") from second_error


def _geometry_scores(target: Path, target_gray: np.ndarray, grays: dict[str, np.ndarray], detector: cv2.Feature2D, matcher: str, timeout: float, python_exe: Path | None, dense_fallback: bool = True) -> dict[str, tuple[int, int, str, str | None]]:
    """Prefer one batched LightGlue run; any failure falls back per candidate."""
    if matcher not in {"opencv", "lightglue", "auto"}:
        raise ValueError(f"unknown matcher: {matcher}")
    learned: dict[str, match_lg.LightGlueMatch] = {}
    lg_error: str | None = None
    if matcher != "opencv":
        try:
            hits = match_lg.match_lightglue(
                str(target), list(grays), timeout=timeout,
                python_exe=python_exe, dense_fallback=dense_fallback,
            )
        except (match_lg.LightGlueError, FileNotFoundError) as exc:
            hits = []
            lg_error = str(exc)
        learned = {hit.path: hit for hit in hits}
    scores: dict[str, tuple[int, int, str, str | None]] = {}
    target_features = None
    for path, gray in grays.items():
        hit = learned.get(path)
        if hit is not None and hit.error is None:
            scores[path] = (hit.inliers, hit.matches, "lightglue", None)
            continue
        if target_features is None:
            target_features = _keypoints(target_gray, detector)
        inliers, good = _match_gray(target_gray, gray, detector, target_features=target_features)
        reason = hit.error if hit is not None else lg_error
        scores[path] = (inliers, good, "opencv", reason)
    return scores


def _views_to_rank(
    target: Path, usable: list[Path], grays: dict[str, np.ndarray], *,
    timeout: float, python_exe: Path | None, allow_fallback: bool,
    use_vpr: bool, screen_xfeat: bool, screen_top_k: int,
    vpr_upper_frac: float | None = None,
) -> tuple[list[Path], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], str]:
    """Apply optional XFeat pre-screen + VPR/upper-crop embedding."""
    if screen_xfeat and len(usable) > screen_top_k:
        hits = match_xfeat.screen_candidates_xfeat(target, usable, screen_top_k, timeout=timeout, python_exe=python_exe)
        keep = {hit.path for hit in hits}
        usable = [path for path in usable if str(path) in keep]
        grays = {key: value for key, value in grays.items() if key in keep}
    with tempfile.TemporaryDirectory(prefix="vpr_upper_") as tmp:
        u_map = embed_vpr.upper_crop_paths(usable, Path(tmp), vpr_upper_frac) if vpr_upper_frac else {}
        staged = _vpr_query.stage(target, Path(tmp)) if use_vpr else _vpr_query.QueryVariants()
        all_paths = [target, *usable, *u_map.values(), *staged.paths()]
        if use_vpr:
            vpr = embed_vpr.embed_vpr(all_paths, timeout=timeout, python_exe=python_exe)
            vecs = dict(zip(vpr.paths, vpr.vectors, strict=True))
            _vpr_query.blend_target(vecs, target, staged)
            model = vpr.backend_used
        else:
            vecs, model = embed_images(all_paths, timeout=timeout, python_exe=python_exe, allow_fallback=allow_fallback)
        upper_vecs = {k: vecs[str(up)] for k, up in u_map.items() if str(up) in vecs}
    return usable, grays, vecs, upper_vecs, model


def rank_candidates(
    target_path: str | os.PathLike[str],
    candidate_paths: list[str | os.PathLike[str]],
    *,
    timeout: float = 300.0, python_exe: Path | None = None,
    allow_fallback: bool = True, matcher: str = "lightglue",
    use_vpr: bool = False, screen_xfeat: bool = False, screen_top_k: int = 10,
    vpr_upper_frac: float | None = None,
) -> list[dict[str, object]]:
    """Rank candidate Street View PNGs; missing/undecodable candidates are kept last."""
    target = Path(target_path)
    if not target.is_file():
        raise FileNotFoundError(f"target image missing: {target}")
    candidates = [Path(p) for p in candidate_paths]
    if not candidates:
        raise ValueError("no candidate images supplied")
    target_gray, detector = _gray(target), _detector()
    usable, failed, grays = [], [], {}
    for path in candidates:
        try:
            grays[str(path)] = _gray(path)
            usable.append(path)
        except FileNotFoundError as exc:
            failed.append((path, str(exc)))
    if not usable:
        raise MatchError("none of the candidate images could be decoded")
    usable, grays, vectors, upper_vectors, model = _views_to_rank(
        target, usable, grays, timeout=timeout, python_exe=python_exe,
        allow_fallback=allow_fallback, use_vpr=use_vpr,
        screen_xfeat=screen_xfeat, screen_top_k=screen_top_k, vpr_upper_frac=vpr_upper_frac,
    )
    missing = [str(p) for p in [target, *usable] if str(p) not in vectors]
    if missing:
        raise MatchError(f"embed worker omitted: {missing[:3]}")
    sims, geo_keep = embed_vpr.top_vpr_paths(
        vectors[str(target)], usable, vectors, upper_vectors, screen_top_k,
        target_flip_vector=vectors.pop(f"{target}{_vpr_query.FLIP_KEY}", None),
    )
    top_grays = {k: v for k, v in grays.items() if k in geo_keep}
    max_sim = max((sims.get(k, 0.0) for k in top_grays), default=0.0)
    scores = _geometry_scores(
        target, target_gray, top_grays, detector, matcher, timeout, python_exe,
        max_sim >= DENSE_RESCUE_MIN_SIM,
    )
    matches: list[CandidateMatch] = []
    for path in usable:
        key = str(path)
        similarity = sims[key]
        inliers, good_matches, backend, geo_error = scores.get(key, (0, 0, "vpr_screened", None))
        combined = SEMANTIC_WEIGHT * similarity + GEOMETRY_WEIGHT * inlier_score(inliers)
        matches.append(CandidateMatch(
            key, round(similarity, 6), inliers, round(combined, 6),
            good_matches, model, None, backend, geo_error,
        ))
    for path, reason in failed:
        matches.append(CandidateMatch(str(path), 0.0, 0, 0.0, 0, model, reason))
    matches.sort(key=lambda m: (m.combined_score, m.dinov2_sim), reverse=True)
    ranking = [asdict(m) for m in matches]
    decision = classify_match_decision(ranking)
    if ranking:
        ranking[0].update({key: decision[key] for key in ("decision", "tier", "margin")})
    return ranking


def make_query_crop(source: str | os.PathLike[str], dest: str | os.PathLike[str], box: tuple[float, float, float, float] = (0.10, 0.18, 0.78, 0.88), *, gain: float = 1.06, quality: int = 88) -> str:
    """Realistic blind query: centre-left crop + brightness + JPEG re-encode."""
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode image: {source}")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or gain <= 0:
        raise ValueError(f"bad crop box/gain: {box}, {gain}")
    height, width = image.shape[:2]
    crop = image[int(y0 * height) : int(y1 * height), int(x0 * width) : int(x1 * width)]
    bright = np.clip(crop.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", bright, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise MatchError("JPEG encode failed")
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(encoded.tobytes())
    return str(target)
