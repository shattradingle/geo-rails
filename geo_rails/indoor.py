"""Indoor reflection dewarping, sharpness gating, and interior/car/screen clue extraction."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import crops

MIN_ROI_PX = 24
MIN_LAPLACIAN_VAR = 65.0
MIN_EDGE_DENSITY = 0.018
MAX_BLOCK_RATIO = 2.6
VISION_TIMEOUT_S = 60.0
TOOLS_LLM_ROLES: Path | None = (
    Path(os.environ["GEO_RAILS_TOOLS_DIR"]).expanduser() / "llm_roles.py"
    if os.environ.get("GEO_RAILS_TOOLS_DIR")
    else None
)
VALID_SCENES = frozenset({"room", "car", "hotel", "elevator", "corridor", "cafe", "screen", "unknown"})
INDOOR_PROMPT = (
    "Inspect this indoor/selfie/car frame plus any sharpened sharp-only reflection crops. "
    "Return ONLY valid JSON with keys: scene_type (room|car|hotel|elevator|corridor|cafe|screen|unknown), "
    "country_hints ([{clue, country, evidence, confidence}]), "
    "building_era ({era, evidence, confidence} or null), "
    "car_trim ({make, model, year_range, steering_side, evidence} or null), "
    "screen_clues ([{text_or_ui, locale_or_tz, evidence}]), "
    "reflection_clues ([{kind, visible_detail, evidence}]). "
    "Look strictly for physical infrastructure: wall sockets (Type G/C/F/A/B/I), radiators, "
    "window latches/tilt-turn frames, signage/script, bottle/menu labels, car trim/steering side/badges, "
    "and legible screen text. NEVER infer country or region from a person's ethnicity, face, hair, "
    "makeup, or clothing — ignore patrons completely. Omit guesses without visible physical evidence."
)

_APPEARANCE_HINT_TOKENS = (
    "patron appearance",
    "person appearance",
    "ethnicity",
    "ethnic",
    "east asian patron",
    "asian patron",
    "beauty trends",
    "makeup",
    "hair styling",
    "hairstyle",
    "facial features",
    "skin tone",
)
_HARD_INFRA_CLUE_TOKENS = (
    "socket",
    "outlet",
    "plug",
    "radiator",
    "steering",
    "voltage",
    "postcode",
    "currency",
    "license plate",
    "number plate",
    "road sign",
    "signage",
    "sign",
    "menu",
    "label",
    "script",
    "storefront",
    "text",
)


@dataclass(frozen=True)
class ReflectionFinding:
    kind: str
    box: tuple[int, int, int, int]
    status: str
    reason: str
    sharpness_before: float
    sharpness_after: float
    edge_density: float
    block_ratio: float
    crop_path: str = ""
    enhanced_path: str = ""


@dataclass(frozen=True)
class IndoorReport:
    status: str
    scene_type: str
    country_hints: tuple[dict[str, Any], ...]
    building_era: dict[str, Any] | None
    car_trim: dict[str, Any] | None
    screen_clues: tuple[dict[str, Any], ...]
    reflection_clues: tuple[dict[str, Any], ...]
    reflections: tuple[ReflectionFinding, ...]
    error: str = ""


def _jpeg_block_ratio(gray: np.ndarray) -> float:
    """Measure 8x8 JPEG block-boundary discontinuity relative to interior pixels."""
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return 1.0
    arr = gray.astype(np.float32)
    dx = np.abs(arr[:, 1:] - arr[:, :-1])
    dy = np.abs(arr[1:, :] - arr[:-1, :])
    cols = np.arange(dx.shape[1])
    rows = np.arange(dy.shape[0])
    b_x = float(dx[:, (cols % 8 == 7)].mean()) if np.any(cols % 8 == 7) else 0.0
    i_x = float(dx[:, (cols % 8 != 7)].mean()) if np.any(cols % 8 != 7) else 1.0
    b_y = float(dy[(rows % 8 == 7), :].mean()) if np.any(rows % 8 == 7) else 0.0
    i_y = float(dy[(rows % 8 != 7), :].mean()) if np.any(rows % 8 != 7) else 1.0
    return round(((b_x / max(i_x, 0.25)) + (b_y / max(i_y, 0.25))) * 0.5, 3)


def _dewarp_and_sharpen(roi_bgr: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Dewarp convex/glasses curvature and sharpen edges without inventing texture."""
    work = roi_bgr
    h, w = work.shape[:2]
    if min(h, w) < 160:
        scale = 2 if min(h, w) >= 80 else 3
        work = crops.upscale(work, factor=scale)
        h, w = work.shape[:2]
    if kind in ("glasses", "cornea", "convex") and h >= 24 and w >= 24:
        gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        r2 = gx * gx + gy * gy
        factor = 1.0 - 0.14 * r2
        map_x = ((gx * factor + 1.0) * 0.5 * (w - 1)).astype(np.float32)
        map_y = ((gy * factor + 1.0) * 0.5 * (h - 1)).astype(np.float32)
        work = cv2.remap(work, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    enhanced = crops.enhance(work, clip=2.0, gain=1.08, lift=4)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.1)
    return enhanced, cv2.addWeighted(enhanced, 1.45, blurred, -0.45, 0)


def _edge_stats(gray: np.ndarray) -> tuple[float, float]:
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 60, 150)
    edge_density = float(np.count_nonzero(edges)) / max(float(edges.size), 1.0)
    return round(lap_var, 2), round(edge_density, 4)


def assess_reflection_roi(
    roi_bgr: np.ndarray,
    kind: str,
    box: tuple[int, int, int, int],
    *,
    min_laplacian_var: float = MIN_LAPLACIAN_VAR,
    min_edge_density: float = MIN_EDGE_DENSITY,
    max_block_ratio: float = MAX_BLOCK_RATIO,
    save_dir: Path | None = None,
    idx: int = 0,
) -> tuple[ReflectionFinding, np.ndarray | None]:
    """Dewarp/sharpen one reflective crop or ABSTAIN when compression kills detail."""
    h, w = roi_bgr.shape[:2]
    if min(h, w) < MIN_ROI_PX:
        return ReflectionFinding(kind, box, "ABSTAIN", "roi_too_small", 0.0, 0.0, 0.0, 1.0), None
    gray_before = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    var_before, dens_before = _edge_stats(gray_before)
    block_ratio = _jpeg_block_ratio(gray_before)
    if block_ratio > max_block_ratio:
        return (
            ReflectionFinding(kind, box, "ABSTAIN", "jpeg_blocking_corrupted", var_before, var_before, dens_before, block_ratio),
            None,
        )
    if var_before < min_laplacian_var * 0.45 or dens_before < min_edge_density * 0.4:
        return (
            ReflectionFinding(kind, box, "ABSTAIN", "compression_or_motion_blur", var_before, var_before, dens_before, block_ratio),
            None,
        )
    pre_sharp, sharpened = _dewarp_and_sharpen(roi_bgr, kind)
    var_pre, _ = _edge_stats(cv2.cvtColor(pre_sharp, cv2.COLOR_BGR2GRAY))
    gray_after = cv2.cvtColor(sharpened, cv2.COLOR_BGR2GRAY)
    var_after, dens_after = _edge_stats(gray_after)
    if var_after < min_laplacian_var or dens_after < min_edge_density or var_after < var_pre * 1.15:
        return (
            ReflectionFinding(kind, box, "ABSTAIN", "edge_failed_to_sharpen_cleanly", var_before, var_after, dens_after, block_ratio),
            None,
        )
    crop_path = enhanced_path = ""
    if save_dir is not None:
        raw_out = save_dir / f"reflect_{idx}_{kind}_raw.png"
        sharp_out = save_dir / f"reflect_{idx}_{kind}_sharp.png"
        crops.save_png(raw_out, roi_bgr)
        crops.save_png(sharp_out, sharpened)
        crop_path, enhanced_path = str(raw_out), str(sharp_out)
    return (
        ReflectionFinding(kind, box, "SHARP", "sharpened_cleanly", var_before, var_after, dens_after, block_ratio, crop_path, enhanced_path),
        sharpened,
    )


def detect_reflective_rois(img_bgr: np.ndarray, max_rois: int = 4) -> list[tuple[str, crops.BBox]]:
    """Find candidate rectangular mirror/window/screen quads and glossy highlights."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_min, area_max = max(600.0, h * w * 0.015), h * w * 0.65
    found: list[tuple[float, str, crops.BBox]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = float(cw * ch)
        if not area_min <= area <= area_max or min(cw, ch) < MIN_ROI_PX:
            continue
        approx = cv2.approxPolyDP(cnt, 0.04 * cv2.arcLength(cnt, True), True)
        if len(approx) != 4:
            continue
        mean_luma = float(gray[y : y + ch, x : x + cw].mean())
        kind = "screen" if mean_luma > 155.0 else "window"
        found.append((area, kind, crops.BBox(x, y, x + cw, y + ch).clamped(w, h)))
    found.sort(key=lambda item: item[0], reverse=True)
    return [(k, b) for _, k, b in found[:max_rois]]


def _clean_evidence_list(raw: object, required_key: str) -> tuple[dict[str, Any], ...]:
    if not isinstance(raw, list):
        return ()
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        ev = str(item.get("evidence") or "").strip()
        val = str(item.get(required_key) or "").strip()
        if not ev or not val:
            continue
        row = dict(item)
        row["evidence"] = ev
        out.append(row)
    return tuple(out)


def _clean_evidence_obj(raw: object, primary_key: str) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    ev = str(raw.get("evidence") or "").strip()
    val = str(raw.get(primary_key) or "").strip()
    if not ev or not val:
        return None
    return {str(k): v for k, v in raw.items() if v is not None}


def _is_appearance_only_hint(row: Mapping[str, Any]) -> bool:
    clue = str(row.get("clue") or "").lower()
    blob = f"{clue} {row.get('evidence', '')}".lower()
    if not any(tok in blob for tok in _APPEARANCE_HINT_TOKENS):
        return False
    return not any(tok in clue for tok in _HARD_INFRA_CLUE_TOKENS)


def parse_indoor_payload(raw: Mapping[str, Any], reflections: Sequence[ReflectionFinding]) -> IndoorReport:
    """Parse untrusted VLM JSON strictly at boundary, enforcing non-empty evidence."""
    scene = str(raw.get("scene_type") or "unknown").strip().lower()
    if scene not in VALID_SCENES:
        scene = "unknown"
    country_hints = tuple(
        row for row in _clean_evidence_list(raw.get("country_hints"), "clue")
        if not _is_appearance_only_hint(row)
    )
    building_era = _clean_evidence_obj(raw.get("building_era"), "era")
    car_trim = _clean_evidence_obj(raw.get("car_trim"), "make")
    screen_clues = _clean_evidence_list(raw.get("screen_clues"), "text_or_ui")
    reflection_clues = _clean_evidence_list(raw.get("reflection_clues"), "visible_detail")
    return IndoorReport(
        status="ok", scene_type=scene, country_hints=country_hints, building_era=building_era,
        car_trim=car_trim, screen_clues=screen_clues, reflection_clues=reflection_clues,
        reflections=tuple(reflections),
    )


def _resolve_llm_roles() -> Path | None:
    if TOOLS_LLM_ROLES is not None:
        return Path(TOOLS_LLM_ROLES)
    env_script = os.environ.get("GEO_RAILS_LLM_ROLES_SCRIPT")
    if env_script:
        return Path(env_script).expanduser()
    tools_dir = os.environ.get("GEO_RAILS_TOOLS_DIR")
    if tools_dir:
        return Path(tools_dir).expanduser() / "llm_roles.py"
    return None


def _default_vision_call(image_paths: Sequence[Path]) -> dict[str, Any]:
    llm_roles = _resolve_llm_roles()
    if llm_roles is None or not llm_roles.is_file():
        return {}
    cmd = [sys.executable, str(llm_roles), "call", "--role", "vision", "--json", "--prompt", INDOOR_PROMPT]
    for p in list(image_paths)[:4]:
        cmd.extend(["--image", str(p)])
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=VISION_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"indoor vision timed out after {VISION_TIMEOUT_S}s") from exc
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[-200:] or f"llm_roles failed ({proc.returncode})")
    parsed = json.loads(proc.stdout)
    return parsed if isinstance(parsed, dict) else {}


def analyze_indoor(
    image_path: str | Path,
    *,
    rois: Sequence[tuple[str, tuple[int, int, int, int]]] | None = None,
    out_dir: str | Path | None = None,
    vision_fn: Callable[[Sequence[Path]], Mapping[str, Any]] | None = None,
    allow_vision: bool = True,
) -> dict[str, Any]:
    """Run reflection sharpness gate + indoor architectural/car/screen extraction."""
    src = Path(image_path)
    img = crops.load_image(src)
    h, w = img.shape[:2]
    chosen_rois = (
        [(str(k), crops.BBox(*b).clamped(w, h)) for k, b in rois]
        if rois is not None
        else detect_reflective_rois(img)
    )
    save_dir = Path(out_dir) if out_dir is not None else None
    findings: list[ReflectionFinding] = []
    sharp_paths: list[Path] = []
    for idx, (kind, bbox) in enumerate(chosen_rois):
        finding, sharp_img = assess_reflection_roi(
            crops.crop(img, bbox), kind, (bbox.x0, bbox.y0, bbox.x1, bbox.y1),
            save_dir=save_dir, idx=idx,
        )
        findings.append(finding)
        if finding.status == "SHARP" and sharp_img is not None and finding.enhanced_path:
            sharp_paths.append(Path(finding.enhanced_path))
    raw_clues: Mapping[str, Any] = {}
    err = ""
    if allow_vision:
        fn = vision_fn or _default_vision_call
        try:
            raw_clues = fn([src, *sharp_paths[:3]])
        except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
            err = f"{type(exc).__name__}: {exc}"
    report = parse_indoor_payload(raw_clues, findings)
    out = asdict(report)
    if err:
        out["error"] = err
    return out
