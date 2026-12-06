"""Indoor and off-camera scene cues: reflection dewarping, mains flicker, and fixture priors."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from ._detective_tools_base import (
    ToolContext,
    ToolResult,
    _text,
    next_id,
    normalize_crop_box,
    resolve_image,
)

ACTIONS = frozenset({"scene_dewarp", "flicker_probe", "indoor_prior"})

# Real-world indoor/fixture standards mapped to ISO-3166 alpha-2 country sets.
INDOOR_CUE_COUNTRIES: dict[str, dict[str, frozenset[str]]] = {
    "socket": {
        "type_g": frozenset({"GB", "IE", "HK", "SG", "AE", "MY", "MT", "CY", "QA"}),
        "type_a_b": frozenset({"US", "CA", "MX", "JP", "TW", "PH", "CO", "PE"}),
        "type_c_e_f": frozenset({"DE", "FR", "ES", "NL", "BE", "PL", "SE", "NO", "KR", "RU"}),
        "type_i": frozenset({"AU", "NZ", "CN", "AR"}),
        "type_j": frozenset({"CH", "LI"}),
        "type_l": frozenset({"IT", "CL"}),
        "type_d_m": frozenset({"IN", "ZA", "PK", "LK"}),
    },
    "mains_hz": {
        "50": frozenset({
            "GB", "IE", "DE", "FR", "ES", "IT", "NL", "BE", "PL", "SE", "NO", "CH",
            "AU", "NZ", "CN", "IN", "ZA", "SG", "HK", "MY", "AE", "MT", "CY", "RU", "AR",
        }),
        "60": frozenset({"US", "CA", "MX", "BR", "KR", "TW", "PH", "CO", "PE", "SA", "JP"}),
    },
    "cockpit_drive": {
        "rhd": frozenset({"GB", "IE", "JP", "AU", "NZ", "ZA", "IN", "SG", "HK", "MY", "MT", "CY"}),
        "lhd": frozenset({
            "US", "CA", "MX", "DE", "FR", "ES", "IT", "NL", "BE", "PL", "SE", "NO",
            "CH", "CN", "KR", "RU", "BR", "AE", "AR",
        }),
    },
    "radiator": {
        "uk_trv_panel": frozenset({"GB", "IE"}),
        "eu_cast_ribbed": frozenset({"DE", "FR", "PL", "IT", "RU", "NL", "BE", "CH"}),
        "us_baseboard_vent": frozenset({"US", "CA"}),
    },
    "light_switch": {
        "uk_rocker_down_on": frozenset({"GB", "IE", "AU", "NZ", "HK", "SG", "MY"}),
        "us_toggle_up_on": frozenset({"US", "CA", "MX"}),
        "eu_square_frame": frozenset({"DE", "FR", "NL", "ES", "PL", "IT", "SE", "NO", "CH"}),
    },
}


@dataclass(frozen=True)
class DewarpResult:
    """Output of cropping, mirror-flipping, and enhancing a reflective surface."""

    image_path: str
    width: int
    height: int
    mirrored: bool
    mean_luma: float


@dataclass(frozen=True)
class FlickerEstimate:
    """Result of FFT beat-frequency analysis for 50 Hz vs 60 Hz mains lighting."""

    mains_hz: int | None
    confidence: float
    beat_hz: float
    snr: float
    regions: tuple[str, ...]


@dataclass(frozen=True)
class IndoorPriorResult:
    """Ranked country likelihoods and conflict notes from indoor fixture cues."""

    top_countries: tuple[str, ...]
    scores: dict[str, float]
    conflicts: tuple[str, ...]
    matched_cues: dict[str, str]


def dewarp_reflection(
    image_path: Path,
    box: tuple[float, float, float, float],
    out_path: Path,
    *,
    mirror_flip: bool = True,
    enhance_contrast: bool = True,
) -> DewarpResult:
    """Crop glass/mirror/cornea reflection, optionally mirror-flip and enhance for OCR."""
    with Image.open(image_path) as opened:
        img = ImageOps.exif_transpose(opened).convert("RGB")
    width, height = img.size
    x1, y1, x2, y2 = normalize_crop_box(box, width, height)
    px = (int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height))
    if px[2] <= px[0] or px[3] <= px[1]:
        raise ValueError(f"Empty reflection crop box: {box}")

    crop = img.crop(px)
    scale = min(4.0, max(1.0, 800.0 / max(crop.width, crop.height)))
    crop = crop.resize(
        (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
        Image.Resampling.LANCZOS,
    )
    if mirror_flip:
        crop = ImageOps.mirror(crop)
    if enhance_contrast:
        crop = ImageOps.autocontrast(crop, cutoff=1)
        crop = crop.filter(ImageFilter.UnsharpMask(radius=1.5, percent=140, threshold=2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_path, format="PNG")
    luma = float(np.asarray(crop.convert("L"), dtype=np.float32).mean())
    return DewarpResult(
        image_path=str(out_path),
        width=crop.width,
        height=crop.height,
        mirrored=mirror_flip,
        mean_luma=round(luma, 2),
    )


def _aliased_hz(target_hz: float, fps: float) -> float:
    rem = abs(target_hz % fps)
    return min(rem, abs(fps - rem))


def estimate_temporal_flicker(
    frame_luma: Sequence[float],
    *,
    fps: float,
    min_frames: int = 24,
) -> FlickerEstimate:
    """Estimate 50 Hz (100 Hz light) vs 60 Hz (120 Hz light) mains flicker via FFT."""
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be finite and positive")
    arr = np.asarray(frame_luma, dtype=np.float64)
    if arr.ndim != 1 or arr.size < min_frames or not np.all(np.isfinite(arr)):
        return FlickerEstimate(None, 0.0, 0.0, 0.0, ())

    centered = arr - float(arr.mean())
    if float(np.std(centered)) < 1e-3:
        return FlickerEstimate(None, 0.0, 0.0, 0.0, ())

    windowed = centered * np.hanning(arr.size)
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(arr.size, d=1.0 / fps)
    if spectrum.size < 3:
        return FlickerEstimate(None, 0.0, 0.0, 0.0, ())

    spectrum[0] = 0.0  # exclude DC
    peak_idx = int(np.argmax(spectrum))
    peak_val = float(spectrum[peak_idx])
    median_bg = float(np.median(spectrum[1:])) + 1e-9
    snr = peak_val / median_bg
    beat_hz = float(freqs[peak_idx])
    if not math.isfinite(snr) or snr < 3.5 or beat_hz <= 0.25:
        return FlickerEstimate(None, 0.0, round(beat_hz, 3), 0.0, ())

    alias_50 = _aliased_hz(100.0, fps)
    alias_60 = _aliased_hz(120.0, fps)
    bin_tol = max(0.6, 1.5 * (fps / arr.size))
    dist_50 = abs(beat_hz - alias_50) if alias_50 > 0.25 else math.inf
    dist_60 = abs(beat_hz - alias_60) if alias_60 > 0.25 else math.inf

    mains: int | None = None
    if dist_50 <= bin_tol and dist_50 < dist_60:
        mains = 50
    elif dist_60 <= bin_tol and dist_60 < dist_50:
        mains = 60
    if mains is None:
        return FlickerEstimate(None, 0.0, round(beat_hz, 3), round(snr, 2), ())

    conf = min(0.98, round(1.0 - math.exp(-snr / 8.0), 3))
    regions = ("UK/EU/AU/IN/CN/SG" if mains == 50 else "US/CA/KR/BR/MX/TW",)
    return FlickerEstimate(mains, conf, round(beat_hz, 3), round(snr, 2), regions)


def indoor_prior_countries(cues: Mapping[str, str]) -> IndoorPriorResult:
    """Intersect and score country candidates from observed indoor fixture cues."""
    matched: dict[str, str] = {}
    for key, raw_val in cues.items():
        norm_key = key.strip().lower()
        table = INDOOR_CUE_COUNTRIES.get(norm_key)
        if not table:
            continue
        val = str(raw_val).strip().lower()
        if val in table:
            matched[norm_key] = val

    sets = [(f"{k}={v}", INDOOR_CUE_COUNTRIES[k][v]) for k, v in matched.items()]
    if not sets:
        return IndoorPriorResult((), {}, (), {})

    all_countries: set[str] = set().union(*(s for _, s in sets))
    scores: dict[str, float] = {}
    for code in all_countries:
        hits = sum(1 for _, s in sets if code in s)
        scores[code] = round(hits / len(sets), 3)

    intersection = set(sets[0][1])
    conflicts: list[str] = []
    for label, s in sets[1:]:
        nxt = intersection & s
        if not nxt:
            conflicts.append(f"conflict_with:{label}")
        else:
            intersection = nxt

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top = tuple(code for code, sc in ranked if sc == ranked[0][1])[:12]
    return IndoorPriorResult(top, dict(ranked[:12]), tuple(conflicts), matched)


def run(action: str, raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    """Detective tool dispatcher entry for scene-rails indoor/off-camera actions."""
    if action == "indoor_prior":
        raw_cues = raw.get("cues")
        if not isinstance(raw_cues, dict):
            raise ValueError("cues must be an object mapping cue_name -> value")
        res = indoor_prior_countries({str(k): str(v) for k, v in raw_cues.items()})
        return ToolResult(
            action,
            True,
            {
                "top_countries": list(res.top_countries),
                "scores": res.scores,
                "conflicts": list(res.conflicts),
                "matched_cues": res.matched_cues,
            },
        )

    if action == "flicker_probe":
        luma = raw.get("frame_luma")
        fps = float(raw.get("fps", 30.0))
        if not isinstance(luma, list):
            raise ValueError("frame_luma must be a list of numbers")
        est = estimate_temporal_flicker([float(x) for x in luma], fps=fps)
        return ToolResult(
            action,
            True,
            {
                "mains_hz": est.mains_hz,
                "confidence": est.confidence,
                "beat_hz": est.beat_hz,
                "snr": est.snr,
                "regions": list(est.regions),
            },
        )

    if action == "scene_dewarp":
        box = raw.get("box")
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("box must be [x1,y1,x2,y2]")
        source = resolve_image(_text(raw, "image", "query"), ctx)
        label = re.sub(r"[^a-z0-9]+", "_", _text(raw, "label", "reflection").lower()).strip("_") or "ref"
        crops_dir = ctx.out_dir / "crops"
        seq = 1
        dest = crops_dir / f"dewarp_{label}_{next_id(ctx.board, 'd')}.png"
        while dest.exists():
            seq += 1
            dest = crops_dir / f"dewarp_{label}_d{seq:02d}.png"
        mirror_flip = bool(raw.get("mirror_flip", True))
        out = dewarp_reflection(
            source,
            (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            dest,
            mirror_flip=mirror_flip,
        )
        return ToolResult(
            action,
            True,
            {
                "image": out.image_path,
                "width": out.width,
                "height": out.height,
                "mirrored": out.mirrored,
                "mean_luma": out.mean_luma,
            },
            artifacts=(out.image_path,),
        )

    return ToolResult(action, False, {}, error=f"unknown scene action: {action!r}")
