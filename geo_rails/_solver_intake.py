"""Intake stage for the unified solver: video/audio probe, YOLO mask, OCR pins."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import _match_mask, ocr_anchor, profile_audio, video
from ._solver_support import _warn
from .state import default_models_dir

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
YOLO_ONNX = default_models_dir() / "yolo11n.onnx"


def _person_mask(image: Path, root: Path) -> tuple[Path, float | None]:
    import onnxruntime as ort

    from . import crops
    if not YOLO_ONNX.is_file():
        raise FileNotFoundError(f"YOLO model missing: {YOLO_ONNX}")
    frame = crops.load_image(image)
    session = ort.InferenceSession(str(YOLO_ONNX), providers=["CPUExecutionProvider"])
    box = crops.detect_person(session, frame)
    height, width = frame.shape[:2]
    share = float(box.width) * float(box.height) / float(width * height)
    if share <= 0.15:
        return image, None
    target = root / "intake_masked.png"
    crops.save_png(target, crops.mask_person(frame, box))
    return target, round(share, 4)


def _first_frame(clip: Any) -> Path | None:
    """Best-frame path from a video probe payload, if it carries one."""
    frames = clip.get("frames") if isinstance(clip, dict) else None
    if not isinstance(frames, list) or not frames or not isinstance(frames[0], dict):
        return None
    outputs = frames[0].get("outputs")
    frame = outputs.get("frame") if isinstance(outputs, dict) else None
    return Path(frame) if isinstance(frame, str) and frame else None


def _intake(media: Path, root: Path, *, run_ocr: bool, auto_mask: bool,
            warnings: list[dict[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {"media": str(media), "image": str(media), "raw_image": str(media),
                           "prior_crops": [], "is_video": False, "video": None, "audio": None,
                           "ocr": None, "pins": []}
    image, is_video = media, media.suffix.lower() in VIDEO_SUFFIXES
    if is_video:
        out["is_video"] = True
        try:
            out["video"] = clip = video.extract_best_frames(media, root / "video")
            frame = _first_frame(clip)
            if frame is not None:
                image = frame
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "video", exc)
        try:
            out["audio"] = profile_audio.analyse_clip(media)
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "audio", exc)
    out["raw_image"] = str(image)
    if auto_mask:
        try:
            out["prior_crops"] = [
                str(p) for p in _match_mask.extract_pure_crops(image, root, auto_mask=True)
            ]
            image, out["person_mask_area"] = _person_mask(image, root)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "person_mask", exc)
    if run_ocr:
        try:
            out["ocr"] = ocr = ocr_anchor.extract_and_resolve(image)
            pins = ocr.get("pins")
            out["pins"] = list(pins) if isinstance(pins, list) else []
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "ocr", exc)
    out["image"] = str(image)
    return out
