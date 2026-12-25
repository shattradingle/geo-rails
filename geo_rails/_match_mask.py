"""Clean architectural match queries by removing foreground people/captions.

Person jackets and story text dominate keypoints on social photos, so RANSAC
gets flooded with garbage.  Masking is deliberately conservative: a scene that
is mostly building must never lose most of its frame.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .state import default_models_dir

MAX_MASK_FRACTION = 0.75
PERSON_MIN_FRACTION = 0.15
PERSON_MAX_FRACTION = 0.70
YOLO_ONNX = default_models_dir() / "yolo11n.onnx"
NEUTRAL_GRAY = (128, 128, 128)


@dataclass(frozen=True)
class MaskBox:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)


def _clamped_box(box: MaskBox, width: int, height: int) -> MaskBox:
    x0 = min(max(box.x0, 0), width)
    y0 = min(max(box.y0, 0), height)
    x1 = min(max(box.x1, 0), width)
    y1 = min(max(box.y1, 0), height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"empty mask box: {box}")
    return MaskBox(x0, y0, x1, y1)


def _budget_boxes(boxes: list[MaskBox], pixels: int) -> list[MaskBox]:
    """Keep detections in priority order until the 75% safety budget is spent."""
    chosen: list[MaskBox] = []
    used = 0
    for box in boxes:
        area = box.area
        if area <= 0 or area > pixels * MAX_MASK_FRACTION:
            continue
        if used + area > pixels * MAX_MASK_FRACTION:
            continue
        chosen.append(box)
        used += area
    return chosen


def _caption_boxes(image: np.ndarray) -> list[MaskBox]:
    """Find wide, bright/dark, high-edge horizontal strips used by IG/TikTok."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    left, right = int(width * 0.10), int(width * 0.90)
    density = (edges[:, left:right] > 0).mean(axis=1)
    luminance = gray[:, left:right].mean(axis=1)
    text_rows = (density > 0.06) & ((luminance > 155) | (luminance < 65))
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for y, is_text in enumerate(text_rows):
        if is_text and start is None:
            start = y
        elif not is_text and start is not None:
            runs.append((start, y))
            start = None
    if start is not None:
        runs.append((start, height))
    boxes = []
    for y0, y1 in runs:
        span = y1 - y0
        if span < max(6, int(height * 0.02)) or span > int(height * 0.30):
            continue
        boxes.append(_clamped_box(MaskBox(left, y0, right, y1), width, height))
    return boxes


def _yolo_person(image: np.ndarray) -> MaskBox | None:
    if not YOLO_ONNX.is_file():
        return None
    try:
        import onnxruntime as ort

        from . import crops

        session = ort.InferenceSession(
            str(YOLO_ONNX), providers=["CPUExecutionProvider"]
        )
        box = crops.detect_person(session, image)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None
    return MaskBox(box.x0, box.y0, box.x1, box.y1)


def _hog_person(image: np.ndarray) -> MaskBox | None:
    if not hasattr(cv2, "HOGDescriptor"):
        # OpenCV 5 dropped the bundled HOG detector; YOLO stays the primary path.
        return None
    height, width = image.shape[:2]
    scale = min(1.0, 480.0 / max(width, height))
    small = cv2.resize(image, (int(width * scale), int(height * scale)))
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    found, _weights = hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8))
    if len(found) == 0:
        return None
    x, y, w, h = max(found, key=lambda rect: int(rect[2]) * int(rect[3]))
    return MaskBox(
        round(x / scale), round(y / scale),
        round((x + w) / scale), round((y + h) / scale),
    )


def _person_box(image: np.ndarray) -> MaskBox | None:
    height, width = image.shape[:2]
    box = _yolo_person(image) or _hog_person(image)
    if box is None:
        return None
    box = _clamped_box(box, width, height)
    share = box.area / float(width * height)
    if not PERSON_MIN_FRACTION <= share <= PERSON_MAX_FRACTION:
        return None
    return box


def _paint(image: np.ndarray, boxes: list[MaskBox]) -> np.ndarray:
    masked = image.copy()
    for box in boxes:
        masked[box.y0 : box.y1, box.x0 : box.x1] = NEUTRAL_GRAY
    return masked


def _atomic_png(image: np.ndarray, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=".png", dir=dest.parent)
    os.close(fd)
    try:
        if not cv2.imwrite(tmp, image):
            raise RuntimeError(f"could not encode masked query: {dest}")
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return dest


def _foreground_boxes(
    image_path: str | Path, auto_mask: bool,
) -> tuple[Path, np.ndarray, MaskBox | None, list[MaskBox]] | None:
    src = Path(image_path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"query image missing: {src}")
    if not auto_mask:
        return None
    image = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode query image: {src}")
    height, width = image.shape[:2]
    boxes: list[MaskBox] = []
    person = _person_box(image)
    if person is not None:
        boxes.append(person)
    boxes.extend(_caption_boxes(image))
    chosen = _budget_boxes(boxes, width * height)
    return src, image, person, chosen


def prepare_match_query(
    image_path: str | Path, out_dir: str | Path, auto_mask: bool = True
) -> Path:
    """Return a masked copy when a person/caption is obvious, else the original.

    A clean outdoor scene pays one cheap grayscale/edge pass and gets no file
    write, so the fast path stays effectively free.
    """
    detected = _foreground_boxes(image_path, auto_mask)
    if detected is None:
        return Path(image_path).expanduser()
    src, image, _person, chosen = detected
    if not chosen:
        return src
    return _atomic_png(_paint(image, chosen), Path(out_dir) / "masked_query.png")


def _strip_clear(strip: MaskBox, boxes: list[MaskBox]) -> bool:
    return not any(strip.x0 < b.x1 and strip.x1 > b.x0 and strip.y0 < b.y1 and strip.y1 > b.y0
                   for b in boxes)


def extract_pure_crops(
    image_path: str | Path, out_dir: str | Path, auto_mask: bool = True,
) -> list[Path]:
    """Save up to 2 unmasked rectangular subcrops free of people and foreground stickers."""
    detected = _foreground_boxes(image_path, auto_mask)
    if detected is None:
        return []
    _src, image, person, chosen = detected
    return _pure_crops_from(image, Path(out_dir), person, chosen)


def person_box_for(image_path: str | Path) -> tuple[int, int, int, int] | None:
    """Return foreground person bbox (x0, y0, x1, y1) if a dominant person exists."""
    detected = _foreground_boxes(image_path, True)
    if detected is None or detected[2] is None:
        return None
    p = detected[2]
    return (p.x0, p.y0, p.x1, p.y1)


def _pure_crops_from(
    image: np.ndarray, out_dir: Path, person: MaskBox | None, chosen: list[MaskBox],
) -> list[Path]:
    if not chosen:
        return []
    height, width = image.shape[:2]
    margin = 6
    union = MaskBox(
        max(0, min(b.x0 for b in chosen) - margin),
        max(0, min(b.y0 for b in chosen) - margin),
        min(width, max(b.x1 for b in chosen) + margin),
        min(height, max(b.y1 for b in chosen) + margin),
    )
    strips = [
        MaskBox(0, 0, union.x0, height), MaskBox(union.x1, 0, width, height),
        MaskBox(0, 0, width, union.y0), MaskBox(0, union.y1, width, height),
    ]
    min_area = 0.06 * float(width * height)
    usable = [
        s for s in strips
        if (s.x1 - s.x0) >= 64 and (s.y1 - s.y0) >= 64
        and s.area >= min_area and _strip_clear(s, chosen)
    ]
    if not usable and len(chosen) > 1 and person is not None:
        p = person
        usable = [
            s for s in (
                MaskBox(0, 0, max(0, p.x0 - margin), height),
                MaskBox(min(width, p.x1 + margin), 0, width, height),
                MaskBox(0, 0, width, max(0, p.y0 - margin)),
            )
            if (s.x1 - s.x0) >= 64 and (s.y1 - s.y0) >= 64 and s.area >= min_area
        ]
    usable.sort(key=lambda s: s.area, reverse=True)
    saved: list[Path] = []
    for idx, strip in enumerate(usable[:2]):
        tile = image[strip.y0 : strip.y1, strip.x0 : strip.x1]
        saved.append(_atomic_png(tile, out_dir / f"pure_bg_{idx}.png"))
    return saved
