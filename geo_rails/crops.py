"""Crop/enhance the Mariah frame: person-free left/right panels + person-masked frame."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

INPUT_SIZE = 640


@dataclass(frozen=True)
class BBox:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def clamped(self, w: int, h: int) -> BBox:
        return BBox(max(0, self.x0), max(0, self.y0), min(w, self.x1), min(h, self.y1))


class DetectionError(RuntimeError):
    """The detector returned no usable person box."""


def load_image(path: str | os.PathLike[str]) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img


def letterbox(
    img: np.ndarray, size: int = INPUT_SIZE
) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def _postprocess(
    raw: np.ndarray, scale: float, pad_x: int, pad_y: int, w: int, h: int, conf: float
) -> BBox | None:
    pred = np.squeeze(raw)
    if pred.ndim != 2:
        raise DetectionError(f"unexpected YOLO output shape {raw.shape}")
    if pred.shape[0] < pred.shape[1]:  # (84, 8400) -> (8400, 84)
        pred = pred.T
    if pred.shape[1] < 5:
        raise DetectionError(f"YOLO rows have {pred.shape[1]} cols")
    classes = pred[:, 4:].argmax(axis=1)
    scores = pred[:, 4:].max(axis=1)
    keep = (classes == 0) & (scores >= conf)
    if not np.any(keep):
        return None
    boxes = pred[keep, :4]
    scores = scores[keep]
    cx, cy, bw, bh = boxes.T
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    idx = cv2.dnn.NMSBoxes(
        [tuple(map(float, b[:4])) for b in xyxy], scores.tolist(), conf, 0.45
    )
    if len(idx) == 0:
        return None
    i = int(np.ravel(idx)[0])
    x0, y0, x1, y1 = xyxy[i]
    return BBox(
        round((x0 - pad_x) / scale),
        round((y0 - pad_y) / scale),
        round((x1 - pad_x) / scale),
        round((y1 - pad_y) / scale),
    ).clamped(w, h)


def detect_person(
    session: ort.InferenceSession, img: np.ndarray, conf: float = 0.25
) -> BBox:
    h, w = img.shape[:2]
    padded, scale, pad_x, pad_y = letterbox(img)
    blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.expand_dims(blob.transpose(2, 0, 1), 0)
    raw = session.run(None, {session.get_inputs()[0].name: blob})[0]
    box = _postprocess(np.asarray(raw), scale, pad_x, pad_y, w, h, conf)
    if box is None or box.width < 8 or box.height < 8:
        raise DetectionError("no person detected")
    return box


def bbox_from_frac(frac: tuple[float, float, float, float], w: int, h: int) -> BBox:
    x0, y0, x1, y1 = frac
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"person fractions must be ordered 0..1: {frac}")
    return BBox(round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))


def person_confidence(session: ort.InferenceSession, img: np.ndarray) -> float:
    padded, _, _, _ = letterbox(img)
    blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    raw = session.run(
        None, {session.get_inputs()[0].name: np.expand_dims(blob.transpose(2, 0, 1), 0)}
    )[0]
    pred = np.squeeze(np.asarray(raw))
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T
    classes = pred[:, 4:].argmax(axis=1)
    scores = pred[:, 4:].max(axis=1)
    person_scores = scores[classes == 0]
    return float(person_scores.max()) if person_scores.size else 0.0


def available_background_panels(
    box: BBox, w: int, h: int, margin: int = 8, min_side: int = 40
) -> dict[str, BBox]:
    """Return all usable person-free panels around ``box`` (left/right/top/bottom)."""
    raw = {
        "left": BBox(0, 0, max(0, box.x0 - margin), h).clamped(w, h),
        "right": BBox(min(w, box.x1 + margin), 0, w, h).clamped(w, h),
        "top": BBox(0, 0, w, max(0, box.y0 - margin)).clamped(w, h),
        "bottom": BBox(0, min(h, box.y1 + margin), w, h).clamped(w, h),
    }
    usable = {
        side: rect
        for side, rect in raw.items()
        if rect.width >= min_side and rect.height >= min_side
    }
    if not usable:
        raise ValueError(
            "person leaves no usable background panels: "
            + "/".join(f"{k}={r.width}x{r.height}" for k, r in raw.items())
        )
    return usable


def _trim_inward(side: str, rect: BBox, frac: float = 0.15) -> BBox:
    """Trim the edge adjacent to the person inward so leaked pixels drop out."""
    if side == "left":
        return BBox(rect.x0, rect.y0, rect.x1 - max(4, round(rect.width * frac)), rect.y1)
    if side == "right":
        return BBox(rect.x0 + max(4, round(rect.width * frac)), rect.y0, rect.x1, rect.y1)
    if side == "top":
        return BBox(rect.x0, rect.y0, rect.x1, rect.y1 - max(4, round(rect.height * frac)))
    return BBox(rect.x0, rect.y0 + max(4, round(rect.height * frac)), rect.x1, rect.y1)


def _verify_person_free_panel(
    session: ort.InferenceSession,
    img: np.ndarray,
    side: str,
    rect: BBox,
    conf_floor: float,
    min_side: int = 40,
) -> tuple[BBox, float] | None:
    """Ensure a background panel contains no person; trim inward up to 3x if needed."""
    cur = rect
    for _ in range(4):
        if cur.width < min_side or cur.height < min_side:
            return None
        conf = person_confidence(session, crop(img, cur))
        if conf < conf_floor:
            return cur, conf
        cur = _trim_inward(side, cur)
    return None


def background_regions(box: BBox, w: int, h: int, margin: int = 8) -> tuple[BBox, BBox]:
    left = BBox(0, 0, max(0, box.x0 - margin), h)
    right = BBox(min(w, box.x1 + margin), 0, w, h)
    if left.width < 40 or right.width < 40:
        raise ValueError(
            f"person leaves no usable side panels: {left.width}/{right.width}px"
        )
    return left, right


def pure_background_boxes(box: BBox, w: int, h: int, margin: int = 8) -> list[BBox]:
    """Return usable person-free background strips sorted largest-area first."""
    candidates = (
        BBox(0, 0, max(0, box.x0 - margin), h).clamped(w, h),
        BBox(min(w, box.x1 + margin), 0, w, h).clamped(w, h),
        BBox(0, 0, w, max(0, box.y0 - margin)).clamped(w, h),
        BBox(0, min(h, box.y1 + margin), w, h).clamped(w, h),
    )
    min_area = 0.06 * float(w * h)
    usable = [
        strip for strip in candidates
        if strip.width >= 64 and strip.height >= 64
        and (strip.width * strip.height) >= min_area
    ]
    usable.sort(key=lambda strip: strip.width * strip.height, reverse=True)
    return usable[:2]


def crop(img: np.ndarray, box: BBox) -> np.ndarray:
    return img[box.y0 : box.y1, box.x0 : box.x1].copy()


def enhance(
    img: np.ndarray, clip: float = 2.0, gain: float = 1.15, lift: int = 10
) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l_ch)
    l_ch = cv2.convertScaleAbs(l_ch, alpha=gain, beta=lift)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def upscale(img: np.ndarray, factor: int = 2) -> np.ndarray:
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_LANCZOS4)


def mask_person(img: np.ndarray, box: BBox, pad: int = 12) -> np.ndarray:
    h, w = img.shape[:2]
    grown = BBox(box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad).clamped(w, h)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[grown.y0 : grown.y1, grown.x0 : grown.x1] = 255
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    return cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)


def save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".png", dir=path.parent)
    os.close(fd)
    try:
        if not cv2.imwrite(tmp, img):
            raise OSError(f"cv2.imwrite failed for {tmp}")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def render(
    src: str | os.PathLike[str],
    outdir: Path,
    onnx: Path,
    person_frac: tuple[float, float, float, float] | None = None,
    conf_floor: float = 0.25,
) -> dict[str, object]:
    img = load_image(src)
    h, w = img.shape[:2]
    session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    box = (
        bbox_from_frac(person_frac, w, h)
        if person_frac
        else detect_person(session, img)
    )
    candidates = available_background_panels(box, w, h)
    clean_panels: dict[str, tuple[BBox, float]] = {}
    for side, rect in candidates.items():
        verified = _verify_person_free_panel(session, img, side, rect, conf_floor)
        if verified is not None:
            clean_panels[side] = verified
    if not clean_panels:
        raise DetectionError(
            f"all background panels contain a person above conf_floor={conf_floor:.2f}"
        )
    panel_conf = max(conf for _, conf in clean_panels.values())
    best_side = max(
        clean_panels,
        key=lambda s: clean_panels[s][0].width * clean_panels[s][0].height,
    )
    masked = mask_person(img, box)
    paths: dict[str, Path] = {}
    for side, (rect, _) in clean_panels.items():
        p = outdir / f"mariah_bg_{side}.png"
        save_png(p, upscale(enhance(crop(img, rect))))
        paths[side] = p
    paths["masked"] = outdir / "mariah_masked.png"
    save_png(paths["masked"], upscale(enhance(masked)))
    paths["best"] = paths[best_side]
    out: dict[str, object] = {
        "source_shape": [h, w],
        "panel_person_conf": round(panel_conf, 3),
        "best_panel": best_side,
        "mask_method": "telea_inpaint",
        "person_bbox": [box.x0, box.y0, box.x1, box.y1],
        "person_frac": [
            round(box.x0 / w, 3),
            round(box.y0 / h, 3),
            round(box.x1 / w, 3),
            round(box.y1 / h, 3),
        ],
        "panels": {
            side: [r.x0, r.y0, r.x1, r.y1] for side, (r, _) in clean_panels.items()
        },
        "outputs": {k: str(v) for k, v in paths.items()},
        "sizes": {k: list(cv2.imread(str(v)).shape) for k, v in paths.items()},
    }
    if "left" in clean_panels:
        r = clean_panels["left"][0]
        out["left_crop"] = [r.x0, r.y0, r.x1, r.y1]
    if "right" in clean_panels:
        r = clean_panels["right"][0]
        out["right_crop"] = [r.x0, r.y0, r.x1, r.y1]
    return out


if __name__ == "__main__":
    import json
    import sys

    from .state import default_models_dir, default_work_dir

    src = sys.argv[1]
    outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else default_work_dir()
    onnx = (
        Path(sys.argv[3])
        if len(sys.argv) > 3
        else default_models_dir() / "yolo11n.onnx"
    )
    frac = (
        tuple(float(v) for v in sys.argv[4].split(",")) if len(sys.argv) > 4 else None
    )
    print(json.dumps(render(src, outdir, onnx, frac), indent=2))
