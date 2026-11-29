"""Turn a still or clip into the detective's query image + visual context."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
from PIL import Image

from . import video
from ._sheets import contact_sheet

VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"})
MAX_CANDIDATES = 8
KEYFRAMES = 4
MID_BAND = (0.25, 0.75)


@dataclass(frozen=True)
class MediaInfo:
    kind: str
    query_image: str
    width: int
    height: int
    frames: tuple[str, ...] = ()
    contact_sheet: str | None = None
    frames_seen: int = 1

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FrameChoice:
    path: Path
    score: float


def _dimensions(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            return image.size
    except OSError as exc:
        raise ValueError(f"not a readable image: {path}: {exc}") from exc


def _still(path: Path) -> MediaInfo:
    width, height = _dimensions(path)
    return MediaInfo("image", str(path), width, height)


def _evenly_spaced(paths: list[Path], limit: int = MAX_CANDIDATES) -> list[Path]:
    if len(paths) <= limit:
        return list(paths)
    picks = [round(index * (len(paths) - 1) / (limit - 1)) for index in range(limit)]
    return [paths[index] for index in dict.fromkeys(picks)]


def _frame_score(path: Path) -> FrameChoice:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise video.VideoError(f"cannot decode frame: {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    height, width = gray.shape
    y0, y1 = int(height * MID_BAND[0]), int(height * MID_BAND[1])
    x0, x1 = int(width * 0.15), int(width * 0.85)
    edges = cv2.Canny(gray[y0:y1, x0:x1], 70, 140)
    clutter = float((edges > 0).mean())
    return FrameChoice(path, sharpness * (1.0 - min(0.9, clutter * 3.0)))


def _select_diverse(choices: list[FrameChoice], count: int) -> list[FrameChoice]:
    """Best frame per timeline bucket, returned in original temporal order."""
    if not choices:
        raise video.VideoError("no usable video frame")
    buckets = min(count, len(choices))
    chosen: list[FrameChoice] = []
    for index in range(buckets):
        start = math.floor(index * len(choices) / buckets)
        end = math.floor((index + 1) * len(choices) / buckets)
        if end <= start:
            continue
        chosen.append(max(choices[start:end], key=lambda item: item.score))
    return chosen


def _save_frame(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=".png", dir=dest.parent)
    os.close(fd)
    try:
        with Image.open(src) as opened:
            opened.convert("RGB").save(tmp, format="PNG")
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return dest


def _keyframe_sheet(paths: list[Path], dest: Path) -> Path:
    cols = min(2, len(paths))
    labels = [f"F{index}: {path.name}" for index, path in enumerate(paths, start=1)]
    return contact_sheet(paths, dest, cols=cols,
                         rows=math.ceil(len(paths) / cols), labels=labels)


def _video(src: Path, out_dir: Path) -> MediaInfo:
    root = out_dir / "frames"
    root.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "raw_frames"
    try:
        frames = video.extract_frames(src, raw, fps=1.0, timeout=120.0)
    except (video.VideoError, FileNotFoundError) as exc:
        raise video.VideoError(f"cannot decode {src}: {exc}") from exc
    candidates = _evenly_spaced(list(frames))
    scored: list[FrameChoice] = []
    for path in candidates:
        try:
            scored.append(_frame_score(path))
        except video.VideoError:
            continue
    chosen = _select_diverse(scored, KEYFRAMES)
    written = [_save_frame(choice.path, root / f"F{rank:02d}.png")
               for rank, choice in enumerate(chosen, start=1)]
    sharpest = written[max(range(len(chosen)), key=lambda i: chosen[i].score)]
    sheet = _keyframe_sheet(written, out_dir / "video_keyframes_sheet.png")
    width, height = _dimensions(Path(sharpest))
    return MediaInfo("video", str(sharpest), width, height,
                     tuple(str(path) for path in written), str(sheet),
                     len(scored))


def prepare_media(media_path: str | Path, out_dir: str | Path) -> MediaInfo:
    src = Path(media_path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"media missing: {src}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in VIDEO_EXTS:
        return _video(src, root)
    return _still(src)
