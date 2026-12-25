"""Pick the clearest, least-occluded frames from a clip + inspect its audio.

ffmpeg does decoding, YOLO11n masks the foreground person, and OpenCV supplies
the sharpness signal. Audio stays optional so a silent clip cannot break the run.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import crops, profile_audio
from .state import atomic_json, default_models_dir

DEFAULT_ONNX = default_models_dir() / "yolo11n.onnx"
PROBE_TIMEOUT = 30.0


class VideoError(RuntimeError):
    """A clip could not be decoded or produced no usable frame."""


@dataclass(frozen=True)
class StreamInfo:
    has_video: bool
    has_audio: bool
    duration_s: float | None


@dataclass(frozen=True)
class FrameScore:
    path: str
    sharpness: float
    background_ratio: float
    score: float
    person_box: tuple[int, int, int, int] | None = None


def _duration(value: object) -> float | None:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


def probe_streams(video_path: str | Path, timeout: float = PROBE_TIMEOUT) -> StreamInfo:
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"video missing: {src}")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(src),
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"ffprobe exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise VideoError(f"ffprobe rc={proc.returncode}: {proc.stderr.strip()[-200:]}")
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise VideoError(f"ffprobe output is not JSON: {exc}") from exc
    streams = doc.get("streams") if isinstance(doc, dict) else None
    if not isinstance(streams, list):
        raise VideoError("ffprobe returned no stream list")
    kinds = {
        stream.get("codec_type")
        for stream in streams
        if isinstance(stream, dict) and isinstance(stream.get("codec_type"), str)
    }
    fmt = doc.get("format") if isinstance(doc, dict) else None
    duration = _duration(fmt.get("duration")) if isinstance(fmt, dict) else None
    return StreamInfo("video" in kinds, "audio" in kinds, duration)


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    fps: float = 1.0,
    *,
    timeout: float = 120.0,
) -> tuple[Path, ...]:
    if not math.isfinite(fps) or not 0 < fps <= 10:
        raise ValueError(f"fps must be in (0,10]: {fps}")
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"video missing: {src}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    pattern = str(root / "frame_%05d.jpg")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(src),
        "-an",
        "-vf",
        f"fps={fps:g}",
        "-q:v",
        "2",
        pattern,
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"ffmpeg exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise VideoError(f"ffmpeg rc={proc.returncode}: {proc.stderr.strip()[-300:]}")
    frames = tuple(sorted(root.glob("frame_*.jpg")))
    if not frames:
        raise VideoError("ffmpeg produced no frames")
    return frames


def _load_session(onnx: str | Path) -> ort.InferenceSession:
    model = Path(onnx)
    if not model.is_file():
        raise FileNotFoundError(f"YOLO model missing: {model}")
    return ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])


def _person_box(session: ort.InferenceSession, image: np.ndarray) -> crops.BBox | None:
    try:
        return crops.detect_person(session, image)
    except crops.DetectionError:
        # No person is a valid scene, not a failed score.
        return None


def score_frame(session: ort.InferenceSession, path: str | Path) -> FrameScore:
    image = crops.load_image(path)
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    box = _person_box(session, image)
    if box is None:
        ratio = 1.0
        box_tuple = None
    else:
        covered = (box.width * box.height) / float(width * height)
        ratio = max(0.0, 1.0 - covered)
        box_tuple = (box.x0, box.y0, box.x1, box.y1)
    return FrameScore(
        str(path),
        round(sharpness, 3),
        round(ratio, 4),
        round(sharpness * ratio, 3),
        box_tuple,
    )


def score_frames(
    frames: tuple[Path, ...], session: ort.InferenceSession
) -> tuple[FrameScore, ...]:
    if not frames:
        raise VideoError("no frames to score")
    scored = [score_frame(session, frame) for frame in frames]
    return tuple(sorted(scored, key=lambda item: (item.score, item.path), reverse=True))


def _masked_and_panels(
    image: np.ndarray, box: crops.BBox | None
) -> dict[str, np.ndarray]:
    if box is None:
        return {"masked": image}
    height, width = image.shape[:2]
    outputs = {"masked": crops.mask_person(image, box)}
    try:
        left, right = crops.background_regions(box, width, height)
    except ValueError:
        # An extremely wide person leaves no clean side panel; the inpaint is
        # still the best person-free background evidence.
        return outputs
    outputs["left"] = crops.crop(image, left)
    outputs["right"] = crops.crop(image, right)
    return outputs


def write_selected(
    best: tuple[FrameScore, ...], out_dir: str | Path, stem: str
) -> list[dict[str, object]]:
    root = Path(out_dir)
    written: list[dict[str, object]] = []
    for rank, frame in enumerate(best, start=1):
        image = crops.load_image(frame.path)
        box = crops.BBox(*frame.person_box) if frame.person_box else None
        original = root / f"{stem}_best_{rank:02d}_frame.png"
        crops.save_png(original, image)
        outputs: dict[str, str] = {"frame": str(original)}
        for kind, tile in _masked_and_panels(image, box).items():
            if kind != "masked":
                tile = crops.upscale(crops.enhance(tile))
            target = root / f"{stem}_best_{rank:02d}_{kind}.png"
            crops.save_png(target, tile)
            outputs[kind] = str(target)
        written.append(
            {
                "rank": rank,
                "source_frame": str(original),
                "sharpness": frame.sharpness,
                "background_ratio": frame.background_ratio,
                "score": frame.score,
                "person_box": list(frame.person_box) if frame.person_box else None,
                "outputs": outputs,
            }
        )
    return written


def _audio_info(src: Path, has_audio: bool, timeout: float) -> dict[str, object]:
    if not has_audio:
        return {"status": "absent"}
    try:
        result = profile_audio.analyse_clip(src, timeout=timeout)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return {"status": "ok", **result}


def extract_best_frames(
    video_path: str | Path,
    out_dir: str | Path,
    top_k: int = 3,
    fps: float = 1.0,
    *,
    onnx: str | Path = DEFAULT_ONNX,
    timeout: float = 120.0,
    audio_timeout: float = 240.0,
) -> dict[str, object]:
    """1 fps decode -> sharpness x background score -> top_k frames + audio."""
    if not 1 <= top_k <= 50:
        raise ValueError("top_k must be in 1..50")
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"video missing: {src}")
    started = time.monotonic()
    streams = probe_streams(src)
    if not streams.has_video:
        raise VideoError(f"clip has no video stream: {src}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="geo_frames_") as temp:
        frames = extract_frames(src, temp, fps, timeout=timeout)
        session = _load_session(onnx)
        scored = score_frames(frames, session)
        chosen = scored[:top_k]
        written = write_selected(chosen, root, src.stem)
    median = statistics.median(item.score for item in scored)
    top_mean = statistics.mean(item.score for item in chosen)
    payload: dict[str, object] = {
        "source": str(src),
        "fps": fps,
        "top_k": len(chosen),
        "frames_seen": len(scored),
        "median_score": round(median, 3),
        "top_mean_score": round(top_mean, 3),
        "lift_vs_median": round(top_mean / median, 3) if median > 0 else None,
        "duration_s": streams.duration_s,
        "frames": written,
        "audio": _audio_info(src, streams.has_audio, audio_timeout),
        "latency_s": round(time.monotonic() - started, 2),
    }
    atomic_json(root / "frames.json", payload)
    return payload
