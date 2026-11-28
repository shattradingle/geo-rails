"""Turn a still or clip into the detective's query image + visual context."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from . import video
from ._detective_tools_visual import contact_sheet

VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"})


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


def _dimensions(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            return image.size
    except OSError as exc:
        raise ValueError(f"not a readable image: {path}: {exc}") from exc


def _still(path: Path) -> MediaInfo:
    width, height = _dimensions(path)
    return MediaInfo("image", str(path), width, height)


def _best_frame_paths(payload: dict[str, object], root: Path) -> list[str]:
    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise video.VideoError("frame extractor returned no frame list")
    paths: list[str] = []
    for row in frames:
        if not isinstance(row, dict):
            continue
        outputs = row.get("outputs")
        if isinstance(outputs, dict) and isinstance(outputs.get("frame"), str):
            paths.append(outputs["frame"])
    return paths or sorted(str(p) for p in root.glob("*_frame.png"))


def _fallback_frames(src: Path, root: Path) -> list[str]:
    """YOLO weights may be absent on a fresh box; ffmpeg frames still work."""
    raw_dir = root / "raw"
    frames = video.extract_frames(src, raw_dir, fps=0.5)
    chosen = frames[:: max(1, len(frames) // 4)][:4]
    return [str(path) for path in chosen]


def _video(src: Path, out_dir: Path) -> MediaInfo:
    root = out_dir / "frames"
    root.mkdir(parents=True, exist_ok=True)
    try:
        payload = video.extract_best_frames(src, root, top_k=4)
        paths = _best_frame_paths(payload, root)
        seen = int(payload.get("frames_seen") or len(paths))
    except (video.VideoError, FileNotFoundError, ImportError):
        paths = _fallback_frames(src, root)
        seen = len(paths)
    usable = [Path(p) for p in paths if Path(p).is_file()]
    if not usable:
        raise video.VideoError(f"no usable frame from {src}")
    sheet = contact_sheet(usable, out_dir / "frame_strip.png",
                          cols=min(4, len(usable)), rows=1)
    width, height = _dimensions(usable[0])
    return MediaInfo("video", str(usable[0]), width, height,
                     tuple(str(p) for p in usable), str(sheet), seen)


def prepare_media(media_path: str | Path, out_dir: str | Path) -> MediaInfo:
    src = Path(media_path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"media missing: {src}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in VIDEO_EXTS:
        return _video(src, root)
    return _still(src)
