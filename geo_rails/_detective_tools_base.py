"""Shared tool types and strict arg helpers for the detective tool set."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._img_dup import detect_same_image
from .board import Board

ERRORS = (ValueError, TypeError, RuntimeError, OSError, TimeoutError)
PHYSICS_GATE_TOOLS = frozenset({"sun", "overpass_intersect", "overpass_ring", "nominatim"})


def physics_gate_pending(ctx: ToolContext) -> bool:
    """True while a no-text photo still needs a physics/OSM check before sat_grid."""
    if not ctx.require_physics_before_sat_grid:
        return False
    if ctx.allowed_tools is not None and (
        "sat_grid" not in ctx.allowed_tools or ctx.allowed_tools.isdisjoint(PHYSICS_GATE_TOOLS)
    ):
        return False
    return (ctx.executed_actions | ctx.attempted_physics).isdisjoint(PHYSICS_GATE_TOOLS)


class ToolError(RuntimeError):
    """A tool was given impossible args or an upstream rail failed."""


@dataclass
class ToolResult:
    action: str
    ok: bool
    payload: dict[str, Any]
    artifacts: tuple[str, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        doc = {"action": self.action, "ok": self.ok, **self.payload}
        doc["artifact_image"] = self.artifacts[-1] if self.artifacts else None
        doc["artifacts"] = list(self.artifacts)
        if self.error:
            doc["error"] = self.error
        return doc


@dataclass(frozen=True)
class StreetCacheEntry:
    lat: float
    lon: float
    paths: list[str]
    pitch: float = 0.0
    fov: float = 90.0


@dataclass(frozen=True)
class WalkCacheEntry:
    lat: float
    lon: float
    bearing_deg: float
    steps: int
    step_m: float
    pitch: float
    fov: float
    paths: list[str]
    sheet: str | None = None


@dataclass(frozen=True)
class ToolContext:
    query_image: Path
    out_dir: Path
    board: Board
    timeout: float = 20.0
    image_size: tuple[int, int] = (1024, 768)
    street_history: list[StreetCacheEntry | tuple[float, float, list[str]]] = field(
        default_factory=list
    )
    walk_history: list[WalkCacheEntry] = field(default_factory=list)
    require_physics_before_sat_grid: bool = False
    executed_actions: set[str] = field(default_factory=set)
    attempted_physics: set[str] = field(default_factory=set)
    view_coords: dict[str, tuple[float, float]] = field(default_factory=dict)
    candidate_views: dict[str, list[str]] = field(default_factory=dict)
    reverse_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    preferred_countries: frozenset[str] = field(default_factory=frozenset)
    eliminated_countries: frozenset[str] = field(default_factory=frozenset)
    intake_prior_on_query: bool = True
    allowed_tools: frozenset[str] | None = None
    auto_reverse: bool = True


@dataclass(frozen=True)
class ExcludeArgs:
    candidate_id: str
    reason: str
    artifact: str
    covers: str


@dataclass(frozen=True)
class HypothesisArgs:
    cand_id: str
    label: str
    lat: float
    lon: float
    evidence: str


@dataclass(frozen=True)
class FinishArgs:
    candidate_id: str | None
    summary: str
    proposed_tier: str


def _text(raw: dict[str, Any], key: str, default: str | None = None) -> str:
    value = raw.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be non-blank text")
    return value.strip()


def _number(raw: dict[str, Any], key: str, *, lo: float | None = None,
            hi: float | None = None, default: float | None = None) -> float:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{key} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{key} must be finite: {value}")
    if (lo is not None and number < lo) or (hi is not None and number > hi):
        raise ValueError(f"{key} out of range: {number}")
    return number


def _integer(raw: dict[str, Any], key: str, *, lo: int, hi: int,
             default: int) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} must be an integer")
    if not lo <= value <= hi:
        raise ValueError(f"{key} out of range: {value}")
    return value


def _str_list(raw: dict[str, Any], key: str) -> list[str]:
    value = raw.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{key} must be a list of strings")
    return [v for v in value if v.strip()]


QUERY_ALIASES = frozenset({"query", "query.jpg", "query.jpeg", "query.png"})
IMAGE_DIRS = (
    "", "street", "crops", "ref_crops", "street_walk", "sat", "frames",
    "offstreet", "planning", "oblique", "gsv_hist", "rectified", "ref_rectified", "doc_exhaust",
)


def is_query_artifact(path: Path, ctx: ToolContext) -> bool:
    """Keep derivatives of the input on the query side of a visual comparison."""
    path = path.resolve()
    if path == ctx.query_image.resolve():
        return True
    root = ctx.out_dir.resolve()
    if not path.is_relative_to(root):
        return False
    relative = path.relative_to(root)
    if len(relative.parts) > 1:
        return relative.parts[0] in {
            "crops", "rectified", "reverse_prep", "frames", "raw_frames",
        }
    return path.name in {"masked_query.png", "video_keyframes_sheet.png"} or path.match("pure_bg_*.png")


def derivative_folder(source: Path, ctx: ToolContext, folder: str) -> Path:
    """Check provenance before a crop or warp can erase signs of a duplicate."""
    if is_query_artifact(source, ctx):
        return ctx.out_dir / folder
    if detect_same_image(ctx.query_image, source)["same_image_match"]:
        raise ToolError("Reference appears to duplicate the query. Use the original query as the source.")
    return ctx.out_dir / f"ref_{folder}"


def _resolve_crop_alias(raw: str, ctx: ToolContext) -> Path | None:
    lowered = raw.lower()
    if lowered.startswith("crop:"):
        stem = Path(raw.split(":", 1)[1].strip()).name
    elif lowered.startswith("crops/"):
        stem = Path(raw.split("/", 1)[1].strip()).name
    elif "/" not in raw and "." not in raw:
        stem = raw.strip()
    else:
        return None
    if not stem:
        return None
    crops = ctx.out_dir / "crops"
    if not crops.is_dir():
        return None
    for direct in (crops / stem, crops / f"{stem}.png"):
        if direct.is_file():
            return direct
    matches = sorted(
        (p for p in crops.glob(f"{stem}_c*.png") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    return matches[-1] if matches else None


def resolve_image(raw_image: str, ctx: ToolContext) -> Path:
    """Resolve a tool image, also accepting bare names from contact-sheet labels."""
    raw = raw_image.strip()
    aliased = _resolve_crop_alias(raw, ctx)
    if aliased is not None:
        return aliased
    name = Path(raw).name
    lowered = name.lower()
    if lowered in QUERY_ALIASES or name == ctx.query_image.name:
        return ctx.query_image
    path = Path(raw).expanduser()
    if path.is_file():
        return path
    # Live vision models pass labels like "ggpht_0.jpg", not full paths; look in
    # the run's artifact dirs before declaring the image missing.
    for sub in IMAGE_DIRS:
        candidate = (ctx.out_dir / sub / name) if sub else (ctx.out_dir / name)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"image missing: {raw_image}")


def normalize_crop_box(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[float, float, float, float]:
    """Accept pixel or 0-1000 boxes instead of wasting a turn on rejection."""
    values = tuple(float(v) for v in box)
    if any(not math.isfinite(v) for v in values):
        raise ValueError(f"crop box values must be finite: {values}")
    x1, y1, x2, y2 = values
    if max(values) > 1.0:
        if max(values) <= max(width, height) * 1.05:
            x1, x2 = x1 / width, x2 / width
            y1, y2 = y1 / height, y2 / height
        elif max(values) <= 1000.0:
            x1, y1, x2, y2 = (v / 1000.0 for v in (x1, y1, x2, y2))
        else:
            raise ValueError(f"crop box out of range: {values}")
    x1, y1 = min(max(x1, 0.0), 1.0), min(max(y1, 0.0), 1.0)
    x2, y2 = min(max(x2, 0.0), 1.0), min(max(y2, 0.0), 1.0)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"crop box must be ordered after normalization: {values}")
    return x1, y1, x2, y2


def next_id(board: Board, prefix: str = "h") -> str:
    with board.lock:
        index = 1
        while f"{prefix}{index:02d}" in board.candidates:
            index += 1
        return f"{prefix}{index:02d}"


def fill_candidate_coords(raw: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    """Populate omitted lat/lon from an existing board candidate_id."""
    if raw.get("lat") is not None or raw.get("lon") is not None:
        return raw
    cid = raw.get("candidate_id")
    if not isinstance(cid, str) or not cid.strip():
        return raw
    cand = ctx.board.candidates.get(cid.strip())
    if cand is None:
        return raw
    return {**raw, "lat": cand.lat, "lon": cand.lon}


def upsert_candidate(board: Board, label: str, lat: float, lon: float,
                     evidence: str, cand_id: str = "",
                     error_radius_m: float | None = None, *,
                     probability_share: float = 1.0) -> str:
    """Reuse a coordinate within 15 m instead of flooding the board."""
    with board.lock:
        for cand in board.candidates.values():
            close = abs(cand.lat - lat) < 0.00015 and abs(cand.lon - lon) < 0.00015
            if close and cand.status != "excluded":
                if evidence:
                    board.record_evidence(cand.id, "agent", 1.0, evidence, evidence)
                if error_radius_m is not None:
                    cand.error_radius_m = float(error_radius_m)
                    board.save()
                return cand.id
        cid = cand_id or next_id(board)
        board.add_candidate(cid, label, lat, lon, probability_share=probability_share,
                            covers=label, error_radius_m=error_radius_m)
        if evidence:
            board.record_evidence(cid, "agent", 1.0, evidence, evidence)
        return cid
