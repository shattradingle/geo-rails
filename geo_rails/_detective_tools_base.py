"""Shared tool types and strict arg helpers for the detective tool set."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .board import Board

ERRORS = (ValueError, TypeError, RuntimeError, OSError, TimeoutError)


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
class ToolContext:
    query_image: Path
    out_dir: Path
    board: Board
    timeout: float = 20.0
    image_size: tuple[int, int] = (1024, 768)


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


def resolve_image(raw_image: str, ctx: ToolContext) -> Path:
    """Resolve a tool image, also accepting bare names from contact-sheet labels."""
    if raw_image == "query":
        return ctx.query_image
    path = Path(raw_image).expanduser()
    if path.is_file():
        return path
    # Live vision models pass labels like "ggpht_0.jpg", not full paths; look in
    # the run's artifact dirs before declaring the image missing.
    name = path.name
    for base in (ctx.out_dir, ctx.out_dir / "street", ctx.out_dir / "crops"):
        candidate = base / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"image missing: {raw_image}")


def next_id(board: Board, prefix: str = "h") -> str:
    index = 1
    while f"{prefix}{index:02d}" in board.candidates:
        index += 1
    return f"{prefix}{index:02d}"


def upsert_candidate(board: Board, label: str, lat: float, lon: float,
                     evidence: str, cand_id: str = "") -> str:
    """Reuse a coordinate within 15 m instead of flooding the board."""
    for cand in board.candidates.values():
        close = abs(cand.lat - lat) < 0.00015 and abs(cand.lon - lon) < 0.00015
        if close and cand.status != "excluded":
            if evidence:
                board.record_evidence(cand.id, "agent", 1.0, evidence, evidence)
            return cand.id
    cid = cand_id or next_id(board)
    board.add_candidate(cid, label, lat, lon, probability_share=1.0, covers=label)
    if evidence:
        board.record_evidence(cid, "agent", 1.0, evidence, evidence)
    return cid


