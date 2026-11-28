"""Discrete candidate board: evidence, exclusions, scan order and proof images.

Candidates are never averaged into a midpoint.  Exclusion is a one-way operation
that must cite a real artifact and the area that artifact covers, so a single
street view cannot quietly eliminate a whole district.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from .state import atomic_json

STATUSES = frozenset({"open", "confirmed", "excluded"})
_DEFAULT_PATH = Path("board.json")


@dataclass
class Candidate:
    id: str
    label: str
    lat: float
    lon: float
    probability_share: float = 0.0
    scan_cost: float = 1.0
    status: str = "open"
    evidence: list[dict[str, Any]] = field(default_factory=list)
    excluded_reason: str | None = None
    excluded_artifact: str | None = None
    covers: str | None = None
    inliers: int = 0
    vpr_sim: float = 0.0
    error_radius_m: float | None = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-blank text")
    return value.strip()


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _candidate_from(raw: Mapping[str, Any]) -> Candidate:
    """Parse one persisted row explicitly; malformed board state is a loud error."""
    status = str(raw["status"])
    if status not in STATUSES:
        raise ValueError(f"bad candidate status: {status!r}")
    evidence = raw["evidence"]
    if not isinstance(evidence, list) or not all(isinstance(e, dict) for e in evidence):
        raise ValueError("candidate evidence must be a list of objects")
    radius = raw.get("error_radius_m")
    return Candidate(
        id=str(raw["id"]),
        label=str(raw["label"]),
        lat=_number(raw["lat"], "lat"),
        lon=_number(raw["lon"], "lon"),
        probability_share=_number(raw["probability_share"], "probability_share"),
        scan_cost=_number(raw["scan_cost"], "scan_cost"),
        status=status,
        evidence=list(evidence),
        excluded_reason=raw.get("excluded_reason"),
        excluded_artifact=raw.get("excluded_artifact"),
        covers=raw.get("covers"),
        inliers=int(raw.get("inliers", 0)),
        vpr_sim=_number(raw.get("vpr_sim", 0.0), "vpr_sim"),
        error_radius_m=None if radius is None else _number(radius, "error_radius_m"),
    )


class Board:
    """One board.json per case; every mutation is saved atomically."""

    def __init__(self, path: Path | str = _DEFAULT_PATH) -> None:
        self.path = Path(path)
        self.candidates: dict[str, Candidate] = {}
        self.events: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("board.json root must be an object")
        rows = payload["candidates"]
        if not isinstance(rows, dict):
            raise TypeError("board.json candidates must be an object")
        for key, row in rows.items():
            if not isinstance(row, dict):
                raise TypeError(f"candidate {key!r} must be an object")
            cand = _candidate_from({"id": key, **row})
            if cand.id != key:
                raise ValueError(f"candidate key/id mismatch: {key!r} != {cand.id!r}")
            self.candidates[key] = cand
        events = payload.get("events", [])
        if not isinstance(events, list):
            raise TypeError("board.json events must be a list")
        self.events = list(events)

    def save(self) -> None:
        payload = {
            "version": 2,
            "candidates": {key: cand.to_dict() for key, cand in self.candidates.items()},
            "events": self.events,
        }
        atomic_json(self.path, payload)

    def _find(self, cand_id: str) -> Candidate:
        cand = self.candidates.get(cand_id)
        if cand is None:
            raise ValueError(f"unknown candidate: {cand_id!r}")
        return cand

    def add_candidate(
        self,
        cand_id: str,
        label: str,
        lat: float,
        lon: float,
        probability_share: float = 0.0,
        scan_cost: float = 1.0,
        *,
        status: str = "open",
        covers: str | None = None,
        inliers: int = 0,
        vpr_sim: float = 0.0,
        error_radius_m: float | None = None,
    ) -> Candidate:
        cid = _text(cand_id, "candidate id")
        if cid in self.candidates:
            raise ValueError(f"candidate already exists: {cid!r}")
        latv, lonv = _number(lat, "lat"), _number(lon, "lon")
        if not -90.0 <= latv <= 90.0 or not -180.0 <= lonv <= 180.0:
            raise ValueError(f"lat/lon out of range: {latv},{lonv}")
        share, cost = _number(probability_share, "probability_share"), _number(scan_cost, "scan_cost")
        if share < 0.0 or cost < 0.0:
            raise ValueError("probability_share and scan_cost must be >= 0")
        if status not in STATUSES:
            raise ValueError(f"bad candidate status: {status!r}")
        cand = Candidate(
            id=cid,
            label=_text(label, "label"),
            lat=latv,
            lon=lonv,
            probability_share=share,
            scan_cost=cost,
            status=status,
            covers=covers,
            inliers=int(inliers),
            vpr_sim=_number(vpr_sim, "vpr_sim"),
            error_radius_m=None if error_radius_m is None else _number(error_radius_m, "error_radius_m"),
        )
        self.candidates[cid] = cand
        self.save()
        return cand

    def record_evidence(
        self, cand_id: str, source: str, score: float, artifact_path: str, note: str = ""
    ) -> Candidate:
        cand = self._find(cand_id)
        src = _text(source, "source")
        artifact = _text(artifact_path, "artifact_path")
        value = _number(score, "score")
        cand.evidence.append(
            {"source": src, "score": value, "artifact_path": artifact, "note": note.strip()}
        )
        lowered = src.lower()
        if "inlier" in lowered:
            cand.inliers = int(round(value))
        elif "vpr" in lowered or "similarity" in lowered:
            cand.vpr_sim = value
        self.save()
        return cand

    def confirm_candidate(self, cand_id: str) -> Candidate:
        cand = self._find(cand_id)
        if cand.status == "excluded":
            raise ValueError(f"cannot confirm excluded candidate: {cand_id!r}")
        cand.status = "confirmed"
        self.save()
        return cand

    def exclude_candidate(
        self, cand_id: str, reason: str, artifact_path: str, covers: str
    ) -> Candidate:
        cand = self._find(cand_id)
        artifact = _text(artifact_path, "artifact_path")
        coverage = _text(covers, "covers")
        why = _text(reason, "reason")
        cand.status = "excluded"
        cand.excluded_reason = why
        cand.excluded_artifact = artifact
        cand.covers = coverage
        self.save()
        return cand

    def next_targets(self, limit: int = 5) -> list[Candidate]:
        if limit < 0:
            raise ValueError("limit must be >= 0")
        open_cands = [c for c in self.candidates.values() if c.status == "open"]
        ranked = sorted(
            open_cands,
            key=lambda c: (-(c.probability_share / max(c.scan_cost, 1e-6)), c.id),
        )
        return ranked[:limit]

    @staticmethod
    def _verified(cand: Candidate) -> bool:
        return cand.inliers > 0 or cand.vpr_sim > 0.0

    def _tier(
        self, winner: Candidate, active: list[Candidate], match_decision: str | None
    ) -> str:
        if match_decision == "ABSTAIN" or not self._verified(winner):
            return "ABSTAIN"
        if winner.status == "confirmed":
            return "CONFIRMED"
        tight = winner.error_radius_m is not None and winner.error_radius_m <= 20.0
        if winner.inliers >= 45 and winner.vpr_sim >= 0.82 and tight and len(active) == 1:
            return "CONFIRMED"
        if winner.inliers >= 20 or winner.vpr_sim >= 0.70:
            return "STRONG"
        if winner.evidence or winner.probability_share > 0.0:
            return "PLAUSIBLE"
        return "ABSTAIN"

    def finalize(self, *, match_decision: str | None = None) -> dict[str, Any]:
        active = [c for c in self.candidates.values() if c.status != "excluded"]
        excluded_count = sum(c.status == "excluded" for c in self.candidates.values())
        open_count = sum(c.status == "open" for c in self.candidates.values())
        if not active:
            return {"tier": "ABSTAIN", "winner": None, "top_hypothesis": None,
                    "abstained": True, "decision": "ABSTAIN",
                    "error_radius_m": None, "open_count": open_count,
                    "excluded_count": excluded_count,
                    "summary": "no candidate survives exclusion; abstain"}
        winner = max(
            active,
            key=lambda c: (c.probability_share, c.inliers, c.vpr_sim, -len(c.id)),
        )
        tier = self._tier(winner, active, match_decision)
        if tier == "ABSTAIN":
            return {"tier": "ABSTAIN", "winner": None, "top_hypothesis": winner.id,
                    "abstained": True, "decision": "ABSTAIN",
                    "error_radius_m": None, "open_count": open_count,
                    "excluded_count": excluded_count,
                    "summary": f"ABSTAIN: no verified visual match for {winner.label} ({winner.id})"}
        radius = winner.error_radius_m
        summary = (
            f"{tier}: {winner.label} ({winner.id}) at {winner.lat:.6f},{winner.lon:.6f}; "
            f"{open_count} open, {excluded_count} excluded"
        )
        return {"tier": tier, "winner": winner.id, "top_hypothesis": winner.id,
                "abstained": False, "decision": tier, "error_radius_m": radius,
                "open_count": open_count, "excluded_count": excluded_count,
                "summary": summary}


def _load_image(path: Path | str) -> Image.Image:
    with Image.open(path) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def render_proof(
    query_path: Path | str,
    match_path: Path | str,
    out_path: Path | str,
    title: str,
    metrics: Mapping[str, Any],
) -> Path:
    """Write a side-by-side comparison with a title banner and metric lines."""
    left, right = _load_image(query_path), _load_image(match_path)
    width = 900
    panel_w = (width - 12) // 2
    for im in (left, right):
        im.thumbnail((panel_w, 560), Image.Resampling.LANCZOS)
    panel_h = max(left.height, right.height)
    header_h, line_h = 46, 22
    metric_items = list(metrics.items())
    footer_h = max(1, len(metric_items)) * line_h + 16
    canvas = Image.new("RGB", (width, header_h + panel_h + footer_h), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, width, header_h), fill=(34, 34, 40))
    draw.text((14, 14), str(title)[:120], fill=(245, 245, 245))
    canvas.paste(left, (0, header_h + (panel_h - left.height) // 2))
    canvas.paste(right, (width - right.width, header_h + (panel_h - right.height) // 2))
    draw.line((width // 2, header_h, width // 2, header_h + panel_h), fill=(90, 90, 95), width=2)
    y = header_h + panel_h + 8
    for key, value in metric_items:
        draw.text((14, y), f"{key}: {value}", fill=(220, 220, 225))
        y += line_h
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG")
    return out


def _as_board(board: Board | Path | str | None) -> Board:
    if isinstance(board, Board):
        return board
    return Board(board if board is not None else _DEFAULT_PATH)


def add_candidate(cand_id: str, label: str, lat: float, lon: float, probability_share: float = 0.0, scan_cost: float = 1.0, *, board: Board | Path | str | None = None, **kwargs: Any) -> Candidate:
    return _as_board(board).add_candidate(
        cand_id, label, lat, lon, probability_share, scan_cost, **kwargs
    )


def record_evidence(cand_id: str, source: str, score: float, artifact_path: str, note: str = "", *, board: Board | Path | str | None = None) -> Candidate:
    return _as_board(board).record_evidence(cand_id, source, score, artifact_path, note)


def exclude_candidate(cand_id: str, reason: str, artifact_path: str, covers: str, *, board: Board | Path | str | None = None) -> Candidate:
    return _as_board(board).exclude_candidate(cand_id, reason, artifact_path, covers)


def next_targets(limit: int = 5, *, board: Board | Path | str | None = None) -> list[Candidate]:
    return _as_board(board).next_targets(limit)


def finalize(*, board: Board | Path | str | None = None,
             match_decision: str | None = None) -> dict[str, Any]:
    return _as_board(board).finalize(match_decision=match_decision)
