"""Verify orchestration and shared CLI helpers; argparse lives in cli.py.

Pure argument/path logic is separated from network and browser I/O so tests can
mock one seam at a time.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from . import overpass, streetview, sweep
from .state import atomic_json as atomic_json
from .state import default_work_dir
from .streetview import UIError

CAPTURE_ERRORS = UIError + (RuntimeError, ValueError, FileNotFoundError)


class CliError(RuntimeError):
    """Bad user input or an upstream rail that could not complete."""


@dataclass(frozen=True)
class VerifyEntry:
    index: int
    label: str
    osm_type: str
    osm_id: int
    lat: float
    lon: float
    status: str
    path: str | None = None
    stddev: float | None = None
    detail: str | None = None
    error: str | None = None


def parse_bbox(text: str) -> tuple[float, float, float, float]:
    try:
        parts = tuple(float(v.strip()) for v in text.split(","))
    except ValueError as exc:
        raise CliError(f"bbox must be numeric: {text!r}") from exc
    if len(parts) != 4:
        raise CliError("bbox needs south,west,north,east")
    s, w, n, e = parts
    if not (-90 <= s < n <= 90 and -180 <= w < e <= 180):
        raise CliError(f"bbox is not ordered/valid: {text!r}")
    return s, w, n, e


def parse_tags(values: list[str]) -> tuple[tuple[str, str], ...]:
    tags: list[tuple[str, str]] = []
    for raw in values:
        key, sep, value = raw.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise CliError(f"tag must be key=value: {raw!r}")
        tags.append((key.strip(), value.strip()))
    if not tags:
        raise CliError("at least one --tag key=value is required")
    return tuple(tags)


def pin_filename(index: int, candidate: overpass.Candidate) -> str:
    return f"{index:02d}_{candidate.osm_type}_{candidate.osm_id}.png"


def _single_entry(
    index: int,
    cand: overpass.Candidate,
    shot: Path,
    heading: int,
) -> VerifyEntry:
    try:
        result = streetview.capture_streetview(
            cand.lat, cand.lon, heading, shot, fallback=True
        )
    except CAPTURE_ERRORS as exc:
        return VerifyEntry(
            index,
            cand.label,
            cand.osm_type,
            cand.osm_id,
            cand.lat,
            cand.lon,
            "error",
            error=f"{type(exc).__name__}: {exc}",
        )
    return VerifyEntry(
        index,
        cand.label,
        cand.osm_type,
        cand.osm_id,
        cand.lat,
        cand.lon,
        result.status,
        result.path,
        result.stddev,
        result.detail,
    )


def _sweep_entries(
    candidates: tuple[overpass.Candidate, ...],
    headings: tuple[int, ...],
    target_dir: Path,
    timeout: float,
) -> list[VerifyEntry]:
    points = [
        (pin_filename(index, cand)[:-4], cand.lat, cand.lon)
        for index, cand in enumerate(candidates, start=1)
    ]
    try:
        sweeps = sweep.capture_pins_sweep(
            points, headings, target_dir, timeout_ms=int(timeout * 1000)
        )
    except CAPTURE_ERRORS as exc:
        reason = f"{type(exc).__name__}: {exc}"
        return [
            VerifyEntry(
                index,
                cand.label,
                cand.osm_type,
                cand.osm_id,
                cand.lat,
                cand.lon,
                "error",
                error=reason,
            )
            for index, cand in enumerate(candidates, start=1)
        ]
    entries: list[VerifyEntry] = []
    for index, (cand, swept) in enumerate(zip(candidates, sweeps, strict=True), 1):
        best = swept.best
        ok = sum(1 for shot in swept.shots if shot.status == "ok")
        status = (
            "ok"
            if ok
            else ("error" if all(s.status == "error" for s in swept.shots) else "blank")
        )
        entries.append(
            VerifyEntry(
                index,
                cand.label,
                cand.osm_type,
                cand.osm_id,
                cand.lat,
                cand.lon,
                status,
                best.path if best else swept.shots[0].path,
                best.stddev if best else None,
                f"headings={','.join(str(s.heading) for s in swept.shots)} ok={ok}",
            )
        )
    return entries


def run_verify(
    bbox: tuple[float, float, float, float],
    tags: tuple[tuple[str, str], ...],
    limit: int = 5,
    out_dir: str | os.PathLike[str] | None = None,
    heading: int = 0,
    *,
    headings: tuple[int, ...] | None = None,
    timeout: float = 60.0,
) -> dict[str, object]:
    """OSM candidates -> Street View captures; partial failures are kept."""
    target_dir = Path(out_dir or default_work_dir("verify"))
    candidates = overpass.fetch_candidates(bbox, tags, limit, timeout=timeout)
    if not candidates:
        raise CliError("overpass returned no candidate pins")
    chosen = headings or (heading,)
    if len(chosen) == 1:
        entries = [
            _single_entry(
                index,
                cand,
                target_dir / pin_filename(index, cand),
                chosen[0],
            )
            for index, cand in enumerate(candidates, start=1)
        ]
    else:
        entries = _sweep_entries(candidates, chosen, target_dir, timeout)
    manifest = {
        "bbox": bbox,
        "tags": tags,
        "out_dir": str(target_dir),
        "headings": list(chosen),
        "captures": [asdict(entry) for entry in entries],
    }
    atomic_json(target_dir / "verify.json", manifest)
    return manifest


def build_parser():
    from .cli import build_parser as build

    return build()


def main(argv: list[str] | None = None) -> int:
    from .cli import main as run

    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
