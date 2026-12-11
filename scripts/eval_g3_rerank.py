#!/usr/bin/env python3
"""Offline G3 rerank eval: does GeoCLIP coordinate scoring move the pin?

Reads the blind-50 manifest plus the boards a recorded run left behind, scores
every non-confirmed active candidate's coordinates against the query image with
the GeoCLIP location encoder, and reports the deterministic gate's pin with and
without those scores as a tie-breaker. Nothing here talks to the network.

Needs torch, so run it in the aidet venv:

    ~/.venvs/aidet/bin/python scripts/eval_g3_rerank.py --limit 50
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from geo_rails.board import Board, Candidate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path("/data/evals/blind_50/manifest.jsonl")
DEFAULT_RUNS = Path("/data/evals/blind_50/runs_50_v14b_hybrid")
DEFAULT_WEIGHTS = Path.home() / ".cache/geo_rails/geoclip"
UNDER_1KM_M, UNDER_25KM_M = 1000.0, 25_000.0

Scorer = Callable[[Path, list[tuple[float, float]]], list[float]]


@dataclass(frozen=True)
class ManifestRow:
    id: str
    image: Path
    gt_lat: float
    gt_lon: float


@dataclass(frozen=True)
class CaseResult:
    id: str
    scores: dict[str, float] = field(default_factory=dict)
    baseline_m: float | None = None
    reranked_m: float | None = None
    baseline_pin: str | None = None
    reranked_pin: str | None = None

    @property
    def changed(self) -> bool:
        return self.baseline_pin != self.reranked_pin


def _number(raw: object, key: str, where: str) -> float:
    value = raw.get(key) if isinstance(raw, dict) else None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{where}: {key} must be numeric")
    if not math.isfinite(value):
        raise ValueError(f"{where}: {key} must be finite")
    return float(value)


def _coord(value: float, low: float, high: float, key: str, where: str) -> float:
    if not low <= value <= high:
        raise ValueError(f"{where}: {key} out of range: {value}")
    return value


def load_manifest(path: Path) -> list[ManifestRow]:
    """Parse the manifest at the boundary; a broken row is a loud error."""
    if not path.is_file():
        raise FileNotFoundError(f"manifest missing: {path}")
    rows: list[ManifestRow] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{lineno}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        if not isinstance(raw, dict):
            raise TypeError(f"{where}: row is not an object")
        image, row_id = raw.get("image"), raw.get("id")
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"{where}: image must be non-blank text")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(f"{where}: id must be non-blank text")
        lat = _coord(_number(raw, "gt_lat", where), -90.0, 90.0, "gt_lat", where)
        lon = _coord(_number(raw, "gt_lon", where), -180.0, 180.0, "gt_lon", where)
        rows.append(ManifestRow(row_id.strip(), path.parent / image.strip(), lat, lon))
    if not rows:
        raise ValueError(f"{path}: manifest has no rows")
    return rows


def _ensure_root() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def load_board(runs: Path, case_id: str) -> Board:
    _ensure_root()
    from geo_rails.board import Board

    path = runs / case_id / "board.json"
    if not path.is_file():
        raise FileNotFoundError(f"board missing for {case_id}: {path}")
    return Board(path)


def unconfirmed_active(board: Board) -> list[Candidate]:
    """Candidates a tie-break may touch: excluded and confirmed rows are frozen."""
    return [
        cand for cand in board.candidates.values()
        if cand.status == "open"
    ]


def score_case(image: Path, candidates: Sequence[Candidate], scorer: Scorer) -> dict[str, float]:
    """Score every candidate coordinate in one batch (one image encode per case)."""
    if not candidates:
        return {}
    values = scorer(image, [(cand.lat, cand.lon) for cand in candidates])
    if len(values) != len(candidates):
        raise ValueError(f"{image}: scored {len(values)} of {len(candidates)} candidates")
    return {cand.id: value for cand, value in zip(candidates, values, strict=True)}


def _distance(cand: Candidate | None, row: ManifestRow) -> float | None:
    if cand is None:
        return None
    _ensure_root()
    from geo_rails.geo_math import distance_m

    return round(distance_m(row.gt_lat, row.gt_lon, cand.lat, cand.lon), 1)


def evaluate(row: ManifestRow, board: Board, scores: dict[str, float]) -> CaseResult:
    """Baseline gate pick versus the same pick with G3 as an unconfirmed tie-break."""
    _ensure_root()
    from geo_rails._detective_gate import _pick

    baseline = _pick(board, None)
    reranked = _pick(board, None, scores)
    return CaseResult(
        id=row.id,
        scores=scores,
        baseline_m=_distance(baseline, row),
        reranked_m=_distance(reranked, row),
        baseline_pin=None if baseline is None else baseline.id,
        reranked_pin=None if reranked is None else reranked.id,
    )


def _pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 2) if total else 0.0


def summarise(distances: Sequence[float | None]) -> dict[str, object]:
    located = sorted(value for value in distances if value is not None)
    return {
        "n": len(distances),
        "located": len(located),
        "median_m": round(located[len(located) // 2], 1) if located else None,
        "under_1km_pct": _pct(sum(v <= UNDER_1KM_M for v in located), len(distances)),
        "under_25km_pct": _pct(sum(v <= UNDER_25KM_M for v in located), len(distances)),
    }


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    try:
        with handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def geoclip_scorer(weights: Path) -> Scorer:
    """Real scorer: one cached GeoCLIP stack, reused for every case."""
    _ensure_root()
    from geo_rails._geoclip_torch import score_coords_local

    state: dict[str, object] = {}

    def score(image: Path, coords: list[tuple[float, float]]) -> list[float]:
        if "model" not in state:
            from geo_rails._geoclip_torch import GeoClipModel

            state["model"] = GeoClipModel(weights)
        return score_coords_local(image, coords, weights, model=state["model"])

    return score


def run(rows: Sequence[ManifestRow], runs: Path, scorer: Scorer) -> dict[str, Any]:
    results: list[CaseResult] = []
    skipped: list[str] = []
    for row in rows:
        board = load_board(runs, row.id)
        if not row.image.is_file():
            skipped.append(f"{row.id}: image missing: {row.image}")
            continue
        scores = score_case(row.image, unconfirmed_active(board), scorer)
        results.append(evaluate(row, board, scores))
    changed = [res for res in results if res.changed]
    return {
        "ok": True,
        "runs": str(runs),
        "cases": len(results),
        "skipped": skipped,
        "baseline": summarise([res.baseline_m for res in results]),
        "g3_reranked": summarise([res.reranked_m for res in results]),
        "changed_pins": len(changed),
        "changed": [
            {"id": res.id, "from": res.baseline_pin, "to": res.reranked_pin,
             "baseline_m": res.baseline_m, "reranked_m": res.reranked_m}
            for res in changed
        ],
        "per_case": [
            {"id": res.id, "baseline_pin": res.baseline_pin,
             "reranked_pin": res.reranked_pin, "baseline_m": res.baseline_m,
             "reranked_m": res.reranked_m,
             "scores": {key: round(value, 4) for key, value in res.scores.items()}}
            for res in results
        ],
    }


def _print_report(report: dict[str, Any]) -> None:
    base: dict[str, Any] = report["baseline"]
    g3: dict[str, Any] = report["g3_reranked"]
    skipped: list[Any] = report["skipped"]
    changed: list[dict[str, Any]] = report["changed"]
    print(f"cases={report['cases']} skipped={len(skipped)}")
    print(f"baseline   median_m={base['median_m']} <1km={base['under_1km_pct']}% "
          f"<25km={base['under_25km_pct']}%")
    print(f"g3_reranked median_m={g3['median_m']} <1km={g3['under_1km_pct']}% "
          f"<25km={g3['under_25km_pct']}%")
    print(f"changed_pins={report['changed_pins']}")
    for item in changed[:20]:
        print(f"  {item['id']}: {item['from']} -> {item['to']} "
              f"({item['baseline_m']}m -> {item['reranked_m']}m)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline G3 coordinate rerank eval")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--runs", default=str(DEFAULT_RUNS), help="dir of <case>/board.json")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--ids", default=None)
    parser.add_argument("--out", default=None, help="write the full report here")
    args = parser.parse_args(argv)
    if args.limit < 1:
        raise ValueError("--limit must be >= 1")
    rows = load_manifest(Path(args.manifest).expanduser())
    if args.ids:
        wanted = [piece.strip() for piece in args.ids.split(",") if piece.strip()]
        by_id = {row.id: row for row in rows}
        rows = [by_id[item] for item in wanted if item in by_id]
        if not rows:
            raise ValueError(f"--ids matched nothing: {args.ids}")
    report = run(rows[: args.limit], Path(args.runs).expanduser(),
                 geoclip_scorer(Path(args.weights).expanduser()))
    if args.out:
        _atomic_json(Path(args.out).expanduser(), report)
    _print_report(report)
    if not args.out:
        print(json.dumps({k: report[k] for k in ("baseline", "g3_reranked", "changed")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
