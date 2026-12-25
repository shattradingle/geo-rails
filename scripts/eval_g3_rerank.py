from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

ROOT = Path(__file__).resolve().parents[1]

if TYPE_CHECKING:
    from geo_rails._g3_manifest import ManifestRow
    from geo_rails._g3_sweep import GateConfig
    from geo_rails.board import Board, Candidate

DATA_DIR = Path(os.environ.get("GEO_RAILS_DATA_DIR", "./data")).expanduser()
DEFAULT_MANIFEST = DATA_DIR / "evals/blind_50/manifest.jsonl"
DEFAULT_RUNS = DATA_DIR / "evals/blind_50/runs_50_v14b_hybrid"
DEFAULT_WEIGHTS = Path.home() / ".cache/geo_rails/geoclip"

Scorer = Callable[[Path, list[tuple[float, float]]], list[float]]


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


def _ensure_root() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def _submodule(name: str) -> Any:
    """Lazy package import: the eval must import before ROOT is on sys.path."""
    _ensure_root()
    return importlib.import_module(f"geo_rails.{name}")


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
    """Baseline gate pick versus the same pick with raw G3 as a tie-break."""
    _ensure_root()
    from geo_rails._detective_gate import _pick

    return _case_result(row, scores, _pick(board, None), _pick(board, None, scores))


def _case_result(
    row: ManifestRow, scores: dict[str, float],
    baseline: Candidate | None, challenger: Candidate | None,
) -> CaseResult:
    return CaseResult(
        id=row.id,
        scores=scores,
        baseline_m=_distance(baseline, row),
        reranked_m=_distance(challenger, row),
        baseline_pin=None if baseline is None else baseline.id,
        reranked_pin=None if challenger is None else challenger.id,
    )


def _sweep_module() -> Any:
    return _submodule("_g3_sweep")


def evaluate_gated(
    row: ManifestRow, board: Board, scores: dict[str, float], config: GateConfig,
) -> CaseResult:
    """Same comparison with the configured priors/margin/separation gate on G3."""
    _ensure_root()
    from geo_rails._detective_gate import _pick

    challenger = _sweep_module().pick_with_gate(board, scores, config)
    return _case_result(row, scores, _pick(board, None), challenger)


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


def _scored_cases(
    rows: Sequence[ManifestRow], runs: Path, scorer: Scorer,
    skipped: list[str],
) -> Iterator[tuple[ManifestRow, Board, dict[str, float]]]:
    """One image encode per case; both the plain and the sweep pass reuse it."""
    for row in rows:
        board = load_board(runs, row.id)
        if not row.image.is_file():
            skipped.append(f"{row.id}: image missing: {row.image}")
            continue
        yield row, board, score_case(row.image, unconfirmed_active(board), scorer)


def run(
    rows: Sequence[ManifestRow], runs: Path, scorer: Scorer,
    config: GateConfig | None = None,
) -> dict[str, Any]:
    report_mod = _submodule("_g3_report")
    results: list[CaseResult] = []
    skipped: list[str] = []
    for row, board, scores in _scored_cases(rows, runs, scorer, skipped):
        if config is None:
            results.append(evaluate(row, board, scores))
        else:
            results.append(evaluate_gated(row, board, scores, config))
    changed = [res for res in results if res.changed]
    return {
        "ok": True,
        "runs": str(runs),
        "cases": len(results),
        "skipped": skipped,
        "baseline": report_mod.summarise([res.baseline_m for res in results]),
        "g3_reranked": report_mod.summarise([res.reranked_m for res in results]),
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


def run_sweep(
    rows: Sequence[ManifestRow], runs: Path, scorer: Scorer,
    configs: Sequence[GateConfig] | None = None,
) -> dict[str, Any]:
    """Score each case once, then tally every gate config against its pin."""
    sweep = _sweep_module()
    _ensure_root()
    from geo_rails._detective_gate import _pick

    grid = list(configs or sweep.sweep_configs())
    tallies = {config: sweep.GateTally(config) for config in grid}
    skipped: list[str] = []
    cases = 0
    for row, board, scores in _scored_cases(rows, runs, scorer, skipped):
        cases += 1
        baseline_m = _distance(_pick(board, None), row)
        for config in grid:
            gated = sweep.pick_with_gate(board, scores, config)
            tallies[config].add(baseline_m, _distance(gated, row))
    return {
        "ok": True,
        "runs": str(runs),
        "cases": cases,
        "skipped": skipped,
        "grid": {"priors_only": list(sweep.PRIORS_ONLY_OPTIONS),
                 "min_margin": list(sweep.MARGIN_OPTIONS),
                 "min_sep_km": list(sweep.SEP_KM_OPTIONS)},
        "sweep": [tally.to_dict() for tally in tallies.values()],
        "rows": [tally.row() for tally in tallies.values()],
        "header": sweep.GateTally(grid[0]).header(),
    }


def _gate_config(args: argparse.Namespace) -> GateConfig | None:
    """None keeps the pre-gate raw-similarity behaviour the eval was written for."""
    explicit = (args.priors_only is not None or args.min_margin is not None
                or args.min_sep_km is not None)
    if not explicit:
        return None
    calibrated = _sweep_module().GateConfig()
    return _sweep_module().GateConfig(
        priors_only=calibrated.priors_only if args.priors_only is None
        else bool(args.priors_only),
        min_margin=calibrated.min_margin if args.min_margin is None
        else float(args.min_margin),
        min_sep_km=calibrated.min_sep_km if args.min_sep_km is None
        else float(args.min_sep_km),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline G3 coordinate rerank eval")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--runs", default=str(DEFAULT_RUNS), help="dir of <case>/board.json")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--ids", default=None)
    parser.add_argument("--out", default=None, help="write the full report here")
    parser.add_argument("--priors-only", action=argparse.BooleanOptionalAction, default=None,
                        help="gate: G3 may only break unproven-pin ties (default on when gating)")
    parser.add_argument("--min-margin", type=float, default=None,
                        help="gate: minimum G3 score gain needed to move the pin")
    parser.add_argument("--min-sep-km", type=float, default=None,
                        help="gate: minimum distance between the two competing pins")
    parser.add_argument("--sweep", action="store_true",
                        help="print the grid over (priors_only, min_margin, min_sep_km)")
    args = parser.parse_args(argv)
    if args.limit < 1:
        raise ValueError("--limit must be >= 1")
    rows = _submodule("_g3_manifest").load_manifest(Path(args.manifest).expanduser())
    if args.ids:
        wanted = [piece.strip() for piece in args.ids.split(",") if piece.strip()]
        by_id = {row.id: row for row in rows}
        rows = [by_id[item] for item in wanted if item in by_id]
        if not rows:
            raise ValueError(f"--ids matched nothing: {args.ids}")
    runs, scorer = Path(args.runs).expanduser(), geoclip_scorer(
        Path(args.weights).expanduser())
    if args.sweep:
        report = run_sweep(rows[: args.limit], runs, scorer)
        if args.out:
            _submodule("_g3_report").atomic_json(Path(args.out).expanduser(), report)
        _submodule("_g3_report").print_sweep(report)
        return 0
    report = run(rows[: args.limit], runs, scorer, _gate_config(args))
    if args.out:
        _submodule("_g3_report").atomic_json(Path(args.out).expanduser(), report)
    _submodule("_g3_report").print_report(report)
    if not args.out:
        print(json.dumps({k: report[k] for k in ("baseline", "g3_reranked", "changed")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
