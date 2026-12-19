"""Zero-cost deterministic replay over saved detective runs and miss boards."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geo_rails._detective_gate import enforce_proof_gate, with_intake_ocr  # noqa: E402
from geo_rails._detective_tools_base import ToolContext  # noqa: E402
from geo_rails._spot_snap import maybe_spot_snap  # noqa: E402
from geo_rails.board import Board  # noqa: E402
from geo_rails.geo_math import distance_m  # noqa: E402
from geo_rails.lab_score import compare_scores  # noqa: E402
from scripts.eval_blind import (  # noqa: E402
    DEFAULT_MANIFEST,
    ManifestRow,
    Prediction,
    evaluate,
    load_manifest,
)


def _baseline_pred(row: ManifestRow, doc: dict[str, Any]) -> Prediction:
    final = doc.get("final") if isinstance(doc.get("final"), dict) else {}
    return Prediction(
        row.id,
        float(final["lat"]) if isinstance(final.get("lat"), int | float) else None,
        float(final["lon"]) if isinstance(final.get("lon"), int | float) else None,
        str(doc.get("tier") or "ABSTAIN"),
        int(doc.get("steps") or 0),
        float(doc.get("est_cost_usd") or 0.0),
    )


def _proposal_from_trace(trace: list[dict[str, Any]]) -> tuple[str | None, str]:
    for entry in reversed(trace):
        if entry.get("action") == "finish" and isinstance(entry.get("result"), dict):
            res = entry["result"]
            cid = res.get("candidate_id")
            return (cid if isinstance(cid, str) else None), str(res.get("proposed_tier") or "ABSTAIN")
    return None, "RING"


def _replay_one(
    row: ManifestRow, run_dir: Path, *, live_snap: bool = False,
) -> tuple[Prediction, Prediction] | None:
    inv_path = run_dir / "investigate.json"
    board_path = run_dir / "board.json"
    if not inv_path.is_file() or not board_path.is_file():
        return None
    doc = json.loads(inv_path.read_text(encoding="utf-8"))
    board = Board(board_path)
    trace = [dict(t) for t in doc.get("trace") or () if isinstance(t, dict)]
    proposed_id, tier = _proposal_from_trace(trace)
    if live_snap:
        query_path = Path((doc.get("media") or {}).get("query_image") or "")
        if query_path.is_file():
            ctx = ToolContext(query_path, run_dir, board)
            snap = maybe_spot_snap(board, trace, ctx, proposed_id, tier)
            if snap.get("locked") and isinstance(snap.get("candidate_id"), str):
                proposed_id, tier = snap["candidate_id"], "CONFIRMED"
    gate = enforce_proof_gate(board, with_intake_ocr(trace, doc.get("intake")), proposed_id, tier)
    after = Prediction(
        row.id,
        float(gate["lat"]) if isinstance(gate.get("lat"), int | float) else None,
        float(gate["lon"]) if isinstance(gate.get("lon"), int | float) else None,
        str(gate.get("tier") or "ABSTAIN"),
        int(doc.get("steps") or 0),
        0.0,
    )
    return _baseline_pred(row, doc), after


def replay_runs(
    manifest_path: Path, runs_root: Path, *, live_snap: bool = False,
) -> dict[str, Any]:
    rows = load_manifest(manifest_path)
    selected_rows: list[ManifestRow] = []
    before_preds: list[Prediction] = []
    after_preds: list[Prediction] = []
    deltas: list[dict[str, Any]] = []
    for row in rows:
        pair = _replay_one(row, runs_root / row.id, live_snap=live_snap)
        if pair is None:
            continue
        b_pred, a_pred = pair
        selected_rows.append(row)
        before_preds.append(b_pred)
        after_preds.append(a_pred)
        b_err = distance_m(row.gt_lat, row.gt_lon, b_pred.lat, b_pred.lon) if b_pred.lat is not None else 2e7
        a_err = distance_m(row.gt_lat, row.gt_lon, a_pred.lat, a_pred.lon) if a_pred.lat is not None else 2e7
        if abs(b_err - a_err) >= 5.0 or b_pred.tier != a_pred.tier:
            deltas.append({
                "id": row.id,
                "before_m": round(b_err, 1),
                "after_m": round(a_err, 1),
                "before_tier": b_pred.tier,
                "after_tier": a_pred.tier,
            })
    before_m = evaluate(selected_rows, before_preds) if selected_rows else {}
    after_m = evaluate(selected_rows, after_preds) if selected_rows else {}
    verdict = asdict(compare_scores(before_m, after_m, min_delta=0.0)) if selected_rows else {}
    return {
        "ok": bool(selected_rows),
        "replayed": len(selected_rows),
        "before_metrics": before_m,
        "after_metrics": after_m,
        "verdict": verdict,
        "changed_pins": deltas,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--live-snap", action="store_true")
    args = parser.parse_args()
    out = replay_runs(args.manifest.expanduser(), args.runs_root.expanduser(), live_snap=args.live_snap)
    print(json.dumps(out, indent=2, sort_keys=True, default=str))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
