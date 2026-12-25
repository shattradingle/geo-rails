"""One-command offline replay scorecard for a saved case or predictions file.

No model calls, no network access, and provider credentials are stripped while
the replay runs.  Reads saved runs / prediction JSON only; writes a JSON
scorecard and a human-readable summary into the chosen output directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import eval_blind, replay_lab  # noqa: E402

DEFAULT_BLIND_MANIFEST = (
    Path(os.environ.get("GEO_RAILS_DATA_DIR", "./data")).expanduser()
    / "evals/blind_50/manifest.jsonl"
)
_CREDENTIAL_SUFFIXES = ("_API_KEY", "_API_TOKEN", "_ACCESS_TOKEN")


@contextmanager
def no_credentials() -> Iterator[None]:
    """Temporarily remove provider credentials so offline replay cannot use them."""
    saved = {
        key: value
        for key, value in os.environ.items()
        if key.endswith(_CREDENTIAL_SUFFIXES)
    }
    for key in saved:
        os.environ.pop(key, None)
    try:
        yield
    finally:
        os.environ.update(saved)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"corrupt {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"corrupt {label} {path}: expected a JSON object")
    return payload


def _validate_case(case_dir: Path, manifest_path: Path) -> tuple[str, Path]:
    if not case_dir.is_dir():
        raise FileNotFoundError(f"missing saved case directory: {case_dir}")
    _load_json(case_dir / "investigate.json", "investigate.json")
    _load_json(case_dir / "board.json", "board.json")
    rows = eval_blind.load_manifest(manifest_path)
    row_id = case_dir.name
    if not any(row.id == row_id for row in rows):
        raise ValueError(f"case id {row_id!r} not found in manifest {manifest_path}")
    return row_id, manifest_path


def _replay_case(case_dir: Path, manifest_path: Path) -> dict[str, Any]:
    row_id, manifest_path = _validate_case(case_dir, manifest_path)
    rows = [row for row in eval_blind.load_manifest(manifest_path) if row.id == row_id]
    with tempfile.TemporaryDirectory(prefix="geo-replay-") as temp:
        single_manifest = Path(temp) / "manifest.jsonl"
        single_manifest.write_text(
            "".join(json.dumps({"id": row.id, "image": row.image,
                                "gt_lat": row.gt_lat, "gt_lon": row.gt_lon,
                                "tags": list(row.tags), "source": row.source}) + "\n"
                    for row in rows),
            encoding="utf-8",
        )
        result = replay_lab.replay_runs(single_manifest, case_dir.parent, live_snap=False)
    if not result.get("ok") or result.get("replayed") != 1:
        raise ValueError(f"could not replay saved case {case_dir} (missing board/investigate trace?)")
    return {
        "ok": True,
        "mode": "case",
        "case": str(case_dir),
        "manifest": str(manifest_path),
        "id": row_id,
        **result,
    }


def _rescore_predictions(predictions_path: Path, manifest_path: Path) -> dict[str, Any]:
    result = eval_blind.rescore_report(manifest_path, predictions_path)
    return {
        "ok": bool(result.get("ok")),
        "mode": "predictions",
        "predictions": str(predictions_path),
        **result,
    }


def _metric_line(metrics: dict[str, Any]) -> str:
    precision = metrics.get("confirmed_precision_pct")
    precision_text = "n/a" if precision is None else f"{precision:.1f}%"
    median = metrics.get("median_m")
    median_text = "n/a" if median is None else f"{median:.1f} m"
    return (
        f"rows={metrics.get('n', 0)} usable={metrics.get('usable_count', 0)} "
        f"({metrics.get('usable_pct', 0.0):.1f}%), "
        f"<100m={metrics.get('under_100m_pct', 0.0):.1f}%, "
        f"<1km={metrics.get('under_1km_pct', 0.0):.1f}%, "
        f"<25km={metrics.get('under_25km_pct', 0.0):.1f}%, "
        f"CONFIRMED={metrics.get('confirmed_count', 0)} prec={precision_text}, "
        f"median={median_text}, Rainbolt={metrics.get('rainbolt_index', 0.0):.1f}"
    )


def render_summary(scorecard: dict[str, Any]) -> str:
    lines = ["# Geo Rails replay scorecard", ""]
    if scorecard.get("mode") == "case":
        lines += [
            f"**Saved case:** `{scorecard.get('id')}` ({scorecard.get('case')})",
            f"**Manifest:** `{scorecard.get('manifest')}`",
            "",
            f"- Before proof gate: {_metric_line(scorecard.get('before_metrics', {}))}",
            f"- After proof gate:  {_metric_line(scorecard.get('after_metrics', {}))}",
            f"- Verdict: {json.dumps(scorecard.get('verdict', {}), sort_keys=True)}",
            "",
        ]
        changed = scorecard.get("changed_pins") or []
        if changed:
            lines.append(f"Changed pins ({len(changed)}):")
            for item in changed:
                lines.append(
                    f"- `{item.get('id')}`: {item.get('before_tier')} -> {item.get('after_tier')}, "
                    f"{item.get('before_m')} m -> {item.get('after_m')} m"
                )
        else:
            lines.append("Changed pins: none")
    else:
        lines += [
            f"**Predictions:** `{scorecard.get('predictions')}`",
            f"**Manifest:** `{scorecard.get('manifest')}`",
            f"**Scored rows:** {scorecard.get('scored_rows', 0)}",
            "",
            f"- {_metric_line(scorecard.get('metrics', {}))}",
        ]
    lines.append("")
    lines.append("Offline replay only: no model calls, no network, provider credentials stripped.")
    return "\n".join(lines) + "\n"


def _write_outputs(out_dir: Path, scorecard: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(scorecard, indent=2, sort_keys=True, default=str) + "\n"
    summary = render_summary(scorecard)
    for name, text in (("scorecard.json", payload), ("summary.md", summary)):
        target = out_dir / name
        temp = target.with_name(target.name + ".tmp")
        temp.write_text(text, encoding="utf-8")
        temp.replace(target)


def run(case_dir: Path | None, predictions_path: Path | None,
        manifest_path: Path, out_dir: Path) -> dict[str, Any]:
    if (case_dir is None) == (predictions_path is None):
        raise ValueError("provide exactly one of --case or --predictions")
    with no_credentials():
        if case_dir is not None:
            scorecard = _replay_case(case_dir.expanduser(), manifest_path.expanduser())
        else:
            assert predictions_path is not None
            scorecard = _rescore_predictions(predictions_path.expanduser(), manifest_path.expanduser())
    _write_outputs(out_dir.expanduser(), scorecard)
    return scorecard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", type=Path, help="saved case directory (investigate.json + board.json)")
    source.add_argument("--predictions", type=Path, help="saved predictions/report JSON with a predictions list")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_BLIND_MANIFEST)
    parser.add_argument("--out", type=Path, default=Path("replay-out"))
    args = parser.parse_args(argv)
    try:
        scorecard = run(args.case, args.predictions, args.manifest, args.out)
    except (OSError, ValueError, TypeError) as exc:
        print(f"replay_demo: error: {exc}", file=sys.stderr)
        return 2
    print(render_summary(scorecard), end="")
    print(f"\nWrote {args.out / 'scorecard.json'} and {args.out / 'summary.md'}")
    return 0 if scorecard.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
