"""Blind 50-shot global benchmark: offline manifest checks, live run, metrics.

Manifest rows are parsed at the boundary into typed rows.  Metrics are pure, so
the dry-run scores hand-checked fixture geometry without touching the network.
"""

import argparse
import json
import math
import os
import sys
import tempfile
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geo_rails.geo_math import step_along_bearing  # noqa: E402

DEFAULT_MANIFEST = Path("/data/evals/blind_50/manifest.jsonl")
SEED = Path(__file__).with_name("blind_50_seed.jsonl")
STRATA = ("urban_eu", "rural_baltic", "americas", "asia_oceania", "night_offroad")
MAX_IMAGE_BYTES = 25_000_000


@dataclass(frozen=True)
class ManifestRow:
    id: str
    image: str
    gt_lat: float
    gt_lon: float
    tags: tuple[str, ...]
    source: str = ""

@dataclass(frozen=True)
class Prediction:
    id: str
    lat: float | None
    lon: float | None
    tier: str
    steps: int = 0
    cost_usd: float = 0.0
    error: str = ""

@dataclass(frozen=True)
class BenchResult:
    metrics: dict
    predictions: list[Prediction] = field(default_factory=list)


def _text(raw: dict, key: str, where: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: {key} must be non-blank text")
    return value.strip()

def _number(raw: dict, key: str, where: str) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{where}: {key} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{where}: {key} must be finite")
    return number

def _row(raw: object, where: str) -> ManifestRow:
    if not isinstance(raw, dict):
        raise TypeError(f"{where}: manifest row must be an object")
    lat, lon = _number(raw, "gt_lat", where), _number(raw, "gt_lon", where)
    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        raise ValueError(f"{where}: gt lat/lon out of range")
    tags = raw.get("tags")
    if not isinstance(tags, list) or not tags or not all(
            isinstance(tag, str) and tag.strip() for tag in tags):
        raise ValueError(f"{where}: tags must be a non-empty list of strings")
    source = raw.get("source", "")
    if not isinstance(source, str):
        raise TypeError(f"{where}: source must be text")
    return ManifestRow(_text(raw, "id", where), _text(raw, "image", where),
                       lat, lon, tuple(tag.strip() for tag in tags), source.strip())

def load_manifest(path: str | Path) -> list[ManifestRow]:
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"blind manifest missing: {target}")
    rows: list[ManifestRow] = []
    with target.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{target}:{lineno}: {exc}") from exc
            rows.append(_row(payload, f"{target}:{lineno}"))
    if not rows:
        raise ValueError(f"{target}: manifest has no rows")
    ids = [row.id for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{target}: duplicate manifest ids")
    return rows

def validate_strata(rows: list[ManifestRow]) -> None:
    if len(rows) != 50:
        raise ValueError(f"blind manifest must have 50 rows, got {len(rows)}")
    counts = {name: 0 for name in STRATA}
    for row in rows:
        hits = [name for name in STRATA if name in row.tags]
        if len(hits) != 1:
            raise ValueError(f"{row.id}: expected exactly one stratum tag, got {hits}")
        counts[hits[0]] += 1
    bad = {name: count for name, count in counts.items() if count != 10}
    if bad:
        raise ValueError(f"strata must have 10 rows each: {bad}")

def _pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 2) if total else 0.0

def _distance_m(row: ManifestRow, pred: Prediction | None) -> float:
    from geo_rails.geo_math import distance_m
    return math.inf if (pred is None or pred.lat is None or pred.lon is None) else distance_m(row.gt_lat, row.gt_lon, pred.lat, pred.lon)


def _core(pairs: list[tuple[ManifestRow, Prediction | None]]) -> dict:
    from geo_rails.lab_score import precision_ok, rainbolt_index

    distances = [_distance_m(row, pred) for row, pred in pairs]
    located = [value for value in distances if math.isfinite(value)]
    confirmed = false = 0
    for (_row, pred), distance in zip(pairs, distances, strict=True):
        if pred is None or pred.tier != "CONFIRMED":
            continue
        confirmed += 1
        if distance > 250.0:
            false += 1
    steps = [pred.steps for _row, pred in pairs if pred is not None]
    costs = [pred.cost_usd for _row, pred in pairs if pred is not None]
    out = {
        "n": len(pairs), "located": len(located),
        "median_m": round(sorted(located)[len(located) // 2], 1) if located else None,
        "under_100m_pct": _pct(sum(value <= 100.0 for value in distances), len(pairs)),
        "under_1km_pct": _pct(sum(value <= 1000.0 for value in distances), len(pairs)),
        "under_25km_pct": _pct(sum(value <= 25_000.0 for value in distances), len(pairs)),
        "confirmed_pct": _pct(confirmed, len(pairs)),
        "false_confirmed_pct": _pct(false, confirmed),
        "confirmed_precision_pct": _pct(confirmed - false, confirmed),
        "mean_steps": round(sum(steps) / len(steps), 2) if steps else 0.0,
        "mean_cost_usd": round(sum(costs) / len(costs), 6) if costs else 0.0,
    }
    out["rainbolt_index"] = rainbolt_index(out)
    out["precision_ok"] = precision_ok(out)
    return out


def evaluate(rows: list[ManifestRow], predictions: list[Prediction]) -> dict:
    by_id = {pred.id: pred for pred in predictions}
    pairs = [(row, by_id.get(row.id)) for row in rows]
    metrics = _core(pairs)
    tags = sorted({tag for row in rows for tag in row.tags} - set(STRATA))
    metrics["per_tag"] = {
        tag: _core([(row, pred) for row, pred in pairs if tag in row.tags])
        for tag in tags
    }
    metrics["missing_predictions"] = sum(pred is None for _row, pred in pairs)
    return metrics


def _fixture_checks() -> tuple[list[dict], dict]:
    distances, tiers = (50.0, 500.0, 5000.0, 30_000.0), ("CONFIRMED", "RING", "CONFIRMED", "ABSTAIN")
    rows, preds = [], []
    for index, (distance, tier) in enumerate(zip(distances, tiers, strict=True)):
        lat, lon = step_along_bearing(0.0, 0.0, 90.0, distance)
        rows.append(ManifestRow(f"f{index}", "x", 0.0, 0.0, ("urban_eu",)))
        preds.append(Prediction(f"f{index}", lat, lon, tier))
    metrics = evaluate(rows, preds)
    expected = {
        "under_100m_pct": 25.0, "under_1km_pct": 50.0, "under_25km_pct": 75.0,
        "confirmed_pct": 50.0, "false_confirmed_pct": 50.0, "confirmed_precision_pct": 50.0,
    }
    checks = [{"name": f"metric:{key}", "ok": metrics[key] == value} for key, value in expected.items()]
    checks.append({"name": "pct:empty", "ok": _pct(0, 0) == 0.0})
    return checks, metrics

def _sample_predictions(rows: list[ManifestRow]) -> list[Prediction]:
    offsets = (40.0, 650.0, 3000.0, 28_000.0)
    return [
        Prediction(row.id, *step_along_bearing(
            row.gt_lat, row.gt_lon, (index * 37) % 360, offsets[index % 4]),
            "CONFIRMED" if index % 5 == 0 else "RING",
            steps=3 + index % 8, cost_usd=0.001 * (index % 4))
        for index, row in enumerate(rows)
    ]

def dry_run(path: str | Path) -> dict:
    rows = load_manifest(path)
    if len(rows) == 50:
        validate_strata(rows)
    checks, fixture = _fixture_checks()
    checks.append({"name": "manifest:rows", "ok": len(rows) == 50})
    sample = evaluate(rows, _sample_predictions(rows))
    return {"ok": all(check["ok"] for check in checks), "manifest": str(path), "rows": len(rows), "checks": checks, "fixture_metrics": fixture, "sample_metrics": sample}


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False)
    try:
        with handle:
            handle.write(text)
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def build_manifest(seed: str | Path, out: str | Path) -> dict:
    rows = load_manifest(seed)
    validate_strata(rows)
    text = "".join(json.dumps(asdict(row), sort_keys=True) + "\n" for row in rows)
    target = Path(out).expanduser()
    _atomic_text(target, text)
    return {"ok": True, "manifest": str(target), "rows": len(rows)}


def _download(url: str, work: Path, timeout: float) -> Path:
    suffix = Path(url.split("?")[0]).suffix or ".jpg"
    dest = work / f"image{suffix}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = response.read(MAX_IMAGE_BYTES + 1)
    except OSError as exc:
        raise OSError(f"blind image download failed {url}: {exc}") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"blind image too large: {url}")
    handle = tempfile.NamedTemporaryFile(dir=work, suffix=suffix, delete=False)
    try:
        with handle:
            handle.write(data)
        os.replace(handle.name, dest)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise
    return dest


def _materialise(image: str, base: Path, work: Path, timeout: float) -> Path:
    if image.startswith(("http://", "https://")):
        return _download(image, work, timeout)
    path = Path(image).expanduser()
    if not path.is_absolute():
        path = base / path
    if not path.is_file():
        raise FileNotFoundError(f"blind image missing: {path}")
    return path

def _num(val: object) -> float | None:
    return float(val) if isinstance(val, int | float) and not isinstance(val, bool) else None

def _prediction(row: ManifestRow, payload: dict) -> Prediction:
    final = payload.get("final") if isinstance(payload.get("final"), dict) else {}
    steps = payload.get("steps")
    return Prediction(
        row.id, _num(final.get("lat")), _num(final.get("lon")), str(payload.get("tier") or "ABSTAIN"),
        int(steps) if isinstance(steps, int) and not isinstance(steps, bool) else 0,
        _num(payload.get("est_cost_usd")) or 0.0, str(payload.get("error") or ""),
    )

def _run_one(row: ManifestRow, manifest: Path, model: str | None, max_steps: int, timeout: float,
             out_root: Path, resume: bool = False, free_first: bool = True,
             escalate_role: str | None = None, escalate_step: int = 6) -> Prediction:
    from geo_rails.detective import investigate
    work = out_root / row.id
    work.mkdir(parents=True, exist_ok=True)
    saved = work / "investigate.json"
    if resume and saved.is_file():
        return _prediction(row, json.loads(saved.read_text(encoding="utf-8")))
    try:
        image = _materialise(row.image, manifest.parent, work, timeout)
        return _prediction(row, investigate(str(image), str(work), max_steps=max_steps, model_role=model,
                           free_first=free_first, escalate_role=escalate_role, escalate_step=escalate_step))
    except (OSError, ValueError, TypeError, RuntimeError, TimeoutError) as exc:
        print(f"{row.id}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return Prediction(row.id, None, None, "ERROR", error=f"{type(exc).__name__}: {exc}")

def _select_rows(rows: list[ManifestRow], limit: int, ids: str | None) -> list[ManifestRow]:
    if not ids:
        return rows[:limit]
    wanted = list(dict.fromkeys(p.strip() for p in ids.split(",") if p.strip()))
    if not wanted:
        raise ValueError("--ids must contain at least one row id")
    by_id = {row.id: row for row in rows}
    if missing := [item for item in wanted if item not in by_id]:
        raise ValueError(f"unknown --ids: {', '.join(missing)}")
    return [by_id[item] for item in wanted[:limit]]

def run_live(rows: list[ManifestRow], manifest: Path, limit: int, model: str | None,
             max_steps: int, timeout: float, out_root: Path, workers: int = 1,
             resume: bool = False, free_first: bool = True, escalate_role: str | None = None,
             escalate_step: int = 6, ids: str | None = None) -> BenchResult:
    from concurrent.futures import ThreadPoolExecutor
    chosen = _select_rows(rows, limit, ids)
    out_root.mkdir(parents=True, exist_ok=True)
    def run(r: ManifestRow) -> Prediction:
        return _run_one(r, manifest, model, max_steps, timeout, out_root,
                        resume, free_first, escalate_role, escalate_step)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return BenchResult(evaluate(chosen, preds := list(pool.map(run, chosen))), preds)
    preds = [run(r) for r in chosen]
    return BenchResult(evaluate(chosen, preds), preds)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--manifest", {"default": str(DEFAULT_MANIFEST)}), ("--seed", {"default": str(SEED)}),
        ("--dry-run", {"action": "store_true"}), ("--build-manifest", {"action": "store_true"}),
        ("--live", {"action": "store_true"}), ("--limit", {"type": int, "default": 50}),
        ("--ids", {"default": None}), ("--model", {"default": None}),
        ("--max-steps", {"type": int, "default": 15}), ("--timeout", {"type": float, "default": 60.0}),
        ("--out-root", {"default": "/data/evals/blind_50/runs"}), ("--workers", {"type": int, "default": 1}),
        ("--resume", {"action": "store_true"}), ("--no-free-first", {"action": "store_true"}),
        ("--escalate-role", {"default": None}), ("--escalate-step", {"type": int, "default": 6}),
    ):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    if args.build_manifest:
        result = build_manifest(args.seed, args.manifest)
    elif args.dry_run:
        result = dry_run(args.manifest)
    elif args.live:
        if not 1 <= args.limit <= 50:
            raise ValueError("--limit must be in 1..50")
        bench = run_live(
            load_manifest(args.manifest), Path(args.manifest).expanduser(), args.limit,
            args.model, args.max_steps, args.timeout, Path(args.out_root).expanduser(),
            max(1, args.workers), args.resume, not args.no_free_first,
            args.escalate_role, args.escalate_step, args.ids)
        result = {"ok": True, "limit": len(bench.predictions), "metrics": bench.metrics, "predictions": [asdict(p) for p in bench.predictions]}
    else:
        parser.print_help()
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("ok") else 1

if __name__ == "__main__":
    raise SystemExit(main())
