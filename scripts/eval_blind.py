"""Blind 50-shot global benchmark: offline manifest checks, live run, metrics.

Manifest rows are parsed at the boundary into typed rows.  Metrics are pure, so
the dry-run scores hand-checked fixture geometry without touching the network.
"""

import argparse
import json
import math
import os
import statistics
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geo_rails.geo_math import step_along_bearing  # noqa: E402


def _download(url: str, work: Path, timeout: float) -> Path:
    """Compat shim: the SSRF-guarded downloader now lives in scripts._blind_io."""
    from scripts._blind_io import download_image

    return download_image(url, work, timeout)


DATA_DIR = Path(os.environ.get("GEO_RAILS_DATA_DIR", "./data")).expanduser()
DEFAULT_MANIFEST = DATA_DIR / "evals/blind_50/manifest.jsonl"
DEFAULT_OUT_ROOT = DATA_DIR / "evals/blind_50/runs"
SEED = Path(__file__).with_name("blind_50_seed.jsonl")
STRATA = ("urban_eu", "rural_baltic", "americas", "asia_oceania", "night_offroad")
USABLE_TIERS = frozenset({"CONFIRMED", "RING"})
WILSON_Z_95 = 1.959963984540054
SMALL_SAMPLE_CONFIRMED = 30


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
    proposed_tier: str = "ABSTAIN"
    proposed_lat: float | None = None
    proposed_lon: float | None = None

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

def _unique_fields(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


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
                payload = json.loads(line, object_pairs_hook=_unique_fields)
            except ValueError as exc:
                raise ValueError(f"{target}:{lineno}: {exc}") from exc
            rows.append(_row(payload, f"{target}:{lineno}"))
    if not rows:
        raise ValueError(f"{target}: manifest has no rows")
    ids = [row.id for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{target}: duplicate manifest ids")
    return rows

def validate_strata(
    rows: list[ManifestRow],
    *,
    expected_rows: int | None = 50,
    per_stratum: int | None = 10,
) -> None:
    if expected_rows is not None and len(rows) != expected_rows:
        raise ValueError(f"blind manifest must have {expected_rows} rows, got {len(rows)}")
    counts = {name: 0 for name in STRATA}
    for row in rows:
        hits = [name for name in STRATA if name in row.tags]
        if len(hits) != 1:
            raise ValueError(f"{row.id}: expected exactly one stratum tag, got {hits}")
        counts[hits[0]] += 1
    if per_stratum is not None:
        bad = {name: count for name, count in counts.items() if count != per_stratum}
        if bad:
            raise ValueError(f"strata must have {per_stratum} rows each: {bad}")

def _pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 2) if total else 0.0

def wilson_ci95(
    k: int, n: int, z: float = WILSON_Z_95
) -> tuple[float | None, float | None]:
    """95% Wilson score interval as (low_pct, high_pct), null when n is zero."""
    if n <= 0:
        return None, None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (
        z * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n))) / denom
    )
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return round(low * 100.0, 2), round(high * 100.0, 2)

# Alias for callers/fixture checks that use the private-style helper name.
_wilson_ci95 = wilson_ci95

def _has_coords(pred: Prediction | None) -> bool:
    return (
        pred is not None
        and type(pred.lat) in (int, float) and -90 <= pred.lat <= 90
        and type(pred.lon) in (int, float) and -180 <= pred.lon <= 180
    )

def _is_usable(pred: Prediction | None) -> bool:
    return pred is not None and not pred.error and pred.tier in USABLE_TIERS and _has_coords(pred)

def _distance_m(row: ManifestRow, pred: Prediction | None) -> float:
    from geo_rails.geo_math import distance_m
    if not _is_usable(pred) or pred is None or pred.lat is None or pred.lon is None:
        return math.inf
    return distance_m(row.gt_lat, row.gt_lon, pred.lat, pred.lon)


def _tier_counts(pairs: list[tuple[ManifestRow, Prediction | None]], distances: list[float]) -> dict[str, int]:
    raw_coords = ring = abstain = abstain_with_coords = errors = confirmed = false = 0
    for (_row, pred), distance in zip(pairs, distances, strict=True):
        if pred is None:
            continue
        has_coord = _has_coords(pred)
        raw_coords += int(has_coord)
        if pred.error or pred.tier not in USABLE_TIERS | {"ABSTAIN"} or (
            pred.tier in USABLE_TIERS and not has_coord
        ):
            errors += 1
        if pred.tier == "CONFIRMED":
            confirmed += 1
            false += int(distance > 250.0)
        elif pred.tier == "RING":
            ring += int(_is_usable(pred))
        elif pred.tier == "ABSTAIN":
            abstain += 1
            abstain_with_coords += int(has_coord)
    return {
        "raw_coord_count": raw_coords,
        "ring_count": ring,
        "abstain_count": abstain,
        "abstain_with_coords_count": abstain_with_coords,
        "error_count": errors,
        "confirmed_count": confirmed,
        "confirmed_within_250m_count": confirmed - false,
        "false_confirmed_count": false,
    }


def _core(pairs: list[tuple[ManifestRow, Prediction | None]]) -> dict:
    from geo_rails.lab_score import precision_ok, rainbolt_index

    n = len(pairs)
    distances = [_distance_m(row, pred) for row, pred in pairs]
    usable = [value for value in distances if math.isfinite(value)]
    counts = _tier_counts(pairs, distances)
    confirmed = counts["confirmed_count"]
    false = counts["false_confirmed_count"]
    hits = sum(
        pred is not None and pred.tier == "CONFIRMED" and dist <= 100
        for (_, pred), dist in zip(pairs, distances, strict=True)
    )
    ci_low, ci_high = wilson_ci95(hits, confirmed)
    # Misses stay at +infinity. Represent an infinite median explicitly in JSON.
    median = statistics.median(distances) if distances else None
    sample_warning = confirmed < SMALL_SAMPLE_CONFIRMED
    u100 = sum(value <= 100.0 for value in distances)
    u1k = sum(value <= 1000.0 for value in distances)
    u25k = sum(value <= 25_000.0 for value in distances)
    u200k = sum(value <= 200_000.0 for value in distances)
    steps = [pred.steps for _row, pred in pairs if pred is not None]
    costs = [pred.cost_usd for _row, pred in pairs if pred is not None]
    out: dict[str, Any] = {
        "n": n,
        "located": len(usable),
        "usable_count": len(usable),
        "usable_pct": _pct(len(usable), n),
        **counts,
        "abstain_pct": _pct(counts["abstain_count"], n),
        "median_m": median if median is not None and math.isfinite(median) else None,
        "median_infinite": median == math.inf,
        "usable_median_m": statistics.median(usable) if usable else None,
        "under_200km_count": u200k,
        "under_200km_pct": _pct(u200k, n),
        "under_100m_count": u100,
        "under_1km_count": u1k,
        "under_25km_count": u25k,
        "under_100m_pct": _pct(u100, n),
        "under_1km_pct": _pct(u1k, n),
        "under_25km_pct": _pct(u25k, n),
        "confirmed_pct": _pct(confirmed, n),
        "false_confirmed_pct": _pct(false, confirmed) if confirmed else None,
        "confirmed_within_100m_count": hits,
        "confirmed_precision_pct": _pct(hits, confirmed) if confirmed else None,
        "confirmed_precision_ci95_low_pct": ci_low,
        "confirmed_precision_ci95_high_pct": ci_high,
        "sample_warning": sample_warning,
        "mean_steps": round(sum(steps) / len(steps), 2) if steps else 0.0,
        "mean_cost_usd": round(sum(costs) / len(costs), 6) if costs else 0.0,
    }
    out["rainbolt_index"] = rainbolt_index(out)
    out["precision_ok"] = precision_ok(out)
    return out


def _is_same_provider_source(source: str) -> bool:
    low = (source or "").strip().lower()
    return any(tok in low for tok in ("panoramax", "gsv", "streetview", "mapillary", "kartaview", "lookaround", "streetside"))


def _source_summary(pairs: list[tuple[ManifestRow, Prediction | None]]) -> tuple[dict[str, dict[str, int]], float]:
    by_source: dict[str, dict[str, int]] = {}
    same_prov = 0
    for row, pred in pairs:
        src = row.source or "unknown"
        bucket = by_source.setdefault(src, {"n": 0, "confirmed": 0, "ring": 0, "abstain": 0, "under_100m": 0})
        bucket["n"] += 1
        if _is_same_provider_source(src):
            same_prov += 1
        if pred is None:
            continue
        if pred.tier == "CONFIRMED":
            bucket["confirmed"] += 1
        elif pred.tier == "RING":
            bucket["ring"] += 1
        elif pred.tier == "ABSTAIN":
            bucket["abstain"] += 1
        if _distance_m(row, pred) <= 100.0:
            bucket["under_100m"] += 1
    return by_source, _pct(same_prov, len(pairs))


def evaluate(rows: list[ManifestRow], predictions: list[Prediction]) -> dict:
    ids = {row.id for row in rows}
    if len(ids) != len(rows):
        raise ValueError("duplicate manifest ids")
    by_id = {pred.id: pred for pred in predictions}
    if len(by_id) != len(predictions):
        raise ValueError("duplicate prediction IDs")
    if extra := by_id.keys() - ids:
        raise ValueError(f"report predictions missing from manifest: {', '.join(sorted(extra))}")
    pairs = [(row, by_id.get(row.id)) for row in rows]
    metrics = _core(pairs)
    metrics["verification"] = "UNVERIFIED"
    tags = sorted({tag for row in rows for tag in row.tags} - set(STRATA))
    metrics["per_tag"] = {
        tag: _core([(row, pred) for row, pred in pairs if tag in row.tags])
        for tag in tags
    }
    by_source, same_prov_pct = _source_summary(pairs)
    metrics["by_source"] = by_source
    metrics["same_provider_share_pct"] = same_prov_pct
    metrics["missing_predictions"] = sum(pred is None for _row, pred in pairs)
    return metrics


def _max_match_sim(result: dict[str, Any]) -> float:
    sim = _num(result.get("vpr_sim"))
    if sim is not None:
        return sim
    ranking = result.get("ranking")
    if isinstance(ranking, list) and ranking and isinstance(ranking[0], dict):
        return _num(ranking[0].get("dinov2_sim")) or 0.0
    return 0.0


def _finish_failure(trace: object) -> str:
    if not isinstance(trace, list):
        return "timeout_no_finish"
    # A blocked premature abstention is a failed tool call, not a locked answer.
    finishes = [t for t in trace if isinstance(t, dict) and t.get("action") == "finish"
                and t.get("ok") is not False]
    if len(finishes) > 1:
        return "duplicate_finish"
    if not finishes or finishes[0].get("ok") is not True:
        return "timeout_no_finish"
    result = finishes[0].get("result")
    if (not isinstance(result, dict) or result.get("finished") is not True
            or result.get("ok", True) is not True or result.get("error")):
        return "invalid_finish"
    return ""


def _audit_trace_failures(trace: list[Any], tool_fails: Any) -> tuple[int, int, bool]:
    match_abstain = match_self_err = 0
    for t in trace:
        if not isinstance(t, dict):
            continue
        act = str(t.get("action") or "unknown")
        if t.get("ok"):
            continue
        res = t.get("result") or {}
        if act == "match":
            err_txt = str(res.get("error") or "")
            if res.get("decision") == "ABSTAIN" and not err_txt:
                match_abstain += 1
            elif "query_image" in err_txt:
                match_self_err += 1
        tool_fails[act] += 1
    return match_abstain, match_self_err, bool(_finish_failure(trace))


def _audit_confirmed_case(trace: list[Any], fcid: Any) -> tuple[bool, bool]:
    mc = [
        t for t in trace
        if isinstance(t, dict) and t.get("action") == "match"
        and (t.get("args") or {}).get("candidate_id") == fcid
    ]
    no_match = not mc
    same_img = any(
        (t.get("result") or {}).get("same_image_match") is True
        or _max_match_sim(t.get("result") or {}) >= 0.97
        for t in mc
    )
    return no_match, same_img


def _outcome(pred: Prediction, nearest: float, raw_error: float, radius: int) -> str:
    """Classify each saved case once, including fallback pins withheld by the gate."""
    if _is_usable(pred) and raw_error <= radius:
        return "usable_hit"
    if nearest > radius:
        return "no_nearby_candidate"
    if raw_error > radius:
        return "selection_miss"
    if pred.tier == "ABSTAIN":
        return "nearby_abstention"
    if pred.error == "timeout_no_finish":
        return "nearby_unfinished"
    return "nearby_invalid"


def _saved_investigations(rd: Path, by_id: dict[str, ManifestRow]):
    for child in sorted(rd.iterdir()):
        inv_p = child / "investigate.json"
        if not inv_p.is_file():
            continue
        if child.name not in by_id:
            raise ValueError(f"unexpected case in runs directory: {child.name}")
        yield child, json.loads(inv_p.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)


def audit_runs_dir(manifest_path: str | Path, runs_dir: str | Path) -> dict[str, Any]:
    """Audit saved investigate.json traces for Lens usage, self-matches, timeouts & gate drift."""
    from collections import Counter

    from geo_rails._detective_gate import enforce_proof_gate, with_intake_ocr
    from geo_rails.board import Board
    from geo_rails.geo_math import distance_m

    by_id = {row.id: row for row in load_manifest(manifest_path)}
    rd = Path(runs_dir).expanduser()
    if not rd.is_dir():
        raise FileNotFoundError(f"runs dir missing: {rd}")

    models: Counter[str] = Counter()
    tool_fails: Counter[str] = Counter()
    match_abstain = match_self_err = no_finish = 0
    lens_used = lens_ok = conf_lens_ok = conf_total = conf_no_match = same_img_conf = seen = 0
    radii = (100, 1000, 25000, 200000)
    candidates = dict.fromkeys(radii, 0)
    usable = dict.fromkeys(radii, 0)
    boards = 0
    losses = {radius: Counter() for radius in radii}
    saved_preds = []
    attempts: Counter[str] = Counter()
    gate_drift: list[dict[str, Any]] = []
    for child, inv in _saved_investigations(rd, by_id):
        seen += 1
        models[str(inv.get("model_used") or "unknown")] += 1
        rev = (inv.get("intake") or {}).get("reverse") or {}
        rev_used = bool(rev) and not bool(rev.get("skipped"))
        rev_ok = rev_used and bool(rev.get("ok"))
        lens_used += int(rev_used)
        lens_ok += int(rev_ok)
        trace = inv.get("trace") or []
        attempts.update(str(t.get("action")) for t in trace if isinstance(t, dict))
        truth = by_id[child.name]
        pred = _prediction(truth, inv)
        saved_preds.append(pred)
        raw_error = distance_m(truth.gt_lat, truth.gt_lon, pred.lat, pred.lon) if _has_coords(pred) else math.inf
        for radius in radii:
            usable[radius] += int(_is_usable(pred) and raw_error <= radius)
        ma, ms, nf = _audit_trace_failures(trace, tool_fails)
        match_abstain += ma
        match_self_err += ms
        no_finish += int(nf)
        tier = str(inv.get("tier") or "ABSTAIN")
        fcid = (inv.get("final") or {}).get("candidate_id")
        if tier == "CONFIRMED":
            conf_total += 1
            conf_lens_ok += int(rev_ok)
            nm, si = _audit_confirmed_case(trace, fcid)
            conf_no_match += int(nm)
            same_img_conf += int(si)
        board_p = child / "board.json"
        if board_p.is_file():
            board = Board(board_p)
            boards += 1
            nearest = min((distance_m(truth.gt_lat, truth.gt_lon, c.lat, c.lon)
                           for c in board.candidates.values()), default=float("inf"))
            for radius in radii:
                candidates[radius] += int(nearest <= radius)
                losses[radius][_outcome(pred, nearest, raw_error, radius)] += 1
            replayed = enforce_proof_gate(board, with_intake_ocr(trace, inv.get("intake")), fcid, str(inv.get("proposed_tier") or "ABSTAIN"))
            if replayed["tier"] != tier:
                gate_drift.append({"id": child.name, "saved_tier": tier, "current_gate_tier": replayed["tier"], "reason": replayed["reasons"][0]})
    for counts in losses.values():
        counts["missing_case"] = len(by_id) - seen
        counts["missing_board"] = seen - boards
    return {
        "ok": (boards == len(by_id) and not gate_drift and not same_img_conf
               and not conf_no_match and not no_finish and not any(p.error for p in saved_preds)),
        "verification": "UNVERIFIED",
        "manifest": str(Path(manifest_path).expanduser()),
        "runs_dir": str(rd),
        "saved_metrics": evaluate(list(by_id.values()), saved_preds),
        "outcomes_by_radius_m": losses,
        "cases_audited": seen,
        "missing_cases": len(by_id) - seen,
        "missing_boards": seen - boards,
        "candidate_within_m": candidates,
        "saved_usable_within_m": usable,
        "tool_attempt_counts": dict(attempts),
        "models_used": dict(models),
        "lens_used_count": lens_used,
        "lens_ok_count": lens_ok,
        "confirmed_count": conf_total,
        "confirmed_with_lens_ok_count": conf_lens_ok,
        "confirmed_without_match_count": conf_no_match,
        "same_image_match_confirmed_count": same_img_conf,
        "no_finish_timeout_count": no_finish,
        "match_abstain_calls": match_abstain,
        "match_self_query_errors": match_self_err,
        "tool_fail_counts": dict(tool_fails.most_common(12)),
        "gate_replay_drift_count": len(gate_drift),
        "gate_replay_drift": gate_drift,
    }


def _fixture_checks() -> tuple[list[dict], dict]:
    distances, tiers = (50.0, 500.0, 5000.0, 30_000.0), ("CONFIRMED", "RING", "CONFIRMED", "ABSTAIN")
    rows, preds = [], []
    for index, (distance, tier) in enumerate(zip(distances, tiers, strict=True)):
        lat, lon = step_along_bearing(0.0, 0.0, 90.0, distance)
        rows.append(ManifestRow(f"f{index}", "x", 0.0, 0.0, ("urban_eu",)))
        preds.append(Prediction(f"f{index}", lat, lon, tier))
    metrics = evaluate(rows, preds)
    abstain_lat, abstain_lon = step_along_bearing(0.0, 0.0, 90.0, 10.0)
    abstain_only = evaluate(
        [ManifestRow("a0", "x", 0.0, 0.0, ("urban_eu",))],
        [Prediction("a0", abstain_lat, abstain_lon, "ABSTAIN")],
    )
    expected = {
        "located": 3, "usable_count": 3, "raw_coord_count": 4,
        "abstain_count": 1, "abstain_with_coords_count": 1,
        "under_100m_pct": 25.0, "under_1km_pct": 50.0, "under_25km_pct": 75.0,
        "confirmed_pct": 50.0, "false_confirmed_pct": 50.0, "confirmed_precision_pct": 50.0,
        "confirmed_precision_ci95_low_pct": 9.45,
        "confirmed_precision_ci95_high_pct": 90.55,
        "sample_warning": True,
    }
    checks = [{"name": f"metric:{k}", "ok": metrics[k] == v} for k, v in expected.items()]
    checks.extend([
        {"name": "abstain:not_usable", "ok": abstain_only["usable_count"] == 0 and abstain_only["raw_coord_count"] == 1 and abstain_only["under_100m_pct"] == 0.0},
        {"name": "precision:zero_confirmed_none", "ok": abstain_only["confirmed_count"] == 0 and abstain_only["confirmed_precision_pct"] is None and abstain_only["false_confirmed_pct"] is None and abstain_only["confirmed_precision_ci95_low_pct"] is None and abstain_only["confirmed_precision_ci95_high_pct"] is None and abstain_only["sample_warning"] is True},
        {"name": "wilson:3of3", "ok": wilson_ci95(3, 3) == (43.85, 100.0)},
        {"name": "wilson:10of11", "ok": wilson_ci95(10, 11) == (62.26, 98.38)},
        {"name": "wilson:zero", "ok": wilson_ci95(0, 0) == (None, None)},
        {"name": "pct:empty", "ok": _pct(0, 0) == 0.0},
    ])
    return checks, metrics

def _sample_predictions(rows: list[ManifestRow]) -> list[Prediction]:
    offsets = (40.0, 650.0, 3000.0, 28_000.0)
    return [
        Prediction(row.id, *step_along_bearing(row.gt_lat, row.gt_lon, (index * 37) % 360, offsets[index % 4]),
                   "CONFIRMED" if index % 5 == 0 else "RING", steps=3 + index % 8, cost_usd=0.001 * (index % 4))
        for index, row in enumerate(rows)
    ]

def dry_run(path: str | Path) -> dict:
    rows = load_manifest(path)
    validate_strata(rows, expected_rows=None, per_stratum=None)
    checks, fixture = _fixture_checks()
    checks.append({"name": "manifest:rows", "ok": len(rows) > 0})
    return {"ok": all(c["ok"] for c in checks), "manifest": str(path), "rows": len(rows), "checks": checks, "fixture_metrics": fixture, "sample_metrics": evaluate(rows, _sample_predictions(rows))}

def build_manifest(seed: str | Path, out: str | Path) -> dict:
    from scripts._blind_io import _atomic_text

    rows = load_manifest(seed)
    validate_strata(rows)
    text = "".join(json.dumps(asdict(row), sort_keys=True) + "\n" for row in rows)
    target = Path(out).expanduser()
    _atomic_text(target, text)
    return {"ok": True, "manifest": str(target), "rows": len(rows)}


def _num(val: object) -> float | None:
    if type(val) not in (int, float):
        return None
    try:
        return float(val)
    except OverflowError:
        return None

def _failure(payload: dict) -> str:
    if payload.get("error"):
        return str(payload["error"])
    for flag in ("timed_out", "timeout_no_finish", "budget_exhausted", "early_failure"):
        if payload.get(flag):
            return flag
    # Flat prediction exports carry flags. Raw investigations also carry the tool trace.
    if "trace" in payload or "final" in payload:
        return _finish_failure(payload.get("trace"))
    return ""


def _prediction(row: ManifestRow, payload: dict) -> Prediction:
    final = payload.get("final") if isinstance(payload.get("final"), dict) else {}
    steps = payload.get("steps")
    return Prediction(
        row.id, _num(final.get("lat")), _num(final.get("lon")), str(payload.get("tier") or "ABSTAIN"),
        int(steps) if isinstance(steps, int) and not isinstance(steps, bool) else 0,
        _num(payload.get("est_cost_usd")) or 0.0, _failure(payload),
    )

@dataclass(frozen=True)
class LiveOptions:
    model: str | None = None
    max_steps: int = 15
    timeout: float = 60.0
    out_root: Path = DEFAULT_OUT_ROOT
    workers: int = 1
    resume: bool = False
    free_first: bool = True
    escalate_role: str | None = None
    escalate_step: int = 6
    ids: str | None = None
    rollouts: int = 1

def _investigate_row(image: Path, work: Path, opts: LiveOptions) -> dict[str, Any]:
    """Single detective pass, or the Flash ensemble when --rollouts > 1."""
    if opts.rollouts <= 1:
        from geo_rails.detective import investigate
        return investigate(str(image), str(work), max_steps=opts.max_steps,
                           model_role=opts.model, free_first=opts.free_first,
                           escalate_role=opts.escalate_role,
                           escalate_step=opts.escalate_step)
    from geo_rails.multi_rollout import run_multi_rollout
    return run_multi_rollout(
        str(image), out_dir=work, rollouts=opts.rollouts,
        rollout_role=opts.model or "flash", max_steps=opts.max_steps,
        free_first=opts.free_first, escalate_role=opts.escalate_role,
        escalate_step=opts.escalate_step)

def _run_one(row: ManifestRow, manifest: Path, opts: LiveOptions) -> Prediction:
    from scripts._blind_io import _materialise

    work = opts.out_root / row.id
    work.mkdir(parents=True, exist_ok=True)
    saved = work / "investigate.json"
    if opts.resume and saved.is_file():
        return _prediction(row, json.loads(saved.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields))
    try:
        image = _materialise(row.image, manifest.parent, work, opts.timeout)
        return _prediction(row, _investigate_row(image, work, opts))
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

def run_live(rows: list[ManifestRow], manifest: Path, limit: int, opts: LiveOptions) -> BenchResult:
    from concurrent.futures import ThreadPoolExecutor
    chosen = _select_rows(rows, limit, opts.ids)
    opts.out_root.mkdir(parents=True, exist_ok=True)
    if opts.workers > 1:
        with ThreadPoolExecutor(max_workers=opts.workers) as pool:
            preds = list(pool.map(lambda r: _run_one(r, manifest, opts), chosen))
            return BenchResult(evaluate(rows, preds), preds)
    preds = [_run_one(r, manifest, opts) for r in chosen]
    return BenchResult(evaluate(rows, preds), preds)

def load_report_predictions(path: str | Path) -> list[Prediction]:
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"saved report missing: {target}")
    payload = json.loads(target.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    raw_preds = payload.get("predictions") if isinstance(payload, dict) else None
    if not isinstance(raw_preds, list):
        raise TypeError(f"{target}: report must contain a predictions list")
    preds: list[Prediction] = []
    for index, item in enumerate(raw_preds):
        if not isinstance(item, dict):
            raise TypeError(f"{target}: prediction[{index}] must be an object")
        pid = _text(item, "id", f"{target}:prediction[{index}]")
        steps = item.get("steps")
        preds.append(Prediction(
            pid, _num(item.get("lat")), _num(item.get("lon")),
            str(item.get("tier") or "ABSTAIN"),
            int(steps) if isinstance(steps, int) and not isinstance(steps, bool) else 0,
            _num(item.get("cost_usd")) or 0.0,
            _failure(item),
            str(item.get("proposed_tier") or "ABSTAIN"),
            _num(item.get("proposed_lat")), _num(item.get("proposed_lon")),
        ))
    return preds


def rescore_report(manifest_path: str | Path, report_path: str | Path) -> dict:
    rows = load_manifest(manifest_path)
    preds = load_report_predictions(report_path)
    metrics = evaluate(rows, preds)
    return {
        "ok": metrics["missing_predictions"] == 0 and metrics["error_count"] == 0,
        "verification": "UNVERIFIED",
        "manifest": str(Path(manifest_path).expanduser()),
        "report": str(Path(report_path).expanduser()),
        "scored_rows": len(rows),
        "metrics": metrics,
        "proposal_metrics": evaluate(rows, [
            replace(p, lat=p.proposed_lat, lon=p.proposed_lon, tier="RING" if not p.error and p.proposed_tier in {"RING", "CONFIRMED"} else "ABSTAIN")
            for p in preds
        ]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--manifest", {"default": str(DEFAULT_MANIFEST)}), ("--seed", {"default": str(SEED)}),
        ("--dry-run", {"action": "store_true"}), ("--build-manifest", {"action": "store_true"}),
        ("--rescore", {"default": None}), ("--audit-runs", {"default": None}),
        ("--live", {"action": "store_true"}), ("--limit", {"type": int, "default": 50}),
        ("--ids", {"default": None}), ("--model", {"default": None}),
        ("--max-steps", {"type": int, "default": 15}), ("--timeout", {"type": float, "default": 60.0}),
        ("--out-root", {"default": str(DEFAULT_OUT_ROOT)}), ("--workers", {"type": int, "default": 1}),
        ("--resume", {"action": "store_true"}), ("--no-free-first", {"action": "store_true"}),
        ("--escalate-role", {"default": None}), ("--escalate-step", {"type": int, "default": 6}),
        ("--rollouts", {"type": int, "default": 1}),
    ):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    if args.build_manifest:
        result = build_manifest(args.seed, args.manifest)
    elif args.dry_run:
        result = dry_run(args.manifest)
    elif args.rescore:
        result = rescore_report(args.manifest, args.rescore)
    elif args.audit_runs:
        result = audit_runs_dir(args.manifest, args.audit_runs)
    elif args.live:
        if not 1 <= args.limit <= 50:
            raise ValueError("--limit must be in 1..50")
        if not 1 <= args.rollouts <= 8:
            raise ValueError("--rollouts must be in 1..8")
        opts = LiveOptions(args.model, args.max_steps, args.timeout, Path(args.out_root).expanduser(),
                           max(1, args.workers), args.resume, not args.no_free_first, args.escalate_role, args.escalate_step, args.ids, args.rollouts)
        bench = run_live(load_manifest(args.manifest), Path(args.manifest).expanduser(), args.limit, opts)
        result = {"ok": True, "verification": "UNVERIFIED", "limit": len(bench.predictions), "metrics": bench.metrics, "predictions": [asdict(p) for p in bench.predictions]}
    else:
        parser.print_help()
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("ok") else 1

if __name__ == "__main__":
    raise SystemExit(main())
