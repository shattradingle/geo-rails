"""Targeted regression tests for scripts/eval_blind.py honest scorecard semantics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from geo_rails.geo_math import distance_m as measured_distance_m
from geo_rails.geo_math import step_along_bearing
from geo_rails.lab_score import precision_ok
from scripts import eval_blind


def _row(rid: str, tags: tuple[str, ...] = ("urban_eu", "urban")) -> eval_blind.ManifestRow:
    return eval_blind.ManifestRow(rid, f"{rid}.jpg", 51.5, -0.1, tags, "panoramax/cc0")


def _pred_at(
    rid: str,
    distance_m: float | None,
    tier: str,
    *,
    steps: int = 4,
    cost_usd: float = 0.01,
) -> eval_blind.Prediction:
    if distance_m is None:
        return eval_blind.Prediction(rid, None, None, tier, steps=steps, cost_usd=cost_usd)
    lat, lon = step_along_bearing(51.5, -0.1, 90.0, distance_m)
    return eval_blind.Prediction(rid, lat, lon, tier, steps=steps, cost_usd=cost_usd)


def test_abstain_with_close_fallback_coords_is_never_counted_as_usable() -> None:
    rows = [_row("a01")]
    preds = [_pred_at("a01", 10.0, "ABSTAIN")]
    metrics = eval_blind.evaluate(rows, preds)

    assert metrics["n"] == 1
    assert metrics["raw_coord_count"] == 1
    assert metrics["usable_count"] == 0
    assert metrics["usable_pct"] == 0.0
    assert metrics["located"] == 0
    assert metrics["abstain_count"] == 1
    assert metrics["abstain_pct"] == 100.0
    assert metrics["abstain_with_coords_count"] == 1
    assert metrics["under_100m_count"] == 0
    assert metrics["under_1km_count"] == 0
    assert metrics["under_25km_count"] == 0
    assert metrics["under_100m_pct"] == 0.0
    assert metrics["under_1km_pct"] == 0.0
    assert metrics["under_25km_pct"] == 0.0
    assert metrics["median_m"] is None


def test_zero_confirmed_reports_undefined_precision_not_zero() -> None:
    rows = [_row("r01"), _row("r02")]
    preds = [_pred_at("r01", 80.0, "RING"), _pred_at("r02", 50.0, "ABSTAIN")]
    metrics = eval_blind.evaluate(rows, preds)

    assert metrics["confirmed_count"] == 0
    assert metrics["confirmed_within_250m_count"] == 0
    assert metrics["false_confirmed_count"] == 0
    assert metrics["confirmed_pct"] == 0.0
    assert metrics["confirmed_precision_pct"] is None
    assert metrics["false_confirmed_pct"] is None
    assert metrics["confirmed_precision_ci95_low_pct"] is None
    assert metrics["confirmed_precision_ci95_high_pct"] is None
    assert metrics["sample_warning"] is True
    assert metrics["verification"] == "UNVERIFIED"
    assert metrics["precision_ok"] is False
    assert precision_ok(metrics) is False


def test_wilson_ci95_exact_bounds_and_zero_denominator() -> None:
    assert eval_blind.WILSON_Z_95 == 1.959963984540054
    assert eval_blind.SMALL_SAMPLE_CONFIRMED == 30
    assert eval_blind.wilson_ci95(3, 3) == (43.85, 100.0)
    assert eval_blind.wilson_ci95(10, 11) == (62.26, 98.38)
    assert eval_blind.wilson_ci95(1, 2) == (9.45, 90.55)
    assert eval_blind.wilson_ci95(0, 0) == (None, None)
    assert eval_blind._wilson_ci95(3, 3) == (43.85, 100.0)


def test_evaluator_emits_three_of_three_ci_and_small_sample_flag() -> None:
    rows = [_row(f"s{i}") for i in range(3)]
    preds = [_pred_at(f"s{i}", 40.0, "CONFIRMED") for i in range(3)]
    metrics = eval_blind.evaluate(rows, preds)

    assert metrics["confirmed_count"] == 3
    assert metrics["confirmed_within_250m_count"] == 3
    assert metrics["confirmed_precision_pct"] == 100.0
    assert metrics["confirmed_precision_ci95_low_pct"] == 43.85
    assert metrics["confirmed_precision_ci95_high_pct"] == 100.0
    assert metrics["sample_warning"] is True


def test_evaluator_emits_ten_of_eleven_ci_and_sample_threshold() -> None:
    rows = [_row(f"n{i}") for i in range(11)]
    preds = [
        _pred_at(f"n{i}", 40.0 if i < 10 else 400.0, "CONFIRMED")
        for i in range(11)
    ]
    metrics = eval_blind.evaluate(rows, preds)

    assert metrics["confirmed_count"] == 11
    assert metrics["confirmed_within_250m_count"] == 10
    assert metrics["confirmed_precision_pct"] == 90.91
    assert metrics["confirmed_precision_ci95_low_pct"] == 62.26
    assert metrics["confirmed_precision_ci95_high_pct"] == 98.38
    assert metrics["sample_warning"] is True

    rows30 = [_row(f"t{i}") for i in range(30)]
    preds30 = [_pred_at(f"t{i}", 40.0, "CONFIRMED") for i in range(30)]
    metrics30 = eval_blind.evaluate(rows30, preds30)
    assert metrics30["confirmed_count"] == 30
    assert metrics30["confirmed_precision_pct"] == 100.0
    assert metrics30["confirmed_precision_ci95_low_pct"] == 88.65
    assert metrics30["confirmed_precision_ci95_high_pct"] == 100.0
    assert metrics30["sample_warning"] is False


def test_fixture_checks_include_wilson_bounds_and_zero_confirmed_null() -> None:
    checks, metrics = eval_blind._fixture_checks()
    by_name = {check["name"]: check["ok"] for check in checks}
    assert all(by_name.values())
    assert by_name["wilson:3of3"] is True
    assert by_name["wilson:10of11"] is True
    assert by_name["wilson:zero"] is True
    assert by_name["metric:confirmed_precision_ci95_low_pct"] is True
    assert by_name["metric:confirmed_precision_ci95_high_pct"] is True
    assert by_name["precision:zero_confirmed_none"] is True
    assert metrics["confirmed_precision_ci95_low_pct"] == 9.45
    assert metrics["confirmed_precision_ci95_high_pct"] == 90.55
    assert metrics["sample_warning"] is True


def test_mixed_tiers_separate_raw_usable_abstain_error_and_confirmed() -> None:
    rows = [
        _row("m01", ("urban_eu", "urban")),
        _row("m02", ("urban_eu", "urban")),
        _row("m03", ("urban_eu", "urban")),
        _row("m04", ("rural_baltic", "rural")),
        _row("m05", ("rural_baltic", "rural")),
    ]
    preds = [
        _pred_at("m01", 40.0, "CONFIRMED"),     # usable, <=100m, true confirmed (<=250m)
        _pred_at("m02", 400.0, "CONFIRMED"),    # usable, <=1km, false confirmed (>250m)
        _pred_at("m03", 5000.0, "RING"),        # usable, <=25km
        _pred_at("m04", 15.0, "ABSTAIN"),       # fallback coords, NOT usable
        _pred_at("m05", 25.0, "ERROR"),         # error coords, NOT usable
    ]
    metrics = eval_blind.evaluate(rows, preds)

    assert metrics["n"] == 5
    assert metrics["raw_coord_count"] == 5
    assert metrics["usable_count"] == 3
    assert metrics["located"] == 3
    assert metrics["usable_pct"] == 60.0
    assert metrics["ring_count"] == 1
    assert metrics["abstain_count"] == 1
    assert metrics["abstain_with_coords_count"] == 1
    assert metrics["error_count"] == 1
    assert metrics["confirmed_count"] == 2
    assert metrics["confirmed_within_250m_count"] == 1
    assert metrics["false_confirmed_count"] == 1
    assert metrics["confirmed_pct"] == 40.0
    assert metrics["confirmed_precision_pct"] == 50.0
    assert metrics["false_confirmed_pct"] == 50.0
    assert metrics["confirmed_precision_ci95_low_pct"] == 9.45
    assert metrics["confirmed_precision_ci95_high_pct"] == 90.55
    assert metrics["sample_warning"] is True
    assert metrics["under_100m_count"] == 1
    assert metrics["under_1km_count"] == 2
    assert metrics["under_25km_count"] == 3
    assert metrics["under_100m_pct"] == 20.0
    assert metrics["under_1km_pct"] == 40.0
    assert metrics["under_25km_pct"] == 60.0
    assert metrics["median_m"] == measured_distance_m(51.5, -0.1, preds[2].lat, preds[2].lon)
    assert metrics["usable_median_m"] == pytest.approx(400.0, abs=2.0)

    rural = metrics["per_tag"]["rural"]
    assert rural["usable_count"] == 0
    assert rural["raw_coord_count"] == 2
    assert rural["abstain_with_coords_count"] == 1
    assert rural["confirmed_precision_pct"] is None
    assert rural["confirmed_precision_ci95_low_pct"] is None
    assert rural["confirmed_precision_ci95_high_pct"] is None
    assert rural["sample_warning"] is True


def test_confirmed_without_coords_counts_as_false_confirmation() -> None:
    rows = [_row("c01")]
    preds = [_pred_at("c01", None, "CONFIRMED")]
    metrics = eval_blind.evaluate(rows, preds)

    assert metrics["usable_count"] == 0
    assert metrics["raw_coord_count"] == 0
    assert metrics["confirmed_count"] == 1
    assert metrics["confirmed_within_250m_count"] == 0
    assert metrics["false_confirmed_count"] == 1
    assert metrics["confirmed_precision_pct"] == 0.0
    assert metrics["false_confirmed_pct"] == 100.0
    assert metrics["confirmed_precision_ci95_low_pct"] == 0.0
    assert metrics["confirmed_precision_ci95_high_pct"] == 79.35
    assert metrics["sample_warning"] is True
    assert metrics["precision_ok"] is False


def test_offline_rescore_cli_and_unknown_id_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            [
                json.dumps({"id": "x01", "image": "x01.jpg", "gt_lat": 51.5, "gt_lon": -0.1, "tags": ["urban_eu"]}),
                json.dumps({"id": "x02", "image": "x02.jpg", "gt_lat": 51.5, "gt_lon": -0.1, "tags": ["rural_baltic"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lat_hit, lon_hit = step_along_bearing(51.5, -0.1, 90.0, 20.0)
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "predictions": [
                    {"id": "x01", "lat": lat_hit, "lon": lon_hit, "tier": "ABSTAIN", "steps": 3, "cost_usd": 0.02},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert eval_blind.main(["--manifest", str(manifest), "--rescore", str(report)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["verification"] == "UNVERIFIED"
    assert payload["scored_rows"] == 2
    assert payload["metrics"]["missing_predictions"] == 1
    assert payload["proposal_metrics"]["n"] == 2
    assert payload["metrics"]["raw_coord_count"] == 1
    assert payload["metrics"]["usable_count"] == 0
    assert payload["metrics"]["abstain_with_coords_count"] == 1
    assert payload["metrics"]["confirmed_precision_pct"] is None
    assert payload["metrics"]["confirmed_precision_ci95_low_pct"] is None
    assert payload["metrics"]["confirmed_precision_ci95_high_pct"] is None
    assert payload["metrics"]["sample_warning"] is True

    bad_report = tmp_path / "bad_report.json"
    bad_report.write_text(json.dumps({"predictions": [{"id": "missing_99", "lat": 0.0, "lon": 0.0, "tier": "RING"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing_99"):
        eval_blind.rescore_report(manifest, bad_report)


def test_validate_strata_supports_noncanonical_manifest_shapes() -> None:
    rows = [
        _row(f"f{index:03d}", ("rural_baltic" if index < 40 else "americas", "independent_capture"))
        for index in range(80)
    ]
    eval_blind.validate_strata(rows, expected_rows=None, per_stratum=None)

    with pytest.raises(ValueError, match="exactly one stratum"):
        eval_blind.validate_strata(
            rows[:2] + [_row("bad", ("americas", "rural_baltic"))],
            expected_rows=None,
            per_stratum=None,
        )
    with pytest.raises(ValueError, match="blind manifest must have 50 rows"):
        eval_blind.validate_strata(rows)
    with pytest.raises(ValueError, match="10 rows each"):
        eval_blind.validate_strata(
            [_row(f"c{index:03d}", ("urban_eu",)) for index in range(50)]
        )


def test_dry_run_accepts_eighty_row_four_stratum_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    tags_cycle = ("urban_eu", "rural_baltic", "americas", "asia_oceania")
    labels = ("independent_capture", "same_provider")
    manifest.write_text(
        "\n".join(
            json.dumps({
                "id": f"f{index:03d}",
                "image": f"f{index:03d}.jpg",
                "gt_lat": 51.5,
                "gt_lon": -0.1,
                "tags": [tags_cycle[index % 4], "gb", labels[index % 2]],
            })
            for index in range(80)
        )
        + "\n",
        encoding="utf-8",
    )
    result = eval_blind.dry_run(manifest)
    assert result["ok"] is True
    assert result["rows"] == 80
    assert result["sample_metrics"]["n"] == 80


def test_confirmation_precision_is_stricter_than_false_confirmation_cutoff():
    rows = [_row("a"), _row("b")]
    metrics = eval_blind.evaluate(rows, [
        _pred_at("a", 90, "CONFIRMED"), _pred_at("b", 160, "CONFIRMED"),
    ])
    assert metrics["confirmed_within_100m_count"] == 1
    assert metrics["confirmed_within_250m_count"] == 2
    assert metrics["confirmed_precision_pct"] == 50
    assert metrics["confirmed_precision_ci95_low_pct"] == 9.45
    assert metrics["false_confirmed_pct"] == 0
    assert metrics["median_m"] == pytest.approx(125, abs=1)


@pytest.mark.parametrize(("lat", "lon"), [(True, 0), (1, False), ("1", 0), (1, []), (10**500, 0)])
def test_malformed_coordinates_are_infinite_misses(lat, lon):
    row = eval_blind.ManifestRow("x", "x.jpg", 1.0, 0.0, ("urban",))
    pred = eval_blind.Prediction("x", lat, lon, "CONFIRMED")
    result = eval_blind.evaluate([row], [pred])
    assert result["error_count"] == result["false_confirmed_count"] == 1
    assert result["median_infinite"] and result["under_200km_count"] == 0


def test_report_cannot_hide_failure_or_overflow_coordinates(tmp_path):
    report = tmp_path / "predictions.json"
    report.write_text('{"predictions":[{"id":"a","timed_out":true,"timed_out":false}]}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        eval_blind.load_report_predictions(report)
    report.write_text(json.dumps({"predictions": [{"id":"a", "tier":"RING", "lat":10**500, "lon":0}]}))
    assert eval_blind.evaluate([_row("a")], eval_blind.load_report_predictions(report))["median_infinite"]


def test_investigation_requires_one_successful_finish_even_if_flags_removed():
    row = _row("a")
    payload = {"tier": "CONFIRMED", "final": {"lat": row.gt_lat, "lon": row.gt_lon}}
    finish = {"action": "finish", "ok": True, "result": {"finished": True}}
    for trace in ([], [finish, finish], [dict(finish, ok=1)], [dict(finish, result=None)],
                  [dict(finish, result={"finished": True, "error": "timeout"})]):
        for case in (payload, dict(payload, trace=trace, timeout_no_finish=False)):
            result = eval_blind.evaluate([row], [eval_blind._prediction(row, case)])
            assert result["median_infinite"] and result["false_confirmed_count"] == 1
    blocked = {"action": "finish", "ok": False, "result": {"error": "Premature ABSTAIN blocked"}}
    complete = dict(payload, trace=[blocked, finish, {"action": "match", "ok": True}])
    assert eval_blind.evaluate([row], [eval_blind._prediction(row, complete)])["under_100m_count"] == 1


def test_manifest_rejects_overwritten_id(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"id":"a","id":"b","gt_lat":1,"gt_lon":2,"image":"a.jpg","tags":["urban"]}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        eval_blind.load_manifest(manifest)


def test_duplicate_and_unexpected_ids_cannot_change_scores():
    pred = _pred_at("a", 5, "RING")
    with pytest.raises(ValueError, match="duplicate prediction"):
        eval_blind.evaluate([_row("a")], [pred, pred])
    with pytest.raises(ValueError, match="missing from manifest"):
        eval_blind.evaluate([_row("b")], [pred])
    with pytest.raises(ValueError, match="duplicate manifest"):
        eval_blind.evaluate([_row("a"), _row("a")], [pred])


@pytest.mark.parametrize("flag", ["timed_out", "timeout_no_finish", "early_failure", "budget_exhausted", "error"])
def test_failed_exact_pin_is_a_miss_even_with_perfect_coordinates(tmp_path, flag):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"predictions": [
        {"id": "a", "tier": "CONFIRMED", "lat": 51.5, "lon": -0.1, flag: True},
    ]}))
    preds = eval_blind.load_report_predictions(report)
    metrics = eval_blind.evaluate([_row("a")], preds)
    assert metrics["error_count"] == metrics["false_confirmed_count"] == 1
    assert metrics["confirmed_precision_pct"] == metrics["under_200km_pct"] == 0
    assert metrics["median_infinite"] and metrics["median_m"] is None


def test_omitted_half_still_counts_in_median_and_percentages():
    rows = [_row("a"), _row("b")]
    result = eval_blind.evaluate(rows, [eval_blind.Prediction("a", 52.5, -0.1, "RING")])
    assert result["median_infinite"]
    assert result["under_200km_pct"] == 50
    assert result["under_25km_count"] == 0
    assert eval_blind.evaluate(rows, [])["missing_predictions"] == 2
