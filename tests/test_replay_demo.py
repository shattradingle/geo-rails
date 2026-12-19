"""Tests for the one-command offline replay wrapper (scripts/replay_demo.py)."""

from __future__ import annotations

import json
import socket
import urllib.request
from pathlib import Path

import pytest

from geo_rails.board import Board
from geo_rails.geo_math import step_along_bearing
from scripts import replay_demo, replay_lab


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _saved_case(root: Path, rid: str = "p01") -> Path:
    run_dir = root / "runs" / rid
    run_dir.mkdir(parents=True)
    board = Board(run_dir / "board.json")
    board.add_candidate("h01", "exact hit", 51.5, -0.1)
    board.save()
    (run_dir / "investigate.json").write_text(
        json.dumps({
            "tier": "RING",
            "final": {"candidate_id": "p99", "lat": 40.0, "lon": 10.0},
            "steps": 5,
            "est_cost_usd": 0.05,
            "trace": [{"step": 0, "action": "nominatim", "ok": True,
                       "result": {"candidates": [{"candidate_id": "h01", "lat": 51.5, "lon": -0.1}]}}],
        }),
        encoding="utf-8",
    )
    return run_dir


def _base_manifest(tmp_path: Path, rid: str = "p01") -> Path:
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest(manifest, [{
        "id": rid, "image": f"{rid}.jpg", "gt_lat": 51.5, "gt_lon": -0.1,
        "tags": ["urban_eu"],
    }])
    return manifest


def test_saved_case_replay_writes_scorecard_and_summary_without_network_or_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = _saved_case(tmp_path)
    manifest = _base_manifest(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-should-not-be-used")
    monkeypatch.setenv("SERPAPI_API_KEY", "serp-should-not-be-used")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-should-not-be-used")

    def blocked(*_args, **_kwargs):
        raise AssertionError("network call attempted during offline replay")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(urllib.request, "urlopen", blocked)

    seen_env: dict[str, str | None] = {}
    original = replay_lab.replay_runs

    def spy(*args, **kwargs):
        for key in ("OPENROUTER_API_KEY", "SERPAPI_API_KEY", "GEMINI_API_KEY"):
            seen_env[key] = __import__("os").environ.get(key)
        return original(*args, **kwargs)

    monkeypatch.setattr(replay_lab, "replay_runs", spy)

    assert replay_demo.main(["--case", str(run_dir), "--manifest", str(manifest), "--out", str(out)]) == 0
    assert seen_env == {"OPENROUTER_API_KEY": None, "SERPAPI_API_KEY": None, "GEMINI_API_KEY": None}
    assert __import__("os").environ["OPENROUTER_API_KEY"] == "sk-should-not-be-used"

    scorecard = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    assert scorecard["ok"] is True
    assert scorecard["mode"] == "case"
    assert scorecard["id"] == "p01"
    assert scorecard["replayed"] == 1
    assert scorecard["before_metrics"]["rainbolt_index"] == 0.0
    assert scorecard["after_metrics"]["rainbolt_index"] == 100.0
    assert scorecard["verdict"]["delta"] == 100.0

    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Saved case" in summary
    assert "After proof gate" in summary
    assert "Rainbolt=100.0" in summary
    assert "no network" in summary
    stdout = capsys.readouterr().out
    assert "Wrote" in stdout and "scorecard.json" in stdout


def test_saved_predictions_rescore_writes_json_and_human_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest(manifest, [
        {"id": "x01", "image": "x01.jpg", "gt_lat": 51.5, "gt_lon": -0.1, "tags": ["urban_eu"]},
        {"id": "x02", "image": "x02.jpg", "gt_lat": 51.5, "gt_lon": -0.1, "tags": ["rural_baltic"]},
    ])
    lat1, lon1 = step_along_bearing(51.5, -0.1, 90.0, 20.0)
    lat2, lon2 = step_along_bearing(51.5, -0.1, 90.0, 10.0)
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps({"predictions": [
        {"id": "x01", "lat": lat1, "lon": lon1, "tier": "RING", "steps": 2, "cost_usd": 0.0},
        {"id": "x02", "lat": lat2, "lon": lon2, "tier": "ABSTAIN", "steps": 3, "cost_usd": 0.0},
    ]}), encoding="utf-8")
    out = tmp_path / "out"

    assert replay_demo.main(["--predictions", str(predictions), "--manifest", str(manifest), "--out", str(out)]) == 0
    scorecard = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    assert scorecard["ok"] is True
    assert scorecard["mode"] == "predictions"
    assert scorecard["scored_rows"] == 2
    assert scorecard["metrics"]["usable_count"] == 1
    assert scorecard["metrics"]["under_100m_pct"] == 50.0
    assert scorecard["metrics"]["confirmed_precision_pct"] is None
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Scored rows:** 2" in summary
    assert "CONFIRMED=0 prec=n/a" in summary
    assert "no network" in summary
    assert "Wrote" in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["missing_investigate", "corrupt_investigate", "missing_board", "unknown_case"])
def test_bad_case_inputs_fail_nonzero_without_partial_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    problem: str,
) -> None:
    run_dir = _saved_case(tmp_path, rid="p01")
    manifest = _base_manifest(tmp_path, rid="p01")
    if problem == "missing_investigate":
        (run_dir / "investigate.json").unlink()
        expected = "missing investigate.json"
    elif problem == "corrupt_investigate":
        (run_dir / "investigate.json").write_text("{not json", encoding="utf-8")
        expected = "corrupt investigate.json"
    elif problem == "missing_board":
        (run_dir / "board.json").unlink()
        expected = "missing board.json"
    else:
        run_dir = run_dir.rename(tmp_path / "runs" / "unknown_id")
        expected = "not found in manifest"
    out = tmp_path / "out"

    assert replay_demo.main(["--case", str(run_dir), "--manifest", str(manifest), "--out", str(out)]) == 2
    stderr = capsys.readouterr().err
    assert expected in stderr
    assert not out.exists()


@pytest.mark.parametrize("problem", ["missing", "corrupt", "unknown_id"])
def test_bad_predictions_fail_nonzero_without_partial_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    problem: str,
) -> None:
    manifest = _base_manifest(tmp_path, rid="p01")
    predictions = tmp_path / "predictions.json"
    if problem == "missing":
        expected = "saved report missing"
    elif problem == "corrupt":
        predictions.write_text("{broken", encoding="utf-8")
        expected = "Expecting property name"
    else:
        predictions.write_text(json.dumps({"predictions": [
            {"id": "missing_99", "lat": 0.0, "lon": 0.0, "tier": "RING"}
        ]}), encoding="utf-8")
        expected = "missing_99"
    out = tmp_path / "out"

    assert replay_demo.main(["--predictions", str(predictions), "--manifest", str(manifest), "--out", str(out)]) == 2
    assert expected in capsys.readouterr().err
    assert not out.exists()


def test_requires_exactly_one_input_source() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        replay_demo.run(None, None, Path("m.jsonl"), Path("out"))
    with pytest.raises(ValueError, match="exactly one"):
        replay_demo.run(Path("case"), Path("preds.json"), Path("m.jsonl"), Path("out"))
