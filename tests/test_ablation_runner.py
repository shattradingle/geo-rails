"""Tests for reproducible C0-C3 matched ablation runner, budget, switches, and isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from geo_rails import _detective_intake, detective
from geo_rails._detective_llm import LlmSettings, Provider
from geo_rails.geo_math import step_along_bearing
from scripts import eval_blind, run_ablation


def _make_dev_fixture(tmp_path: Path) -> tuple[Path, Path]:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for rid in ("d01", "d02"):
        Image.new("RGB", (64, 48), color=(90, 120, 150)).save(img_dir / f"{rid}.jpg")
    blind = tmp_path / "blind_inputs.jsonl"
    blind.write_text(
        "\n".join([
            json.dumps({"id": "d01", "image": "images/d01.jpg"}),
            json.dumps({"id": "d02", "image": "images/d02.jpg"}),
        ]) + "\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join([
            json.dumps({
                "id": "d01", "image": "images/d01.jpg",
                "gt_lat": 35.6762, "gt_lon": 139.6503,
                "tags": ["urban_eu", "independent_capture", "SECRET_TAG_ALPHA"],
                "source": "SECRET_SOURCE_WIKIMEDIA_UPLOADER",
            }),
            json.dumps({
                "id": "d02", "image": "images/d02.jpg",
                "gt_lat": -33.8688, "gt_lon": 151.2093,
                "tags": ["rural_baltic", "same_provider", "SECRET_TAG_BETA"],
                "source": "SECRET_SOURCE_PANORAMAX_COLLECTION",
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    return blind, manifest


def _fake_settings() -> LlmSettings:
    free_prov = Provider(
        "freellmapi", "http://127.0.0.1:0", (), (), {},
        {"gemini-3.8-flash": (0.0, 0.0), "glm-5.3-flash": (0.0, 0.0)},
    )
    prov = Provider(
        "mock", "http://127.0.0.1:0", (), (), {},
        {"base": (0.10, 0.40), "high": (1.00, 4.00)},
    )
    return LlmSettings(
        {"freellmapi": free_prov, "mock": prov},
        {"vision": ("mock/base",), "vision-high": ("mock/high",)},
        Path("<mock-roles>"),
    )


def _patch_heavy_rails(monkeypatch: pytest.MonkeyPatch, calls: list[tuple[str, Any]]) -> None:
    def _fake_intake(media: Any, board: Any, ctx: Any) -> dict[str, Any]:
        calls.append(("intake", ctx.auto_reverse))
        return {
            "ocr": {"ok": True, "lines": [], "empty": True, "count": 0},
            "ocr_empty": False,
            "cues": {"ok": True, "hard_cues": [], "soft_cues": [], "recommended_meta_args": {}},
            "plonk": {"ok": True, "hotspots": []},
            "geoclip": {"ok": True, "hotspots": []},
            "meta": {"ok": True, "countries": [], "cities": []},
            "reverse": {"ok": False, "skipped": True, "reason": "disabled_by_config" if not ctx.auto_reverse else "no_api_key"},
            "preferred_countries": [],
            "eliminated_countries": [],
            "prior_on_query": True,
            "routing": {},
            "localizability": {},
        }

    def _fake_verify(board: Any, trace: Any, ctx: Any) -> bool:
        calls.append(("verify_unmatched", True))
        return False

    def _fake_snap(board: Any, trace: Any, ctx: Any, proposed_id: Any, tier: Any) -> dict[str, Any]:
        calls.append(("spot_snap", True))
        return {"snapped": False, "locked": False}

    def _fake_g3(board: Any, query_image: Any) -> dict[str, float]:
        calls.append(("g3", True))
        return {}

    monkeypatch.setattr(detective, "run_turn0_intake", _fake_intake)
    monkeypatch.setattr(detective, "verify_unmatched_or_top_pin", _fake_verify)
    monkeypatch.setattr(detective, "maybe_spot_snap", _fake_snap)
    monkeypatch.setattr(detective, "g3_scores_for_board", _fake_g3)


def test_load_blind_inputs_rejects_scorer_gt_provenance_source_and_tags(tmp_path: Path) -> None:
    for bad_row in (
        {"id": "x1", "image": "a.jpg", "gt_lat": 51.5, "gt_lon": -0.1},
        {"id": "x1", "image": "a.jpg", "tags": ["urban_eu"]},
        {"id": "x1", "image": "a.jpg", "source": "panoramax"},
        {"id": "x1", "image": "a.jpg", "provenance": "uploader-123"},
    ):
        p = tmp_path / "bad.jsonl"
        p.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="blind inputs must contain ONLY"):
            run_ablation.load_blind_inputs(p)


def _collect_prompt_text(messages: list[dict[str, Any]], out: list[str]) -> None:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            out.extend(
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )


def _scripted_turn(cfg_id: str, idx: int, lat: float, lon: float) -> dict[str, Any]:
    if cfg_id == "C3":
        if idx < 2:
            return {"thought": "probe", "action": "add_hypothesis", "args": {"lat": lat + idx * 0.001, "lon": lon, "label": f"c3-{idx}", "evidence": "probe"}}
        return {"thought": "done", "action": "finish", "args": {"candidate_id": "h01", "proposed_tier": "RING", "summary": "c3"}}
    blocked_turn0 = {
        "C0": {"thought": "try street", "action": "street", "args": {"lat": 51.5, "lon": -0.1}},
        "C1": {"thought": "try match", "action": "match", "args": {"query_image": "query", "candidate_id": "h01"}},
        "C2": {"thought": "try reverse", "action": "reverse", "args": {"image": "query"}},
    }
    if idx == 0:
        return blocked_turn0[cfg_id]
    if idx == 1:
        return {"thought": "guess", "action": "add_hypothesis", "args": {"lat": lat, "lon": lon, "label": cfg_id.lower(), "evidence": cfg_id.lower()}}
    return {"thought": "done", "action": "finish", "args": {"candidate_id": "h01", "proposed_tier": "RING", "summary": cfg_id.lower()}}


def test_c0_to_c3_switches_hit_owning_paths_and_isolate_model_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    blind, manifest = _make_dev_fixture(tmp_path)
    rail_calls: list[tuple[str, Any]] = []
    _patch_heavy_rails(monkeypatch, rail_calls)
    captured_prompts: list[str] = []
    lat_hit, lon_hit = step_along_bearing(12.3456, 78.9012, 90.0, 40.0)

    def _llm_factory(cfg: run_ablation.AblationConfig, row: run_ablation.BlindInput) -> Any:
        step_box = {"n": 0}

        def _fn(messages: list[dict[str, Any]], timeout: float = 60.0) -> dict[str, Any]:
            _collect_prompt_text(messages, captured_prompts)
            body = json.dumps(_scripted_turn(cfg.config_id, step_box["n"], lat_hit, lon_hit))
            step_box["n"] += 1
            return {
                "choices": [{"message": {"content": body}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            }

        return _fn

    configs = run_ablation.build_configs(
        max_steps=6, model_role="vision", free_first=False,
        escalate_role="vision-high", escalate_step=2, allow_paid_reverse=False,
    )
    out_dir = tmp_path / "out"
    summary = run_ablation.run_ablation(
        blind, out_dir, configs,
        max_provider_calls=100,
        settings=_fake_settings(),
        llm_factory=_llm_factory,
    )
    assert summary["ok"] is True
    assert summary["selected_ids"] == ["d01", "d02"]

    # Verify each config's owning paths via saved item traces and rail calls.
    c0_item = json.loads((out_dir / "C0" / "items" / "d01" / "investigate.json").read_text())
    assert c0_item["intake"] is None
    assert c0_item["spot_snap"] is None
    assert "tool disabled by config: street" in c0_item["trace"][0]["result"]["error"]
    assert c0_item["provider_calls"] == 3
    assert len(c0_item["call_log"]) == 3
    assert c0_item["elapsed_s"] >= 0.0
    assert c0_item["est_cost_usd"] > 0.0

    c1_item = json.loads((out_dir / "C1" / "items" / "d01" / "investigate.json").read_text())
    assert c1_item["intake"] is not None
    assert c1_item["intake"]["reverse"]["reason"] == "disabled_by_config"
    assert c1_item["spot_snap"] is None
    assert "tool disabled by config: match" in c1_item["trace"][0]["result"]["error"]

    c2_item = json.loads((out_dir / "C2" / "items" / "d01" / "investigate.json").read_text())
    assert c2_item["intake"] is not None
    assert c2_item["spot_snap"] is not None
    assert "tool disabled by config: reverse" in c2_item["trace"][0]["result"]["error"]
    assert "escalated_role" not in c2_item

    c3_item = json.loads((out_dir / "C3" / "items" / "d01" / "investigate.json").read_text())
    assert c3_item["escalated_role"] == "vision-high"
    models_seen = [c["model_id"] for c in c3_item["call_log"]]
    assert "mock/base" in models_seen and "mock/high" in models_seen

    # Rail call counts across 2 items:
    # intake: C1 (2) + C2 (2) + C3 (2) = 6, all with auto_reverse=False
    intake_calls = [c for c in rail_calls if c[0] == "intake"]
    assert len(intake_calls) == 6
    assert all(auto_rev is False for _, auto_rev in intake_calls)
    # spot_snap: C2 (2) + C3 (2) = 4
    assert sum(1 for c in rail_calls if c[0] == "spot_snap") == 4
    # g3: C1 (2) + C2 (2) + C3 (2) = 6 (skipped in C0)
    assert sum(1 for c in rail_calls if c[0] == "g3") == 6

    # Answer-isolation proof: zero scorer coords, tags, or source names in model prompts.
    joined = "\n".join(captured_prompts)
    for forbidden in (
        "35.6762", "139.6503", "-33.8688", "151.2093",
        "SECRET_TAG_ALPHA", "SECRET_TAG_BETA",
        "SECRET_SOURCE_WIKIMEDIA_UPLOADER", "SECRET_SOURCE_PANORAMAX_COLLECTION",
        "independent_capture", "same_provider", "urban_eu", "rural_baltic",
    ):
        assert forbidden not in joined

    # Offline scorer compatibility: every config's predictions.json scores via eval_blind.rescore_report.
    for cid in ("C0", "C1", "C2", "C3"):
        pred_path = out_dir / cid / "predictions.json"
        rescored = eval_blind.rescore_report(manifest, pred_path)
        assert rescored["ok"] is True
        assert rescored["scored_rows"] == 2
        assert rescored["metrics"]["usable_count"] == 0
        assert rescored["proposal_metrics"]["usable_count"] == 2


def test_call_budget_stops_early_and_records_honest_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    blind, _ = _make_dev_fixture(tmp_path)
    _patch_heavy_rails(monkeypatch, [])
    calls_made = {"count": 0}

    def _counting_llm(cfg: run_ablation.AblationConfig, row: run_ablation.BlindInput) -> Any:
        def _fn(messages: Any, timeout: float = 60.0) -> dict[str, Any]:
            calls_made["count"] += 1
            body = json.dumps({"thought": "keep going", "action": "add_hypothesis", "args": {"lat": 1.0, "lon": 1.0, "label": "x", "evidence": "y"}})
            return {"choices": [{"message": {"content": body}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
        return _fn

    configs = run_ablation.build_configs(selected=("C0",), max_steps=5, free_first=False)
    out_dir = tmp_path / "budget_out"
    summary = run_ablation.run_ablation(
        blind, out_dir, configs,
        max_provider_calls=2,
        settings=_fake_settings(),
        llm_factory=_counting_llm,
    )
    assert calls_made["count"] == 2
    assert summary["budget"]["calls_used"] == 2
    assert summary["budget"]["exhausted"] is True

    preds = json.loads((out_dir / "C0" / "predictions.json").read_text())["predictions"]
    assert len(preds) == 2
    assert preds[0]["budget_exhausted"] is True
    assert preds[0]["early_failure"] is True
    assert "BudgetExceededError" in preds[0]["error"]
    assert preds[1]["tier"] == "ERROR"
    assert preds[1]["provider_calls"] == 0
    assert preds[1]["budget_exhausted"] is True


def test_auto_reverse_false_never_calls_serpapi_even_with_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_detective_intake._reverse_serpapi, "load_api_key", lambda: "fake-key")
    called = {"reverse": False}

    def _boom(*args: Any, **kwargs: Any) -> Any:
        called["reverse"] = True
        raise AssertionError("SerpAPI reverse must not be called when auto_reverse=False")

    monkeypatch.setattr(_detective_intake, "_reverse_worker", _boom)
    monkeypatch.setattr(_detective_intake, "_mask_worker", lambda ctx: {"ok": True, "path": None})
    monkeypatch.setattr(_detective_intake, "_ocr_worker", lambda ctx, pb=None: {"ok": True, "lines": [], "empty": True, "count": 0})
    monkeypatch.setattr(_detective_intake, "_cues_worker", lambda ctx: {"ok": True, "hard_cues": [], "soft_cues": [], "recommended_meta_args": {}})
    monkeypatch.setattr(_detective_intake, "_plonk_worker", lambda ctx: {"ok": True, "hotspots": []})
    monkeypatch.setattr(_detective_intake, "_geoclip_worker", lambda ctx: {"ok": True, "hotspots": []})
    monkeypatch.setattr(_detective_intake, "_meta_worker", lambda ctx: {"ok": True, "countries": [], "cities": []})

    img = tmp_path / "q.jpg"
    Image.new("RGB", (32, 32)).save(img)
    media = detective.prepare_media(str(img), tmp_path)
    board = detective.Board(tmp_path / "board.json")
    ctx = detective.ToolContext(Path(media.query_image), tmp_path, board)
    report = _detective_intake.run_turn0_intake(media, board, ctx, auto_reverse=False)
    assert called["reverse"] is False
    assert report["reverse"]["reason"] == "disabled_by_config"


def test_cli_live_refuses_without_confirm_and_budget(tmp_path: Path) -> None:
    blind, _ = _make_dev_fixture(tmp_path)
    assert run_ablation.main(["--inputs", str(blind), "--live"]) == 2
    assert run_ablation.main(["--inputs", str(blind), "--live", "--confirm-live"]) == 2


def test_strict_routing_blocks_hardcoded_free_fallbacks(tmp_path: Path) -> None:
    blind, _ = _make_dev_fixture(tmp_path)
    settings = _fake_settings()
    configs = run_ablation.build_configs(
        selected=("C3",), model_role="vision", free_first=True,
        escalate_role="vision-high", strict_routing=True,
    )
    pre = run_ablation.run_preflight(blind, configs, max_provider_calls=10, settings=settings)
    c3_chain = pre["resolved_chains"]["C3"]
    assert c3_chain["base"]["chain"] == ["mock/base"]
    assert c3_chain["escalate"]["chain"] == ["mock/high"]


def test_partial_budget_run_is_marked_incomplete_and_resume_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    blind, _ = _make_dev_fixture(tmp_path)
    _patch_heavy_rails(monkeypatch, [])

    def _finish_in_two(cfg: run_ablation.AblationConfig, row: run_ablation.BlindInput) -> Any:
        step = {"n": 0}

        def _fn(messages: Any, timeout: float = 60.0) -> dict[str, Any]:
            idx = step["n"]
            step["n"] += 1
            if idx == 0:
                body = json.dumps({"thought": "p", "action": "add_hypothesis", "args": {"lat": 1.0, "lon": 1.0, "label": "x", "evidence": "y"}})
            else:
                body = json.dumps({"thought": "d", "action": "finish", "args": {"candidate_id": "h01", "proposed_tier": "RING", "summary": "ok"}})
            return {"choices": [{"message": {"content": body}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

        return _fn

    configs = run_ablation.build_configs(selected=("C0",), max_steps=4, free_first=False, strict_routing=True)
    out_dir = tmp_path / "resume_out"

    # Batch 1: 3 calls allows d01 (2 calls) to finish, d02 hits budget on call 2 (mid-item failure).
    partial = run_ablation.run_ablation(
        blind, out_dir, configs,
        max_provider_calls=3,
        settings=_fake_settings(),
        llm_factory=_finish_in_two,
    )
    assert partial["ok"] is False
    assert partial["complete"] is False
    assert partial["configs"]["C0"]["complete"] is False
    assert "budget_exhausted_items(1)" in partial["configs"]["C0"]["incomplete_reasons"]
    d02_saved = json.loads((out_dir / "C0" / "items" / "d02" / "investigate.json").read_text())
    assert d02_saved["budget_exhausted"] is True

    # Batch 2: --resume skips completed d01 (0 calls), re-runs failed d02 (2 calls), completes cleanly.
    calls_on_resume: list[str] = []

    def _counting_finish(cfg: run_ablation.AblationConfig, row: run_ablation.BlindInput) -> Any:
        calls_on_resume.append(row.id)
        return _finish_in_two(cfg, row)

    resumed = run_ablation.run_ablation(
        blind, out_dir, configs,
        max_provider_calls=4,
        resume=True,
        settings=_fake_settings(),
        llm_factory=_counting_finish,
    )
    assert calls_on_resume == ["d02"]
    assert resumed["ok"] is True
    assert resumed["complete"] is True
    assert resumed["configs"]["C0"]["complete"] is True
    assert resumed["configs"]["C0"]["incomplete_reasons"] == []
    assert resumed["budget"]["calls_used"] == 2

    # Mismatched config on --resume must fail loudly.
    bad_configs = run_ablation.build_configs(selected=("C0",), max_steps=6, free_first=False, strict_routing=True)
    with pytest.raises(ValueError, match="resume mismatch on config C0"):
        run_ablation.run_ablation(
            blind, out_dir, bad_configs,
            max_provider_calls=4, resume=True, settings=_fake_settings(), llm_factory=_finish_in_two,
        )


def test_disjoint_batches_and_drift(tmp_path, monkeypatch):
    blind, manifest = _make_dev_fixture(tmp_path)
    out = tmp_path / "batches"
    places = tmp_path / "gazetteer"
    places.write_bytes(b"initial")
    monkeypatch.setenv("GEO_RAILS_REFERENCE_PLACES", str(places))
    configs = run_ablation.build_configs(selected=("C0",))
    def batch(rid):
        run_ablation.run_ablation(blind, out, configs, ids=rid, resume=True,
                                  dry_run=True, max_provider_calls=10)
        return json.loads((out / "C0/predictions.json").read_text())
    assert not batch("d02")["complete"]
    report = batch("d01")
    assert report["complete"] and report["selected_ids"] == ["d01", "d02"]
    assert eval_blind.rescore_report(manifest, out / "C0/predictions.json")["metrics"]["n"] == 2
    assert report["reference_places_sha256"] == run_ablation.sha256_file(places)
    places.write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        batch("d01")
    places.write_bytes(b"initial")
    for setting in ("GEO_RAILS_REFERENCE_HYBRID", "GEO_RAILS_REFERENCE_MIN_SIM"):
        with monkeypatch.context() as patch:
            patch.setenv(setting, "0" if run_ablation.os.getenv(setting) == "1" else "1")
            with pytest.raises(ValueError, match="identity mismatch"):
                batch("d01")
    (tmp_path / "images/d02.jpg").write_bytes(b"drift")
    with pytest.raises(ValueError, match="identity mismatch"):
        batch("d01")


def test_no_finish_survives_export_for_offline_scoring():
    payload = {"timeout_no_finish": True, "tier": "RING", "final": {"lat": 0, "lon": 0}}
    record = run_ablation._record_from_payload("x", payload, 1.0)
    assert record.timeout_no_finish is True
    assert record.error == "timeout_no_finish" and record.early_failure


@pytest.mark.parametrize("flag", ["early_failure", "timed_out", "budget_exhausted"])
def test_failure_flags_survive_export(flag):
    record = run_ablation._record_from_payload("x", {
        flag: True, "tier": "CONFIRMED", "final": {"lat": 0, "lon": 0},
    }, 1.0)
    assert record.error == flag and record.early_failure
