"""Regression tests for proof-gate hardening, self-match detection, prompt sync & eval audits."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from geo_rails import _detective_gate as gate_mod
from geo_rails import _detective_prompt as prompt_mod
from geo_rails import _detective_tools_v3 as v3_tools
from geo_rails import _detective_verify as verify_mod
from geo_rails import _img_dup, detective
from geo_rails.board import Board
from scripts import eval_blind


def _patterned_jpg(path: Path, shift: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (128, 96), (30, 35, 45))
    draw = ImageDraw.Draw(im)
    draw.rectangle((10 + shift, 12, 55 + shift, 80), fill=(210, 170, 90))
    draw.line((0, 70, 128, 25), fill=(90, 200, 230), width=4)
    im.save(path, format="JPEG", quality=92)
    return path


def test_visual_lock_missing_vpr_does_not_bypass() -> None:
    assert gate_mod.visual_lock_ok(40, "PLAUSIBLE", None) is False
    assert gate_mod.visual_lock_ok(40, "ABSTAIN", None) is False
    assert gate_mod.visual_lock_ok(40, "PLAUSIBLE", 0.65) is True
    assert gate_mod.visual_lock_ok(20, "STRONG", None) is True


def test_unlocated_reference_cannot_prove_a_pin_or_a_rival(tmp_path):
    board = Board(tmp_path / "b.json")
    board.add_candidate("h01", "A", 1.0, 0.0)
    board.add_candidate("h02", "B", 2.0, 0.0)
    result = dict(candidate_id="h01", inliers=80, decision="LOCK", ranking=[{}])
    trace = [dict(action="match", args=dict(candidate_id="h01"), ok=True, result=result)]
    for coords in ({}, {"view_lat": 1.0}, {"view_lat": 2.0, "view_lon": 0.0}):
        trace[0]["result"] = {**result, **coords}
        answer = gate_mod.enforce_proof_gate(board, trace, "h01", "CONFIRMED")
        assert answer["tier"] == "ABSTAIN"
        rival = gate_mod.build_evidence_ledger(board, trace, "h02")
        assert "competing_visual_lock" not in rival["blockers"]
        assert rival == gate_mod.build_evidence_ledger(board, [], "h02")
    trace[0]["result"] = {**result, "view_lat": 1.0, "view_lon": 0.0}
    assert gate_mod.enforce_proof_gate(board, trace, "h01", "RING")["tier"] == "RING"
    assert "competing_visual_lock" in gate_mod.build_evidence_ledger(board, trace, "h02")["blockers"]


def test_nominatim_without_match_never_confirms(tmp_path: Path) -> None:
    board = Board(tmp_path / "b.json")
    board.add_candidate("h01", "Oxford St", 51.515, -0.141, 1.0)
    trace = [
        {"action": "nominatim", "ok": True, "args": {}, "result": {"candidates": [{"candidate_id": "h01", "lat": 51.515, "lon": -0.141}]}},
        {"action": "street", "ok": True, "args": {}, "result": {"candidate_id": "h01", "count": 6}},
    ]
    res = gate_mod.enforce_proof_gate(board, trace, "h01", "CONFIRMED")
    assert res["tier"] == "RING"
    assert res["downgraded"] is True
    assert "evidence_ledger" in res
    assert res["evidence_ledger"]["unlisted_posterior"] > 0.0


def test_pose_proof_rejects_duplicate_landmarks(tmp_path: Path) -> None:
    board = Board(tmp_path / "b.json")
    board.add_candidate("h01", "Site", 51.5, -0.1, 1.0)
    dup_lms = [{"px": 100, "py": 200, "lat": 51.5, "lon": -0.1}] * 4
    dup_trace = [{"action": "pose", "ok": True, "args": {"landmarks": dup_lms}, "result": {"solved": {"lat": 51.5, "lon": -0.1, "error_radius_m": 5.0}}}]
    assert gate_mod.enforce_proof_gate(board, dup_trace, "h01", "CONFIRMED")["tier"] != "CONFIRMED"

    distinct_lms = [
        {"px": 100, "py": 200, "lat": 51.5000, "lon": -0.1000},
        {"px": 300, "py": 220, "lat": 51.5010, "lon": -0.0990},
        {"px": 500, "py": 180, "lat": 51.5005, "lon": -0.0980},
        {"px": 700, "py": 260, "lat": 51.4995, "lon": -0.0995},
    ]
    ok_trace = [{"action": "pose", "ok": True, "args": {"landmarks": distinct_lms}, "result": {"solved": {"lat": 51.5, "lon": -0.1, "error_radius_m": 12.0}}}]
    assert gate_mod.enforce_proof_gate(board, ok_trace, "h01", "CONFIRMED")["tier"] == "RING"
    ocr = {"action": "ocr", "ok": True, "result": {"lines": [{"text": "Oxford Street", "confidence": .99}]}}
    row = {"candidate_id": "h01", "lat": 51.5, "lon": -.1, "display_name": "Oxford Street, London"}
    lookup = {"action": "nominatim", "ok": True, "result": {"candidates": [row]}}
    trace = [ocr, lookup, *ok_trace]
    assert gate_mod.enforce_proof_gate(board, trace, "h01", "CONFIRMED")["tier"] == "CONFIRMED"
    board.add_candidate("h02", "Rival", 40.0, 10.0, 1.0)
    rival = {"action": "match", "ok": True, "args": {"candidate_id": "h02"},
             "result": {"inliers": 45, "decision": "LOCK", "ranking": [{}],
                        "view_lat": 40.0, "view_lon": 10.0}}
    blocked = gate_mod.enforce_proof_gate(board, [*trace, rival], "h01", "CONFIRMED")
    assert blocked["tier"] == "RING"
    assert "competing_visual_lock" in blocked["evidence_ledger"]["blockers"]
    row["lat"] = 40
    assert gate_mod.enforce_proof_gate(board, trace, "h01", "CONFIRMED")["tier"] == "RING"
    assert gate_mod.enforce_proof_gate(board, [lookup], "h01", "RING")["tier"] == "ABSTAIN"


def test_same_image_copy_detected_and_blocked_in_gate(tmp_path: Path) -> None:
    q = _patterned_jpg(tmp_path / "q.jpg")
    exact = _patterned_jpg(tmp_path / "ref_exact.jpg")
    diff = Image.new("RGB", (128, 96), (20, 90, 40))
    ImageDraw.Draw(diff).ellipse((20, 10, 100, 85), fill=(240, 240, 240))
    diff_p = tmp_path / "ref_diff.jpg"
    diff.save(diff_p, format="JPEG")

    assert _img_dup.detect_same_image(q, exact)["same_image_match"] is True
    assert _img_dup.detect_same_image(q, diff_p, dinov2_sim=0.42)["same_image_match"] is False
    assert _img_dup.detect_same_image(q, diff_p, dinov2_sim=0.99)["same_image_match"] is True

    board = Board(tmp_path / "b.json")
    board.add_candidate("h01", "Bird", 59.0, 25.0, 1.0)
    trace = [{
        "action": "match", "ok": True,
        "args": {"candidate_id": "h01"},
        "result": {"inliers": 752, "decision": "CONFIRMED", "vpr_sim": 0.999, "same_image_match": True, "same_image_reason": "exact_sha256", "artifact_image": str(exact)},
    }]
    gate = gate_mod.enforce_proof_gate(board, trace, "h01", "CONFIRMED")
    assert gate["tier"] != "CONFIRMED"
    assert gate["downgraded"] is True
    assert "exact/near-duplicate" in gate["reasons"][0]
    assert gate["evidence_ledger"]["same_image_match"] is True
    assert "same_image_copy_ref" in gate["evidence_ledger"]["blockers"]


def test_bare_turn0_priors_do_not_pad_ring_or_timeout(tmp_path: Path) -> None:
    board = Board(tmp_path / "b.json")
    board.add_candidate("p01", "plonk 1", 35.6, 139.7, 0.5)
    board.record_evidence("p01", "prior", 0.5, "plonk", "turn0 plonk prior")
    board.add_candidate("p02", "geoclip 1", -23.5, -46.6, 0.5)
    board.record_evidence("p02", "prior", 0.5, "geoclip", "turn0 geoclip prior")

    _cid, tier, _sum, timed_out = detective._proposal([])
    assert timed_out is True
    assert tier == "ABSTAIN"

    gate = gate_mod.enforce_proof_gate(board, [], None, "RING")
    assert gate["tier"] == "ABSTAIN"


def test_verify_does_not_skip_on_abstain_inliers(tmp_path: Path) -> None:
    from geo_rails._detective_tools_base import ToolContext

    q = _patterned_jpg(tmp_path / "q.jpg")
    board = Board(tmp_path / "b.json")
    board.add_candidate("h01", "Near miss", -41.133, -71.310, 1.0)
    board.record_evidence("h01", "match_inliers", 18.0, str(q), "match decision ABSTAIN")
    ctx = ToolContext(q, tmp_path, board)
    called = []

    orig = verify_mod._ground_top_unverified
    verify_mod._ground_top_unverified = lambda *_a, **_k: (called.append(True), True)[1]
    try:
        trace = [{"action": "match", "ok": False, "args": {"candidate_id": "h01"}, "result": {"inliers": 18, "decision": "ABSTAIN"}}]
        assert verify_mod.verify_unmatched_or_top_pin(board, trace, ctx) is True
        assert called
    finally:
        verify_mod._ground_top_unverified = orig


def test_prompt_exposes_all_v3_tools_and_board_sort(tmp_path: Path) -> None:
    missing = v3_tools.ACTIONS - set(prompt_mod.TOOLS)
    assert not missing, f"v3 tools missing from prompt: {missing}"
    assert "Test competing locations" in prompt_mod.SYSTEM_PROMPT
    assert "NEVER" in prompt_mod.SYSTEM_PROMPT

    board = Board(tmp_path / "b.json")
    board.add_candidate("h01", "Rejected 12in", 10.0, 10.0, 1.0)
    board.record_evidence("h01", "match_inliers", 12.0, "a.jpg", "match decision ABSTAIN")
    board.add_candidate("h02", "Fresh Nominatim", 11.0, 11.0, 1.0)
    board.record_evidence("h02", "agent", 1.0, "nominatim:X", "nominatim:X")
    order = [r["id"] for r in prompt_mod.board_state(board)["active"]]
    assert order[0] == "h02"


def test_eval_blind_source_breakdown_and_audit_runs(tmp_path: Path) -> None:
    man_p = tmp_path / "manifest.jsonl"
    rows = [
        {"id": "c1", "image": "x", "gt_lat": 51.5, "gt_lon": -0.1, "tags": ["urban_eu"], "source": "panoramax/cc0"},
        {"id": "c2", "image": "y", "gt_lat": 59.0, "gt_lon": 25.0, "tags": ["urban_eu"], "source": "wikimedia/cc"},
    ]
    man_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = eval_blind.load_manifest(man_p)
    preds = [
        eval_blind.Prediction("c1", 51.5, -0.1, "CONFIRMED"),
        eval_blind.Prediction("c2", 59.0, 25.0, "RING"),
    ]
    metrics = eval_blind.evaluate(loaded, preds)
    assert metrics["same_provider_share_pct"] == 50.0
    assert metrics["by_source"]["panoramax/cc0"]["confirmed"] == 1
    assert metrics["by_source"]["wikimedia/cc"]["ring"] == 1

    runs = tmp_path / "runs"
    c2 = runs / "c2"
    c2.mkdir(parents=True)
    b = Board(c2 / "board.json")
    b.add_candidate("h01", "Bird", 59.0, 25.0, 1.0)
    b.save()
    (c2 / "investigate.json").write_text(json.dumps({
        "tier": "CONFIRMED",
        "proposed_tier": "CONFIRMED",
        "model_used": "test-model",
        "final": {"candidate_id": "h01", "lat": 59.0, "lon": 25.0},
        "intake": {"reverse": {"ok": True, "skipped": False}},
        "trace": [{"action": "match", "ok": True, "args": {"candidate_id": "h01"}, "result": {"inliers": 123, "decision": "CONFIRMED", "ranking": [{"dinov2_sim": 0.999}]}}],
    }), encoding="utf-8")
    audit = eval_blind.audit_runs_dir(man_p, runs)
    assert not audit["ok"]
    assert audit["missing_cases"] == 1
    assert audit["saved_metrics"]["under_100m_pct"] == 0
    assert audit["outcomes_by_radius_m"][100]["nearby_unfinished"] == 1
    assert audit["outcomes_by_radius_m"][100]["missing_case"] == 1
    assert audit["candidate_within_m"][100] == 1
    assert audit["saved_usable_within_m"][100] == 0
    assert audit["lens_ok_count"] == 1
    assert audit["confirmed_with_lens_ok_count"] == 1
    assert audit["same_image_match_confirmed_count"] == 1
    assert audit["no_finish_timeout_count"] == 1
    (runs / "extra").mkdir()
    (runs / "extra" / "investigate.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected case"):
        eval_blind.audit_runs_dir(man_p, runs)


def test_build_system_prompt_filters_disabled_tools() -> None:
    filtered = prompt_mod.build_system_prompt(frozenset({"finish", "ocr"}))
    assert "- ocr:" in filtered
    assert "- finish:" in filtered
    assert "- crop:" not in filtered
    assert "- reverse:" not in filtered
    assert "Disabled for this run:" in filtered
    assert prompt_mod.build_system_prompt(None) == prompt_mod.SYSTEM_PROMPT


def test_compact_result_keeps_same_image_and_categories() -> None:
    out = prompt_mod.compact_result({
        "ok": False,
        "action": "match",
        "same_image_match": True,
        "same_image_reason": "dinov2_sim>=0.97",
        "categories": ["bollards"],
        "invalid_category": "lake",
        "huge_blob": "x" * 500,
    })
    assert out["same_image_match"] is True
    assert out["same_image_reason"] == "dinov2_sim>=0.97"
    assert out["categories"] == ["bollards"]
    assert out["invalid_category"] == "lake"
    assert "huge_blob" not in out


def test_meta_lookup_unknown_category_includes_hint(tmp_path: Path) -> None:
    from geo_rails import _lookup_meta
    from geo_rails._detective_tools_base import ToolContext

    q = tmp_path / "q.png"
    q.write_bytes(b"")
    ctx = ToolContext(q, tmp_path, Board(tmp_path / "b.json"))
    res = _lookup_meta.run_meta_lookup(
        {"category": "lake", "keywords": "alpine rocky shore"}, ctx,
    )
    assert res.payload.get("invalid_category") == "lake"
    assert "Valid categories:" in res.payload.get("hint", "")
    assert "bollards" in res.payload.get("hint", "")


def test_overpass_intersect_error_mentions_count_and_merge_hint() -> None:
    from geo_rails import _overpass_args

    with pytest.raises(ValueError, match=r"features must contain 2 or 3 tag expressions.*got 4"):
        _overpass_args.parse_intersect({
            "anchor_lat": 51.5,
            "anchor_lon": -0.1,
            "features": ["a=1", "b=2", "c=3", "d=4"],
        })


def test_match_empty_candidates_gives_actionable_hint(tmp_path: Path) -> None:
    from geo_rails import _visual_types
    from geo_rails._detective_tools_base import ToolContext

    q = tmp_path / "q.png"
    q.write_bytes(b"")
    ctx = ToolContext(q, tmp_path, Board(tmp_path / "b.json"))
    args = _visual_types.MatchArgs("query", (), "h09", 30.0, False)
    with pytest.raises(ValueError, match=r"candidate_images must not be empty.*street\(.*h09"):
        _visual_types.resolve_match_candidates(args, ctx)


def test_geoclip_offline_raises_actionable_runtime_error(monkeypatch) -> None:
    import sys
    import types

    stubbed: dict[str, types.ModuleType] = {}
    if importlib.util.find_spec("torch") is None:
        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")
        nn_mod.Module = object
        nn_mod.Linear = object
        nn_mod.ReLU = object
        nn_mod.Sequential = object
        nn_mod.functional = types.ModuleType("torch.nn.functional")
        torch_mod.nn = nn_mod
        torch_mod.no_grad = lambda: None
        tf_mod = types.ModuleType("transformers")
        tf_mod.CLIPImageProcessor = object
        tf_mod.CLIPVisionModel = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: None)
        st_parent = types.ModuleType("safetensors")
        st_mod = types.ModuleType("safetensors.torch")
        st_mod.load_file = lambda *_a, **_k: {}
        st_parent.torch = st_mod
        hf_mod = types.ModuleType("huggingface_hub")
        hf_mod.hf_hub_download = lambda *_a, **_k: ""
        stubbed = {
            "torch": torch_mod,
            "torch.nn": nn_mod,
            "torch.nn.functional": nn_mod.functional,
            "transformers": tf_mod,
            "safetensors": st_parent,
            "safetensors.torch": st_mod,
            "huggingface_hub": hf_mod,
        }
        for name, mod in stubbed.items():
            monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.delitem(sys.modules, "geo_rails._geoclip_torch", raising=False)
    from geo_rails import _geoclip_torch

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def boom(*_a, **_k):
        raise OSError("not in local cache")

    monkeypatch.setattr(_geoclip_torch.CLIPVisionModel, "from_pretrained", boom)
    with pytest.raises(RuntimeError, match="not cached locally"):
        _geoclip_torch.ImageEncoder()


def test_duplicate_snap_cannot_move_or_promote_pin(tmp_path):
    from geo_rails._spot_snap import SnapView, SnapWinner, _apply_snap

    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "original", 51.5, -0.1)
    board.add_candidate("h02", "alternative", 51.6, 0.1)
    cand = board.candidates["h01"]
    query = _patterned_jpg(tmp_path / "q.jpg")
    copy = _patterned_jpg(tmp_path / "copy.jpg")
    view = SnapView(str(copy), 51.501, -0.1, 0.0, None)
    trace = []
    out = _apply_snap(board, trace, cand, query, SnapWinner(view, 80, 0.9, 1, "LOCK"), 1)
    assert out["same_image_match"] and not out["locked"] and not out["snapped"]
    assert (out["lat"], out["lon"], out["shift_m"]) == (51.5, -0.1, 0.0)
    assert (cand.lat, cand.lon) == (51.5, -0.1)
    assert not trace[-1]["ok"] and trace[-1]["result"]["lat"] == view.lat
    assert (trace[-1]["result"]["view_lat"], trace[-1]["result"]["view_lon"]) == (view.lat, view.lon)
    board.record_evidence("h01", "agent", 1, "text", "match decision confirmed")
    assert not gate_mod._has_decision_match(cand)
    assert prompt_mod.board_state(board)["active"][0]["id"] == "h02"
    board.record_evidence("h01", "match_inliers", 15, "other", "spot_snap STRONG")
    assert gate_mod._has_decision_match(cand)


def test_exact_copy_check_is_independent_of_pixel_variance(tmp_path):
    query, copy, other = [tmp_path / name for name in ("q.png", "copy.png", "other.png")]
    Image.new("RGB", (32, 32), "gray").save(query)
    copy.write_bytes(query.read_bytes())
    Image.new("RGB", (32, 32), "white").save(other)
    assert _img_dup.detect_same_image(query, copy)["same_image_reason"] == "exact_sha256"
    assert not _img_dup.detect_same_image(query, other)["same_image_match"]
