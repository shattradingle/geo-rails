"""The automatic last action still needs a real dispatch and a proof-gated verdict."""
import json

import pytest
from PIL import Image

from geo_rails import detective
from geo_rails._detective_decision import grounded_finish
from geo_rails._detective_tools import ToolResult
from geo_rails.board import Board

OCR = {"ocr": {"ok": True, "lines": [{"text": "East Station", "confidence": 0.95}]}}
PRIOR = {"geoclip": {"ok": True, "hotspots": [{"lat": 51.1, "lon": 0.1}]}}


def mapped(board, cid="h01", lat=51.0, **extra):
    board.add_candidate(cid, "East Station", lat, 0.1)
    row = dict(candidate_id=cid, display_name="East Station, Town", lat=lat, lon=0.1, **extra)
    return {"action": "nominatim", "ok": True, "result": {"candidates": [row]}}


def lock(cid="h01", lat=51.0, **extra):
    return {"action": "match", "args": {"candidate_id": cid}, "ok": True,
            "result": dict(candidate_id=cid, decision="LOCK", inliers=60,
                           view_lat=lat, view_lon=0.1, **extra)}


def test_needs_mapped_evidence_and_independent_support(tmp_path):
    board = Board(tmp_path / "board.json")
    row = mapped(board)
    assert grounded_finish(board, [], PRIOR) is None
    assert grounded_finish(board, [row], {}) is None
    assert grounded_finish(board, [row], PRIOR).args["proposed_tier"] == "RING"
    assert grounded_finish(board, [row], OCR).args["proposed_tier"] == "RING"
    assert grounded_finish(board, [row, row, mapped(board, "h02", 51.11)], PRIOR) is None


@pytest.mark.parametrize("case", ["conflict", "offset", "failed", "excluded", "copy", "crop", "rival"])
def test_refuse_unsafe_last_action(tmp_path, case):
    board = Board(tmp_path / "board.json")
    row = mapped(board)
    trace = [row]
    intake = OCR
    if case == "conflict":
        row["result"]["candidates"][0]["country_conflict"] = "meta_mismatch"
    if case == "failed":
        row["ok"] = False
    if case == "offset":
        row["result"]["candidates"][0]["lat"] += 1
    if case == "excluded":
        board.exclude_candidate("h01", "contradiction", "proof", "site")
    if case == "copy":
        trace.append(lock(same_image_match=True))
    if case == "crop":
        intake = {}
        trace.insert(0, {"action": "ocr", "args": {"image": "reference"},
                         "ok": True, "result": OCR["ocr"]})
    if case == "rival":
        board.add_candidate("h02", "Elsewhere", 53, 0.1)
        trace.extend([lock(), lock("h02", 53)])
    assert grounded_finish(board, trace, intake) is None


def test_proof_gate_controls_geometry_tier(tmp_path):
    board = Board(tmp_path / "board.json")
    trace = [mapped(board), lock()]
    for intake in ({}, OCR):
        act = grounded_finish(board, trace, intake)
        gate = detective.enforce_proof_gate(board, detective.with_intake_ocr(trace, intake),
                                            "h01", "CONFIRMED")
        assert act.args["proposed_tier"] == gate["tier"]


@pytest.mark.parametrize("allow_finish", [True, False])
def test_last_slot_dispatch_is_charged_and_attributed(tmp_path, monkeypatch, allow_finish):
    photo = tmp_path / "query.jpg"
    Image.new("RGB", (300, 200)).save(photo)
    calls = []
    real_dispatch = detective.dispatch

    def model(*args, **kwargs):
        calls.append(1)
        return json.dumps({"action": "nominatim", "args": {"query": "East Station"}})

    def dispatch(action, args, ctx):
        if action == "nominatim":
            return ToolResult(action, True, mapped(ctx.board)["result"])
        return real_dispatch(action, args, ctx)

    monkeypatch.setattr(detective, "run_turn0_intake", lambda *args: OCR)
    monkeypatch.setattr(detective, "dispatch", dispatch)
    payload = detective.investigate(
        str(photo), str(tmp_path / "run"), llm_fn=model, settings=detective._offline_settings(),
        max_steps=2, auto_intake=True, allowed_tools={"finish", "nominatim"} if allow_finish else {"nominatim"},
        g3_tiebreak=False,
    )
    assert payload["steps"] == 2
    assert payload["model_proposal"] is None
    assert payload["timeout_no_finish"] is not allow_finish
    if allow_finish:
        assert len(calls) == 1
        assert payload["tier"] == "RING"
        assert payload["grounded_proposal"]["candidate_id"] == "h01"
        assert payload["trace"][-1]["result"]["finished"]
    else:
        assert len(calls) == 2
        assert "grounded_proposal" not in payload


@pytest.mark.parametrize("case", ["verified", "copy", "no_text", "rival", "abstain"])
def test_staged_verification_requires_unique_full_proof(tmp_path, monkeypatch, case):
    board = Board(tmp_path / "board.json")
    trace = [mapped(board)]
    board.add_candidate("h02", "Initial proposal", 53, 0.1)

    reference = tmp_path / "view.png"
    Image.new("RGB", (100, 100)).save(reference)

    def stage(board, trace, ctx):
        trace.append(lock(same_image_match=case == "copy", artifact_image=str(reference)))
        if case == "rival":
            trace.append(lock("h02", lat=53))
        return True

    monkeypatch.setattr(detective, "verify_unmatched_or_top_pin", stage)
    monkeypatch.setattr(detective, "maybe_spot_snap",
                        lambda *args: {"ran": True, "candidate_id": args[3]})
    result = detective._verify_proposal(board, trace, None, {} if case == "no_text" else OCR,
                                        "h02", "ABSTAIN" if case == "abstain" else "RING")
    if case == "verified":
        assert result["locked"] and not result["ran"]
        assert result["candidate_id"] == "h01"
    else:
        assert result["ran"] and result["candidate_id"] == "h02"
