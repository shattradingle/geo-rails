import json
from pathlib import Path

import pytest
from PIL import Image

from geo_rails import board


def _add(board_obj, cid, share, cost, **kwargs):
    return board_obj.add_candidate(
        cid, f"site {cid}", 51.5, -0.02, probability_share=share, scan_cost=cost, **kwargs
    )


def test_exclusion_requires_artifact_and_coverage(tmp_path):
    b = board.Board(tmp_path / "board.json")
    _add(b, "a", 0.5, 1.0)
    for artifact, covers in (("", "whole district"), ("rule.png", ""), ("   ", "  ")):
        with pytest.raises(ValueError):
            b.exclude_candidate("a", "shape mismatch", artifact, covers)
    assert b.candidates["a"].status == "open"
    b.exclude_candidate("a", "shape mismatch", "rule.png", "all four sides")
    assert b.candidates["a"].status == "excluded"
    assert b.candidates["a"].excluded_artifact == "rule.png"
    assert b.candidates["a"].covers == "all four sides"


def test_priority_queue_orders_open_candidates_by_share_per_cost(tmp_path):
    b = board.Board(tmp_path / "board.json")
    _add(b, "a", 0.5, 1.0)
    _add(b, "b", 0.9, 3.0)
    _add(b, "c", 0.1, 1e-9)
    _add(b, "gone", 0.99, 0.1)
    b.exclude_candidate("gone", "river on the wrong side", "river.png", "the whole candidate")
    assert [c.id for c in b.next_targets()] == ["c", "a", "b"]
    assert [c["id"] for c in b.next_targets(limit=2)] == ["c", "a"]
    assert b.next_targets(limit=0) == []
    with pytest.raises(ValueError):
        b.next_targets(limit=-1)


def test_atomic_roundtrip_preserves_candidates_and_evidence(tmp_path):
    path = tmp_path / "case" / "board.json"
    b = board.Board(path)
    _add(b, "a", 0.6, 2.0)
    b.record_evidence("a", "LightGlue inliers", 64, "match.png", "roofline agrees")
    b.exclude_candidate("a", "not the same bridge", "sat.png", "both banks")
    assert path.is_file()
    raw = json.loads(Path(path).read_text())
    assert raw["candidates"]["a"]["status"] == "excluded"
    loaded = board.Board(path)
    cand = loaded.candidates["a"]
    assert cand.evidence[0]["artifact_path"] == "match.png"
    assert cand.inliers == 64
    assert cand.excluded_reason == "not the same bridge"
    assert list(tmp_path.glob("case/.*.json")) == []


def test_tier_classification_and_abstention(tmp_path):
    empty = board.Board(tmp_path / "empty.json")
    assert empty.finalize()["tier"] == "ABSTAIN"
    assert empty.finalize()["winner"] is None

    b = board.Board(tmp_path / "board.json")
    _add(b, "weak", 0.4, 1.0)
    assert b.finalize()["tier"] == "ABSTAIN"
    assert b.finalize()["abstained"] is True
    assert b.finalize()["top_hypothesis"] == "weak"

    b.record_evidence("weak", "lightglue_inliers", 5, "weak.png")
    assert b.finalize()["tier"] == "PLAUSIBLE"

    _add(b, "strong", 0.8, 1.0, inliers=30, vpr_sim=0.61)
    result = b.finalize()
    assert result["tier"] == "STRONG"
    assert result["winner"] == "strong"

    b.confirm_candidate("strong")
    assert b.finalize()["tier"] == "CONFIRMED"
    b.exclude_candidate("strong", "wrong", "x.png", "all")
    b.exclude_candidate("weak", "wrong", "y.png", "all")
    assert b.finalize()["tier"] == "ABSTAIN"


def test_render_proof_writes_side_by_side_png(tmp_path):
    left = Image.new("RGB", (320, 240), (200, 20, 20))
    right = Image.new("RGB", (320, 240), (20, 200, 20))
    lp, rp, out = tmp_path / "q.png", tmp_path / "m.png", tmp_path / "proof.png"
    left.save(lp)
    right.save(rp)
    result = board.render_proof(
        lp, rp, out, "HSBC / Barclays roofline", {"inliers": 64, "vpr_sim": 0.83}
    )
    assert result == out
    with Image.open(out) as im:
        assert im.format == "PNG"
        assert im.width >= 800
        assert im.height > 240 + 40
    with pytest.raises(FileNotFoundError):
        board.render_proof(tmp_path / "absent.png", rp, out, "bad", {})


def test_abstain_match_decision_blocks_pin_lock(tmp_path):
    b = board.Board(tmp_path / "board.json")
    _add(b, "looks_right", 0.9, 1.0, inliers=180, vpr_sim=0.9)
    result = b.finalize(match_decision="ABSTAIN")
    assert result["tier"] == "ABSTAIN"
    assert result["abstained"] is True
    assert result["decision"] == "ABSTAIN"
    assert result["winner"] is None
    assert result["top_hypothesis"] == "looks_right"


def test_zero_verified_evidence_is_not_plausible(tmp_path):
    b = board.Board(tmp_path / "board.json")
    _add(b, "hotspot", 1.0, 0.1)
    b.record_evidence("hotspot", "vpr_similarity", 0.0, "noise.png")
    result = b.finalize()
    assert result["tier"] == "ABSTAIN"
    assert result["abstained"] is True


def test_reset_board_ignores_stale_run_state(tmp_path):
    path = tmp_path / "board.json"
    stale = board.Board(path)
    _add(stale, "h01", 0.9, 1.0)
    fresh = board.Board(path, reset=True)
    assert fresh.candidates == {}
    fresh.add_candidate("h01", "second run", 40.0, -3.0)
    saved = json.loads(path.read_text())
    assert saved["candidates"]["h01"]["label"] == "second run"
    assert saved["candidates"]["h01"]["lat"] == pytest.approx(40.0)
