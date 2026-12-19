"""Deterministic proof gate: the model may propose, only geometry may confirm."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from . import geo_math
from .board import Board, Candidate
from .evidence_bayes import BayesianLedger

NEAR_M = 200.0
BRIEF_NEAR_M = 150.0
RING_TOOLS = frozenset({"overpass_ring", "sat_scan", "skyline", "geoclip",
                        "plonk", "nominatim", "street", "add_hypothesis",
                        "triangulate", "offstreet", "planning_photos",
                        "structural_narrow", "oblique_aerial",
                        "gsv_history", "lidar_skyline", "multi_frame_fuse", "doc_exhaust"})
CONFIRMED, RING, ABSTAIN = "CONFIRMED", "RING", "ABSTAIN"


def _finite_num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _active(board: Board) -> list[Candidate]:
    return [c for c in board.candidates.values() if c.status != "excluded"]


def _has_decision_match(cand: Candidate) -> bool:
    for ev in cand.evidence:
        note = str(ev.get("note") if isinstance(ev, dict) else ev).lower()
        if any(tag in note for tag in ("decision plausible", "decision strong", "decision lock", "decision confirmed", "spot_snap")):
            return True
    return False


def _has_positive_match(cand: Candidate) -> bool:
    return _has_decision_match(cand) or cand.vpr_sim >= 0.45


def visual_lock_ok(inliers: float, decision: str, vpr_sim: float | None = None) -> bool:
    """Require STRONG/LOCK/CONFIRMED or strong global VPR alongside >=25 inliers.

    Missing vpr_sim must never weaken the gate for non-STRONG/LOCK/CONFIRMED matches.
    """
    if inliers < 12:
        return False
    if decision in {"STRONG", "LOCK", "CONFIRMED"}:
        return True
    if inliers >= 25:
        return vpr_sim is not None and vpr_sim >= 0.65
    return False


def anchor_quality(cand: Candidate) -> int:
    """Rank semantic Wikimedia/Nominatim anchors ahead of blind street probes."""
    notes = " ".join(str(ev.get("note") if isinstance(ev, dict) else ev).lower() for ev in cand.evidence)
    if not _has_decision_match(cand) and (
        "match decision abstain" in notes or "spot_snap abstain" in notes or "country_conflict" in notes
    ):
        return -1
    if cand.label.startswith("File:") or "wikimedia geotag" in notes:
        return 2
    if "nominatim:" in notes:
        return 1
    return 0


def _result_vpr_sim(result: dict[str, Any]) -> float | None:
    sim = _finite_num(result.get("vpr_sim"))
    if sim is not None:
        return sim
    ranking = result.get("ranking")
    if isinstance(ranking, list) and ranking and isinstance(ranking[0], dict):
        return _finite_num(ranking[0].get("dinov2_sim"))
    return None


def turn0_priors(board: Board) -> tuple[Candidate, ...]:
    """Top active Turn-0 prior anchors for spatial tie-breaking."""
    priors = [
        c for c in _active(board)
        if c.id.startswith("p") and "turn0" in str(c.evidence).lower()
    ]
    priors.sort(key=lambda c: c.probability_share, reverse=True)
    return tuple(priors[:3])


def prior_proximity_score(cand: Candidate, priors: tuple[Candidate, ...] = ()) -> float:
    """Prefer h* candidates closest to Turn-0 visual priors when breaking ties."""
    if not priors or cand.id.startswith("p"):
        return 0.0
    best_m = min(geo_math.distance_m(cand.lat, cand.lon, p.lat, p.lon) for p in priors)
    return -round(best_m / 1000.0, 1) if math.isfinite(best_m) else 0.0


def _g3_tie_score(cand: Candidate, g3_scores: Mapping[str, float] | None) -> float:
    """GeoCLIP coordinate-to-image similarity: splits an exact tie, never outranks proof.

    Default ``None`` keeps the deterministic order byte-for-byte identical to the
    pre-G3 gate; a confirmed candidate keeps 0.0 so a similarity can never move it.
    """
    if not g3_scores or cand.status == "confirmed":
        return 0.0
    score = _finite_num(g3_scores.get(cand.id))
    return 0.0 if score is None else round(score, 3)


def _pick_key(
    cand: Candidate, priors: tuple[Candidate, ...] = (),
    g3_scores: Mapping[str, float] | None = None,
) -> tuple[int, int, int, int, int, int, float, int, float, float, float]:
    """Prefer confirmed/verified matches and aligned semantic anchors over noise or far ties."""
    is_confirmed = 1 if cand.status == "confirmed" else 0
    positive = 1 if _has_positive_match(cand) else 0
    has_strong_visual = 1 if (cand.inliers >= 25 or cand.vpr_sim >= 0.55 or (cand.inliers >= 12 and positive)) else 0
    is_investigated = 0 if cand.id.startswith("p") else 1
    eff_inliers = cand.inliers if cand.inliers >= 12 else 0
    non_prior_ev = sum(
        1 for ev in cand.evidence
        if "turn0" not in str(ev).lower() and "prior" not in str(ev).lower()
    )
    return (
        is_confirmed, has_strong_visual, positive, is_investigated,
        anchor_quality(cand), eff_inliers, cand.vpr_sim, non_prior_ev,
        prior_proximity_score(cand, priors), cand.probability_share,
        _g3_tie_score(cand, g3_scores),
    )


def _pick(
    board: Board, proposed_id: str | None = None,
    g3_scores: Mapping[str, float] | None = None,
) -> Candidate | None:
    active = _active(board)
    if proposed_id:
        for cand in active:
            if cand.id == proposed_id:
                return cand
        return None
    if not active:
        return None
    priors = turn0_priors(board)
    return max(active, key=lambda c: _pick_key(c, priors, g3_scores))


def _match_proof(trace: list[dict[str, Any]], cand: Candidate) -> tuple[bool, str | None]:
    for entry in trace:
        if entry.get("action") != "match" or not entry.get("ok"):
            continue
        args, result = entry.get("args"), entry.get("result")
        if not isinstance(args, dict) or not isinstance(result, dict):
            continue
        if args.get("candidate_id") != cand.id:
            continue
        if result.get("same_image_match") is True:
            continue
        inliers = _finite_num(result.get("inliers"))
        if inliers is None:
            continue
        decision = str(result.get("decision") or "")
        artifact = result.get("artifact_image")
        if visual_lock_ok(inliers, decision, _result_vpr_sim(result)):
            return True, str(artifact) if artifact else None
    return False, None


def _distinct_landmarks(landmarks: list[Any]) -> bool:
    """Require >=4 spatially distinct ground coords and >=4 distinct image pixels."""
    geo_pts: set[tuple[float, float]] = set()
    img_pts: set[tuple[float, float]] = set()
    for lm in landmarks:
        if not isinstance(lm, dict):
            return False
        lat, lon = _finite_num(lm.get("lat")), _finite_num(lm.get("lon"))
        px = _finite_num(lm.get("px", lm.get("x")))
        py = _finite_num(lm.get("py", lm.get("y")))
        if lat is None or lon is None or px is None or py is None:
            return False
        geo_pts.add((round(lat, 5), round(lon, 5)))
        img_pts.add((round(px, 1), round(py, 1)))
    return len(geo_pts) >= 4 and len(img_pts) >= 4


def _pose_proof(trace: list[dict[str, Any]], cand: Candidate) -> tuple[bool, str | None]:
    for entry in trace:
        if entry.get("action") != "pose" or not entry.get("ok"):
            continue
        args, result = entry.get("args"), entry.get("result")
        if not isinstance(args, dict) or not isinstance(result, dict):
            continue
        landmarks = args.get("landmarks")
        if not isinstance(landmarks, list) or len(landmarks) < 4:
            continue
        if not _distinct_landmarks(landmarks):
            continue
        solved = result.get("solved")
        if not isinstance(solved, dict):
            continue
        error = _finite_num(solved.get("error_radius_m"))
        lat, lon = _finite_num(solved.get("lat")), _finite_num(solved.get("lon"))
        if error is None or not (0.0 <= error <= 50.0):
            continue
        if lat is None or lon is None:
            continue
        dist = geo_math.distance_m(cand.lat, cand.lon, lat, lon)
        if not math.isfinite(dist) or dist > NEAR_M:
            continue
        return True, None
    return False, None


def _nominatim_proof(trace: list[dict[str, Any]], cand: Candidate) -> tuple[bool, str | None]:
    for entry in trace:
        if entry.get("action") != "nominatim" or not entry.get("ok"):
            continue
        result = entry.get("result")
        if not isinstance(result, dict):
            continue
        rows = result.get("candidates")
        if not isinstance(rows, list):
            continue
        exact = any(
            isinstance(row, dict) and row.get("candidate_id") == cand.id
            for row in rows
        )
        if not exact:
            continue
        if _has_confirming_visual(trace, cand):
            return True, None
    return False, None


def _has_confirming_visual(trace: list[dict[str, Any]], cand: Candidate) -> bool:
    """Require a passing geometric match; mere street-view existence is never proof."""
    for entry in trace:
        if entry.get("action") != "match" or not entry.get("ok"):
            continue
        args, result = entry.get("args"), entry.get("result")
        if not isinstance(args, dict) or not isinstance(result, dict):
            continue
        if args.get("candidate_id") != cand.id:
            continue
        if result.get("same_image_match") is True:
            continue
        inliers = _finite_num(result.get("inliers"))
        if inliers is None:
            continue
        decision = str(result.get("decision") or "ABSTAIN")
        if visual_lock_ok(inliers, decision, _result_vpr_sim(result)):
            return True
    return False


def _is_bare_turn0_prior(cand: Candidate) -> bool:
    if not cand.id.startswith("p"):
        return False
    return all(
        any(tok in str(ev).lower() for tok in ("turn0", "prior"))
        for ev in (cand.evidence or ())
    )


def _has_non_prior_evidence(cand: Candidate) -> bool:
    return any(
        "turn0" not in str(ev).lower() and "prior" not in str(ev).lower()
        for ev in cand.evidence
    )


def _ring_support(trace: list[dict[str, Any]], board: Board) -> list[str]:
    reasons: list[str] = []
    for entry in trace:
        action = entry.get("action")
        if action in RING_TOOLS and entry.get("ok"):
            reasons.append(f"{action} narrowed the search")
    investigated = [c for c in _active(board) if not _is_bare_turn0_prior(c)]
    if len(investigated) >= 2:
        reasons.append("multiple converging hypotheses")
    if any(_has_non_prior_evidence(c) for c in _active(board)):
        reasons.append("active candidate carries evidence")
    return list(dict.fromkeys(reasons))


def _record_match_ledger(
    ledger: BayesianLedger, cand_id: str, entry: dict[str, Any],
    res: dict[str, Any],
) -> bool:
    if res.get("same_image_match") is True:
        ledger.add_evidence(
            cand_id, 5.0, "traced_copy", "reference",
            artifact_path=str(res.get("artifact_image") or ""),
            note=f"exact/near-duplicate copy ({res.get('same_image_reason')})",
        )
        return True
    if not entry.get("ok"):
        ledger.add_evidence(
            cand_id, 0.4, "observation", "geometry",
            note=f"match failed/abstain: {res.get('decision') or res.get('error')}",
            is_contradiction=True,
        )
        return False
    inl = _finite_num(res.get("inliers")) or 0.0
    dec = str(res.get("decision") or "ABSTAIN")
    if visual_lock_ok(inl, dec, _result_vpr_sim(res)):
        ledger.add_evidence(
            cand_id, min(100.0, max(12.0, inl)), "verified_reference", "geometry",
            artifact_path=str(res.get("artifact_image") or ""),
            features=("inliers", "vpr_sim", "ransac_decision"),
            note=f"match {dec} {int(inl)} inliers",
        )
    else:
        ledger.add_evidence(
            cand_id, 2.0, "observation", "image",
            note=f"match {dec} {int(inl)} inliers (below lock)",
        )
    return False


def _record_other_ledger(
    ledger: BayesianLedger, cand_id: str, act: Any,
    args: dict[str, Any], res: dict[str, Any],
) -> None:
    if act == "pose" and isinstance(res.get("solved"), dict):
        err = _finite_num(res["solved"].get("error_radius_m"))
        if err is not None and 0.0 <= err <= 50.0 and _distinct_landmarks(args.get("landmarks") or []):
            ledger.add_evidence(
                cand_id, 40.0, "computed", "geometry",
                note=f"pose resection err={err:.1f}m",
            )
    elif act == "nominatim":
        rows = res.get("candidates")
        if isinstance(rows, list) and any(isinstance(r, dict) and r.get("candidate_id") == cand_id for r in rows):
            ledger.add_evidence(cand_id, 12.0, "zoomed_ocr", "text", note="exact nominatim hit")
    elif act in {"street", "offstreet", "planning_photos", "gsv_history", "doc_exhaust"}:
        if res.get("candidate_id") == cand_id and int(res.get("count") or 0) > 0:
            ledger.add_evidence(cand_id, 2.5, "observation", "reference", note=f"{act} views available")


def _record_trace_ledger(
    ledger: BayesianLedger, cand_id: str, trace: list[dict[str, Any]],
) -> bool:
    same_copy = False
    for entry in trace:
        if not isinstance(entry, dict):
            continue
        act = entry.get("action")
        args = entry.get("args") if isinstance(entry.get("args"), dict) else {}
        res = entry.get("result") if isinstance(entry.get("result"), dict) else {}
        if act == "match" and args.get("candidate_id") == cand_id:
            same_copy = _record_match_ledger(ledger, cand_id, entry, res) or same_copy
        elif entry.get("ok"):
            _record_other_ledger(ledger, cand_id, act, args, res)
    return same_copy


def build_evidence_ledger(
    board: Board, trace: list[dict[str, Any]], target_id: str,
) -> dict[str, Any]:
    """Compute a calibrated open-world Bayesian verdict for ``target_id``."""
    active = _active(board)
    ledger = BayesianLedger(unlisted_prior=0.25)
    for c in active:
        weight = max(0.05, float(c.probability_share or 0.1))
        ledger.add_candidate(c.id, prior_weight=weight)
    same_copy = _record_trace_ledger(ledger, target_id, trace)
    for other in active:
        if other.id != target_id and (
            other.status == "excluded" or other.inliers > 0 or _has_non_prior_evidence(other)
        ):
            ledger.record_rival_test(target_id, other.id)
    for excl in board.candidates.values():
        if excl.status == "excluded" and excl.id != target_id:
            if excl.id not in ledger.priors:
                ledger.add_candidate(excl.id, prior_weight=0.05)
            ledger.record_rival_test(target_id, excl.id)
    verdict = ledger.confidence_verdict(target_id)
    verdict["same_image_match"] = same_copy
    if same_copy and "same_image_copy_ref" not in verdict["blockers"]:
        verdict["blockers"].append("same_image_copy_ref")
    return verdict


def _proof_for(cand: Candidate, trace: list[dict[str, Any]]) -> tuple[bool, str | None]:
    checks = (_match_proof, _pose_proof, _nominatim_proof)
    for check in checks:
        ok, artifact = check(trace, cand)
        if ok:
            return True, artifact
    return False, None


def enforce_proof_gate(
    board: Board, trace: list[dict[str, Any]],
    proposed_id: str | None, proposed_tier: str,
    g3_scores: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return the only tier the evidence can support, with a written reason."""
    cand = _pick(board, proposed_id, g3_scores)
    if cand is None:
        return {"tier": ABSTAIN, "candidate_id": None, "lat": None, "lon": None,
                "label": None, "reasons": ["no active candidate"],
                "downgraded": proposed_tier != ABSTAIN, "proposed_tier": proposed_tier,
                "proof_artifact": None}
    base = {"candidate_id": cand.id, "lat": cand.lat, "lon": cand.lon,
            "label": cand.label, "proposed_tier": proposed_tier,
            "evidence_ledger": build_evidence_ledger(board, trace, cand.id)}
    same_copy = bool(base["evidence_ledger"].get("same_image_match"))
    verified, artifact = _proof_for(cand, trace)
    if proposed_tier == CONFIRMED and verified:
        return {**base, "tier": CONFIRMED, "downgraded": False,
                "reasons": ["real geometric/visual proof passed"],
                "proof_artifact": artifact}
    ring = _ring_support(trace, board)
    if proposed_tier == ABSTAIN:
        return {**base, "tier": ABSTAIN, "downgraded": False,
                "reasons": ["model abstained"], "proof_artifact": None}
    if proposed_tier == CONFIRMED:
        tier = RING if ring else ABSTAIN
        why = (
            ["CONFIRMED refused: matched reference is an exact/near-duplicate copy of query image"]
            if same_copy and not verified
            else ["CONFIRMED refused: no LOCK/pose/Nominatim+visual proof"]
        )
        return {**base, "tier": tier, "downgraded": True,
                "reasons": [*why, *ring], "proof_artifact": artifact}
    tier = RING if ring else ABSTAIN
    return {**base, "tier": tier, "downgraded": tier != RING,
            "reasons": ring or ["no narrowing evidence"], "proof_artifact": artifact}
