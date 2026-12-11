"""Deterministic proof gate: the model may propose, only geometry may confirm."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from . import geo_math
from .board import Board, Candidate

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
    """Require STRONG/LOCK/CONFIRMED or strong global VPR alongside >=25 inliers."""
    if inliers < 12:
        return False
    if decision in {"STRONG", "LOCK", "CONFIRMED"}:
        return True
    if inliers >= 25:
        return vpr_sim is None or vpr_sim >= 0.65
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
        inliers = _finite_num(result.get("inliers"))
        if inliers is None:
            continue
        decision = str(result.get("decision") or "")
        artifact = result.get("artifact_image")
        if visual_lock_ok(inliers, decision, _result_vpr_sim(result)):
            return True, str(artifact) if artifact else None
    return False, None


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
    match_attempted = False
    street_seen = False
    for entry in trace:
        action = entry.get("action")
        args = entry.get("args")
        result = entry.get("result")
        if action == "match" and isinstance(args, dict) and args.get("candidate_id") == cand.id:
            match_attempted = True
            if isinstance(result, dict):
                inliers = int(result.get("inliers") or 0)
                decision = str(result.get("decision") or "ABSTAIN")
                if visual_lock_ok(inliers, decision, _result_vpr_sim(result)):
                    return True
        if (entry.get("ok") and action in {"street", "offstreet", "planning_photos", "gsv_history", "doc_exhaust"}
                and isinstance(result, dict)
                and result.get("candidate_id") == cand.id
                and int(result.get("count") or 0) > 0):
            street_seen = True
    # Never rubber-stamp a failed (ABSTAIN) geometric match just because street views exist.
    return street_seen and not match_attempted


def _ring_support(trace: list[dict[str, Any]], board: Board) -> list[str]:
    reasons: list[str] = []
    for entry in trace:
        action = entry.get("action")
        if action in RING_TOOLS and entry.get("ok"):
            reasons.append(f"{action} narrowed the search")
    if len(_active(board)) >= 2:
        reasons.append("multiple converging hypotheses")
    if any(c.evidence for c in _active(board)):
        reasons.append("active candidate carries evidence")
    return list(dict.fromkeys(reasons))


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
            "label": cand.label, "proposed_tier": proposed_tier}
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
        why = ["CONFIRMED refused: no LOCK/pose/Nominatim+visual proof"]
        return {**base, "tier": tier, "downgraded": True,
                "reasons": [*why, *ring], "proof_artifact": artifact}
    tier = RING if ring else ABSTAIN
    return {**base, "tier": tier, "downgraded": tier != RING,
            "reasons": ring or ["no narrowing evidence"], "proof_artifact": artifact}
