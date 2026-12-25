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
        if not isinstance(ev, dict) or ev.get("source") != "match_inliers":
            continue
        note = str(ev.get("note")).strip().lower()
        if any(note in (f"match decision {tag}", f"spot_snap {tag}")
               for tag in ("plausible", "strong", "lock", "confirmed")):
            return True
    return False


def _has_abstain_only_match(cand: Candidate) -> bool:
    """True when match/spot_snap ran on ``cand`` and only returned ABSTAIN or a copy."""
    if _has_decision_match(cand):
        return False
    for ev in cand.evidence:
        if not isinstance(ev, dict):
            continue
        source = ev.get("source")
        note = str(ev.get("note") or "").strip().lower()
        if source == "same_image_copy":
            return True
        if source == "match_inliers" and any(
            tag in note for tag in ("match decision abstain", "spot_snap abstain")
        ):
            return True
    return False


def _has_positive_match(cand: Candidate) -> bool:
    if _has_abstain_only_match(cand):
        return False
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
    abstain_only = _has_abstain_only_match(cand)
    positive = 1 if _has_positive_match(cand) else 0
    has_strong_visual = (
        1
        if (
            not abstain_only
            and (cand.inliers >= 25 or cand.vpr_sim >= 0.55 or (cand.inliers >= 12 and positive))
        )
        else 0
    )
    is_investigated = 0 if cand.id.startswith("p") else 1
    eff_inliers = cand.inliers if (not abstain_only and cand.inliers >= 12) else 0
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


def _bound_match(result: dict, cand: Candidate) -> bool:
    if result.get("candidate_id", cand.id) != cand.id:
        return False
    return _near_hit({"candidate_id": cand.id, "lat": result.get("view_lat"),
                      "lon": result.get("view_lon")}, cand)


def _match_proof(trace: list[dict[str, Any]], cand: Candidate) -> tuple[bool, str | None]:
    for entry in trace:
        if entry.get("action") != "match" or not entry.get("ok"):
            continue
        args, result = entry.get("args"), entry.get("result")
        if not isinstance(args, dict) or not isinstance(result, dict):
            continue
        if args.get("candidate_id") != cand.id or not _bound_match(result, cand):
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


def _near_hit(row: dict, cand: Candidate) -> bool:
    if row.get("candidate_id") != cand.id:
        return False
    lat, lon = _finite_num(row.get("lat")), _finite_num(row.get("lon"))
    return (lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180
            and geo_math.distance_m(lat, lon, cand.lat, cand.lon) <= NEAR_M)


def _locations(res: dict) -> list:
    if isinstance(res.get("candidates"), list):
        return res["candidates"]
    return [dict(hit, candidate_id=cid) for hit, cid in
            zip(res.get("hits") or [], res.get("registered") or [], strict=False)
            if isinstance(hit, dict)]


def _ring_support(trace: list[dict[str, Any]], cand: Candidate) -> list[str]:
    reasons = []
    for entry in trace:
        res = entry.get("result")
        if not entry.get("ok") or not isinstance(res, dict):
            continue
        action = entry.get("action")
        if action == "match" and (entry.get("args") or {}).get("candidate_id") == cand.id:
            if _bound_match(res, cand) and not res.get("same_image_match") and res.get("decision") in {
                "PLAUSIBLE", "STRONG", "LOCK", "CONFIRMED",
            } and (_finite_num(res.get("inliers")) or 0) >= 8:
                reasons.append("candidate has visual correspondence")
        elif action in {"nominatim", "overpass_intersect", "overpass_ring", "sat_scan"}:
            rows = _locations(res)
            if any(isinstance(r, dict) and _near_hit(r, cand) for r in rows):
                reasons.append(f"{action} returned this location")
    return list(dict.fromkeys(reasons))


def _record_match_ledger(
    ledger: BayesianLedger, cand_id: str, entry: dict[str, Any],
    res: dict[str, Any], *, superseded_by_lock: bool = False,
) -> bool:
    if res.get("same_image_match") is True:
        ledger.add_evidence(
            cand_id, 5.0, "traced_copy", "reference",
            artifact_path=str(res.get("artifact_image") or ""),
            note=f"exact/near-duplicate copy ({res.get('same_image_reason')})",
        )
        return True
    if not entry.get("ok"):
        # An earlier ABSTAIN from a non-overlapping camera angle is resolved once a
        # bound, non-duplicate geometric lock succeeds on the same candidate.
        if superseded_by_lock and str(res.get("decision") or "").upper() == "ABSTAIN":
            return False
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
    return False


def with_intake_ocr(trace: list[dict], intake: dict | None) -> list[dict]:
    ocr = (intake or {}).get("ocr") or {}
    return [{"action": "ocr", "ok": ocr.get("ok"), "result": ocr}, *trace] if ocr else trace


def _ocr_text(res: dict) -> set[str]:
    texts = set()
    for line in res.get("lines") or []:
        if isinstance(line, dict) and (_finite_num(line.get("confidence")) or 0) >= 0.85:
            text = str(line.get("text") or "").strip().casefold()
            if sum(c.isalnum() for c in text) >= 6:
                texts.add(text)
    return texts


def _text_anchor(trace: list[dict], cand: Candidate) -> bool:
    """Require query OCR to agree with a mapped feature at the proposed location."""
    seen = set()
    for entry in trace:
        res = entry.get("result")
        if not entry.get("ok") or not isinstance(res, dict):
            continue
        if entry.get("action") == "ocr" and (entry.get("args") or {}).get("image", "query") == "query":
            seen.update(_ocr_text(res))
        elif entry.get("action") == "nominatim":
            for row in res.get("candidates") or []:
                if isinstance(row, dict) and _near_hit(row, cand):
                    names = {part.strip().casefold() for part in str(row.get("display_name") or "").split(",")}
                    if seen & names:
                        return True
    return False


def _center_near(res: dict[str, Any], cand: Candidate) -> bool:
    center = res.get("center")
    if not isinstance(center, list | tuple) or len(center) != 2:
        return False
    lat, lon = _finite_num(center[0]), _finite_num(center[1])
    return (
        lat is not None
        and lon is not None
        and abs(lat) <= 90
        and abs(lon) <= 180
        and geo_math.distance_m(lat, lon, cand.lat, cand.lon) <= NEAR_M
    )


def _map_corroboration(trace: list[dict[str, Any]], cand: Candidate) -> str | None:
    """Return an independent spatial/map tool name corroborating ``cand`` within NEAR_M."""
    for entry in trace:
        res = entry.get("result")
        if not entry.get("ok") or not isinstance(res, dict):
            continue
        action = str(entry.get("action") or "")
        if action in {"overpass_intersect", "overpass_ring", "sat_scan"}:
            if any(isinstance(r, dict) and _near_hit(r, cand) for r in _locations(res)):
                return f"{action} spatial hit"
    return None


def _physics_corroboration(trace: list[dict[str, Any]], cand: Candidate) -> str | None:
    """Return a corroborated physics check (shadow/skyline/celestial/calib) near ``cand``."""
    for entry in trace:
        res = entry.get("result")
        if not entry.get("ok") or not isinstance(res, dict):
            continue
        action = str(entry.get("action") or "")
        if not _center_near(res, cand):
            continue
        if action == "sun":
            check = res.get("shadow_check")
            if isinstance(check, dict) and check.get("plausible") is True:
                return "sun shadow azimuth plausible"
        elif action in {"skyline", "lidar_skyline"}:
            if (_finite_num(res.get("score")) or 0.0) >= 0.25:
                return f"{action} horizon match"
        elif action in {"shadow", "celestial", "camera_calib"}:
            if res.get("plausible") is True or res.get("consistent") is True:
                return f"{action} physics check"
    return None


def _reference_corroboration(trace: list[dict[str, Any]], cand: Candidate) -> str | None:
    """Return an independent geocoder/reverse anchor matching ``cand`` within NEAR_M."""
    for entry in trace:
        res = entry.get("result")
        if not entry.get("ok") or not isinstance(res, dict):
            continue
        action = str(entry.get("action") or "")
        if action in {"nominatim", "reverse"}:
            if any(isinstance(r, dict) and _near_hit(r, cand) for r in _locations(res)):
                return f"{action} geo anchor"
    return None


def _record_corroboration(ledger: BayesianLedger, cand: Candidate, trace: list[dict]) -> None:
    if _pose_proof(trace, cand)[0]:
        ledger.add_evidence(cand.id, 40.0, "computed", "geometry", note="landmark resection")
    if _text_anchor(trace, cand):
        ledger.add_evidence(cand.id, 12.0, "zoomed_ocr", "text", note="OCR agrees with mapped name")
    if map_note := _map_corroboration(trace, cand):
        ledger.add_evidence(cand.id, 6.0, "observation", "map", note=map_note)
    if phys_note := _physics_corroboration(trace, cand):
        ledger.add_evidence(cand.id, 6.0, "observation", "physics", note=phys_note)
    if ref_note := _reference_corroboration(trace, cand):
        ledger.add_evidence(cand.id, 6.0, "observation", "reference", note=ref_note)


def _record_trace_ledger(ledger: BayesianLedger, board: Board, cand: Candidate, trace: list[dict]) -> bool:
    same_copy = False
    target_locked = _match_proof(trace, cand)[0]
    _record_corroboration(ledger, cand, trace)
    for entry in trace:
        if entry.get("action") != "match":
            continue
        args, res = entry.get("args"), entry.get("result")
        if not isinstance(args, dict) or not isinstance(res, dict) or res.get("error"):
            continue
        cid = args.get("candidate_id")
        if cid == cand.id and (res.get("same_image_match") is True or _bound_match(res, cand)):
            same_copy = (
                _record_match_ledger(
                    ledger, cid, entry, res, superseded_by_lock=target_locked,
                )
                or same_copy
            )
        elif (isinstance(cid, str) and cid != cand.id and cid in ledger.priors
              and res.get("ranking") and not res.get("same_image_match")
              and _bound_match(res, board.candidates[cid])):
            ledger.record_rival_test(cand.id, cid)
            _record_match_ledger(ledger, cid, entry, res)
    return same_copy


def build_evidence_ledger(
    board: Board, trace: list[dict[str, Any]], target_id: str,
) -> dict[str, Any]:
    """Compute an uncalibrated heuristic evidence verdict gated by deterministic checks."""
    active = _active(board)
    ledger = BayesianLedger(unlisted_prior=0.25)
    for c in active:
        weight = max(0.05, float(c.probability_share or 0.1))
        ledger.add_candidate(c.id, prior_weight=weight)
    same_copy = _record_trace_ledger(ledger, board, board.candidates[target_id], trace)
    verdict = ledger.confidence_verdict(target_id)
    target = board.candidates[target_id]
    if any(c.id != target_id and geo_math.distance_m(c.lat, c.lon, target.lat, target.lon) > NEAR_M
           and _match_proof(trace, c)[0] for c in active):
        verdict["blockers"].append("competing_visual_lock")
    verdict["calibrated"] = False
    verdict["same_image_match"] = same_copy
    if same_copy and "same_image_copy_ref" not in verdict["blockers"]:
        verdict["blockers"].append("same_image_copy_ref")
    if verdict["blockers"] and verdict["confidence"] == "HIGH":
        verdict["confidence"] = "MEDIUM"
    return verdict


def _proof_for(cand: Candidate, trace: list[dict[str, Any]]) -> tuple[bool, str | None]:
    checks = (_match_proof, _pose_proof)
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
    verdict = base["evidence_ledger"]
    eligible = verdict["confidence"] == "HIGH" and not verdict["blockers"]
    if proposed_tier == CONFIRMED and verified and eligible:
        return {**base, "tier": CONFIRMED, "downgraded": False,
                "reasons": ["real geometric/visual proof passed"],
                "proof_artifact": artifact}
    ring = ["geometric evidence"] if verified else _ring_support(trace, cand)
    if proposed_tier == ABSTAIN:
        return {**base, "tier": ABSTAIN, "downgraded": False,
                "reasons": ["model abstained"], "proof_artifact": None}
    if proposed_tier == CONFIRMED:
        tier = RING if ring else ABSTAIN
        why = (
            ["CONFIRMED refused: matched reference is an exact/near-duplicate copy of query image"]
            if same_copy
            else ["CONFIRMED refused: no geometric proof"] if not verified
            else ["CONFIRMED refused: " + ", ".join(verdict["blockers"] or ["low posterior"])]
        )
        return {**base, "tier": tier, "downgraded": True,
                "reasons": [*why, *ring], "proof_artifact": artifact}
    tier = RING if ring else ABSTAIN
    return {**base, "tier": tier, "downgraded": tier != RING,
            "reasons": ring or ["no narrowing evidence"], "proof_artifact": artifact}
