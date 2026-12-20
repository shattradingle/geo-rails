"""Spend the last action on an unambiguous, already grounded proposal."""

from ._detective_actions import Action
from ._detective_gate import (
    CONFIRMED,
    RING,
    _active,
    _finite_num,
    _near_hit,
    _proof_for,
    _text_anchor,
    enforce_proof_gate,
    with_intake_ocr,
)
from .board import Board, Candidate
from .geo_math import distance_m


def _near_prior(cand: Candidate, intake: dict) -> bool:
    for key in ("plonk", "geoclip"):
        result = intake.get(key) or {}
        if not result.get("ok") or not result.get("hotspots"):
            continue
        top = result["hotspots"][0]
        lat, lon = _finite_num(top.get("lat")), _finite_num(top.get("lon"))
        if (lat is not None and lon is not None and abs(lat) <= 90 and abs(lon) <= 180
                and distance_m(lat, lon, cand.lat, cand.lon) <= 25_000):
            return True
    return False


def _reason(cand: Candidate, evidence: list[dict], intake: dict) -> str | None:
    if _proof_for(cand, evidence)[0]:
        return "Geometric evidence at the candidate"
    mapped = [row for e in evidence if e.get("ok") and e.get("action") == "nominatim"
              for row in e["result"].get("candidates") or []
              if isinstance(row, dict) and _near_hit(row, cand)]
    if not mapped or any(row.get("country_conflict") for row in mapped):
        return None
    if _text_anchor(evidence, cand):
        return "Query text matches the mapped name"
    if _near_prior(cand, intake):
        return "Named map result within 25 km of a leading image prior"
    return None


def grounded_finish(board: Board, trace: list[dict], intake: dict | None) -> Action | None:
    """Leave ambiguous decisions to the model. Never use a prior by itself."""
    evidence = with_intake_ocr(trace, intake)
    choices = []
    for cand in _active(board):
        reason = _reason(cand, evidence, intake or {})
        if not reason:
            continue
        gate = enforce_proof_gate(board, evidence, cand.id, CONFIRMED)
        ledger = gate["evidence_ledger"]
        if ledger["same_image_match"] or {"active_contradiction", "competing_visual_lock"}.intersection(
            ledger["blockers"]
        ):
            continue
        if gate["tier"] in (CONFIRMED, RING):
            choices.append(Action("Use the remaining action for a grounded proposal", "finish", {
                "candidate_id": cand.id, "proposed_tier": gate["tier"], "summary": reason,
            }))
    confirmed = [a for a in choices if a.args["proposed_tier"] == CONFIRMED]
    best = confirmed or choices
    return best[0] if len(best) == 1 else None
