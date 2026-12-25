"""Uncalibrated heuristic evidence ledger with lineage & rival-control gating.

Uses log-odds aggregation with heuristic priors and status-capped likelihood
ratios (not empirically calibrated probabilities) to enforce structural
evidence discipline alongside deterministic geometric verification:
- Status-capped likelihood ratios (inferred <=3, observation <=6, metadata <=20,
  computed/zoomed_ocr <=50, verified_reference <=100)
- Independent-lineage diminishing returns so correlated cues in one lineage
  cannot inflate the heuristic score
- Open-world ``__unlisted__`` probability mass so a lone weak candidate cannot
  hit 99% heuristic score
- Rival-control gate requiring either a tested rival or >=2 decisive lineages
  before granting HIGH tier
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DECISIVE_STATUSES",
    "LINEAGES",
    "STATUS_LR_CAPS",
    "BayesianLedger",
    "EvidenceItem",
]

STATUS_LR_CAPS: dict[str, float] = {
    "inferred": 3.0,
    "engine_label": 3.0,
    "observation": 6.0,
    "third_party": 10.0,
    "metadata": 20.0,
    "traced_copy": 20.0,
    "computed": 50.0,
    "zoomed_ocr": 50.0,
    "verified_reference": 100.0,
}

DECISIVE_STATUSES = frozenset(
    {"metadata", "traced_copy", "computed", "zoomed_ocr", "verified_reference"}
)

LINEAGES = frozenset(
    {"image", "text", "metadata", "web", "engine", "map", "reference", "geometry", "physics"}
)

UNLISTED_ID = "__unlisted__"


@dataclass(frozen=True)
class EvidenceItem:
    candidate_id: str
    lr: float
    status: str
    lineage: str
    artifact_path: str = ""
    note: str = ""
    features: tuple[str, ...] = ()
    is_contradiction: bool = False

    def effective_lr(self) -> float:
        """Apply status cap and 3-feature audit bar for verified_reference."""
        cap = STATUS_LR_CAPS[self.status]
        if self.status == "verified_reference":
            clean_feats = [f.strip() for f in self.features if f.strip()]
            if len(clean_feats) < 3 or not self.artifact_path.strip():
                cap = STATUS_LR_CAPS["observation"]
        clamped = max(1.0 / cap, min(cap, self.lr))
        return clamped


@dataclass
class BayesianLedger:
    """Uncalibrated heuristic open-world evidence ledger with lineage & rival checks."""

    unlisted_prior: float = 0.25
    priors: dict[str, float] = field(default_factory=dict)
    items: list[EvidenceItem] = field(default_factory=list)
    rivals_tested: dict[str, set[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.unlisted_prior) or not 0.01 <= self.unlisted_prior <= 0.95:
            raise ValueError("unlisted_prior must be in [0.01, 0.95]")

    def add_candidate(self, candidate_id: str, prior_weight: float = 1.0) -> None:
        cid = candidate_id.strip()
        if not cid or cid == UNLISTED_ID:
            raise ValueError(f"invalid candidate_id: {candidate_id!r}")
        if not math.isfinite(prior_weight) or prior_weight <= 0.0:
            raise ValueError("prior_weight must be finite and positive")
        self.priors[cid] = float(prior_weight)

    def add_evidence(
        self,
        candidate_id: str,
        lr: float,
        status: str,
        lineage: str,
        *,
        artifact_path: str = "",
        note: str = "",
        features: tuple[str, ...] = (),
        is_contradiction: bool = False,
    ) -> EvidenceItem:
        if candidate_id not in self.priors:
            raise ValueError(f"unknown candidate: {candidate_id!r}")
        if status not in STATUS_LR_CAPS:
            raise ValueError(f"unknown status: {status!r}")
        if lineage not in LINEAGES:
            raise ValueError(f"unknown lineage: {lineage!r}")
        if isinstance(lr, bool) or not math.isfinite(lr) or lr <= 0.0:
            raise ValueError(f"lr must be finite and positive: {lr!r}")
        item = EvidenceItem(
            candidate_id=candidate_id,
            lr=float(lr),
            status=status,
            lineage=lineage,
            artifact_path=artifact_path.strip(),
            note=note.strip(),
            features=tuple(features),
            is_contradiction=bool(is_contradiction) or lr < 1.0,
        )
        self.items.append(item)
        return item

    def record_rival_test(self, candidate_id: str, rival_id: str) -> None:
        if candidate_id not in self.priors or rival_id not in self.priors:
            raise ValueError("both candidate_id and rival_id must exist on ledger")
        if candidate_id == rival_id:
            raise ValueError("candidate cannot be its own rival")
        self.rivals_tested.setdefault(candidate_id, set()).add(rival_id)

    def _candidate_log_lr(self, cid: str) -> float:
        by_lineage: dict[str, list[float]] = {}
        for item in self.items:
            if item.candidate_id != cid:
                continue
            by_lineage.setdefault(item.lineage, []).append(math.log(item.effective_lr()))
        total = 0.0
        for logs in by_lineage.values():
            # Strongest clue in a lineage keeps full weight; correlated repeats decay 0.5^k.
            ordered = sorted(logs, key=abs, reverse=True)
            for idx, val in enumerate(ordered):
                total += val * (0.5**idx)
        return total

    def posteriors(self) -> dict[str, float]:
        """Return normalized uncalibrated heuristic scores across candidates + __unlisted__."""
        if not self.priors:
            return {UNLISTED_ID: 1.0}
        prior_sum = sum(self.priors.values())
        listed_mass = 1.0 - self.unlisted_prior
        log_scores: dict[str, float] = {UNLISTED_ID: math.log(self.unlisted_prior)}
        for cid, w in self.priors.items():
            base = listed_mass * (w / prior_sum)
            log_scores[cid] = math.log(base) + self._candidate_log_lr(cid)
        peak = max(log_scores.values())
        unnorm = {k: math.exp(v - peak) for k, v in log_scores.items()}
        norm = sum(unnorm.values())
        return {k: round(v / norm, 6) for k, v in unnorm.items()}

    def confidence_verdict(self, candidate_id: str) -> dict[str, Any]:
        """Compute uncalibrated heuristic confidence tier (HIGH/MEDIUM/LOW) and exact gate reasons."""
        if candidate_id not in self.priors:
            raise ValueError(f"unknown candidate: {candidate_id!r}")
        probs = self.posteriors()
        prob = probs[candidate_id]
        cand_items = [it for it in self.items if it.candidate_id == candidate_id]
        pos_items = [it for it in cand_items if it.effective_lr() > 1.0]
        contradictions = [it for it in cand_items if it.is_contradiction and it.effective_lr() < 0.5]
        lineages = sorted({it.lineage for it in pos_items})
        decisive_lineages = sorted(
            {
                it.lineage
                for it in pos_items
                if it.status in DECISIVE_STATUSES and it.effective_lr() >= 10.0
            }
        )
        rival_ok = bool(self.rivals_tested.get(candidate_id)) or len(decisive_lineages) >= 2

        blockers: list[str] = []
        if contradictions:
            blockers.append("active_contradiction")
        if len(lineages) < 2:
            blockers.append("single_lineage_only")
        if not decisive_lineages:
            blockers.append("no_decisive_clue")
        if not rival_ok:
            blockers.append("rival_control_missing")

        if prob >= 0.85 and not blockers:
            tier = "HIGH"
        elif prob >= 0.55 and decisive_lineages and not contradictions:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        return {
            "candidate_id": candidate_id,
            "posterior": prob,
            "unlisted_posterior": probs[UNLISTED_ID],
            "confidence": tier,
            "calibrated": False,
            "lineages": lineages,
            "decisive_lineages": decisive_lineages,
            "rival_control_ok": rival_ok,
            "contradiction_count": len(contradictions),
            "blockers": blockers,
        }
