"""Evidence provenance: does a board row cite a tool the run actually called?

A VLM can invent a plausible pin with zero retrieval behind it. Every row handed
to the model therefore carries ``grounded``, and the board carries one summary
flag so the detective knows when its current best answer is still a bare guess.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .board import Candidate

__all__ = (
    "GROUNDED_TOKENS", "UNGROUNDED_HINT", "candidate_row", "evidence_text",
    "row_grounded", "ungrounded_top",
)

# Tool names that leave real retrieved evidence behind (tool, rail or artefact).
GROUNDED_TOKENS = frozenset({
    "nominatim", "overpass", "reverse", "street", "offstreet", "sat_scan", "skyline",
    "wikimedia", "turn0", "plonk", "geoclip", "match_inliers", "spot_snap", "pose",
    "triangulate", "planning_photos", "gsv_history", "doc_exhaust",
})

# Left word boundary only: "street" must still match "street_walk", but "pose"
# must not match "proposed".
_PATTERN = re.compile(
    "|".join(rf"(?<![a-z0-9_]){re.escape(token)}" for token in sorted(GROUNDED_TOKENS))
)

UNGROUNDED_HINT = (
    "\nYour top candidate is ungrounded: no tool evidence behind it. Verify it with "
    "street + match, overpass_intersect or nominatim before finish; an ungrounded "
    "guess can only ever be RING/ABSTAIN."
)

_EVIDENCE_KEYS = ("note", "source", "artifact_path", "artifact", "covers")


def evidence_text(evidence: Sequence[object]) -> str:
    """Flatten evidence rows (dicts or bare strings) into one lowercased string."""
    parts: list[str] = []
    for entry in evidence:
        if isinstance(entry, dict):
            parts.extend(
                str(entry[key]).strip() for key in _EVIDENCE_KEYS if entry.get(key)
            )
        else:
            parts.append(str(entry).strip())
    return " ".join(part for part in parts if part).lower()


def row_grounded(evidence: Sequence[object]) -> bool:
    """True when the evidence cites at least one real retrieved tool."""
    return bool(_PATTERN.search(evidence_text(evidence)))


def candidate_row(cand: Candidate) -> dict[str, Any]:
    """One rendered board row, with the provenance flag added."""
    return {
        "id": cand.id, "label": cand.label, "lat": round(cand.lat, 6),
        "lon": round(cand.lon, 6), "inliers": cand.inliers,
        "vpr_sim": round(cand.vpr_sim, 3), "status": cand.status,
        "grounded": row_grounded(cand.evidence),
    }


def ungrounded_top(rows: Sequence[dict[str, Any]]) -> bool:
    """True when the best row on the board still rests on a bare VLM guess."""
    return bool(rows) and not rows[0].get("grounded", False)
