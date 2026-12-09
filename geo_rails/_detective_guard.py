"""Anti-thrashing, query normalization, and tool-budget guards for the detective loop."""

from __future__ import annotations

import json
import re
from typing import Any

DEDUPE_ACTIONS = frozenset({
    "web_search", "nominatim", "sat_grid", "meta_lookup",
    "structural_narrow", "oblique_aerial", "lidar_skyline",
    "gsv_history", "doc_exhaust", "rectify_crop", "audio_night_cues", "multi_frame_fuse",
    "dish_analyze", "wall_shadow", "facade_sun",
})
PHYSICS_ACTIONS = frozenset({"dish_analyze", "wall_shadow", "facade_sun"})
HYPOTHESIS_ACTIONS = frozenset({"add_hypothesis", "finish"})
_FACADE_WORDS = re.compile(
    r"\b(?:brick|masonry|facade|wall|panels?|stucco|cladding)\b", re.IGNORECASE
)
# A solar array is bolted to a roof, not a street-facing wall, so it must not count
# as facade vocabulary just because it shares the word "panel".
_SOLAR_PANEL = re.compile(r"\bsolar[\s-]+panels?\b", re.IGNORECASE)
# A hard anchor is anything a viewer can point at: a street word, a road code, a
# postcode, a 3+ digit number, or a short street name carrying a 1-2 digit house
# number (``Заводская 36``, ``42 High Rd``, ``Rue de Rivoli 18``).
_STREET_WORD = (
    r"street|st\.|strasse|straße|straat|ulica|улица|проспект|postcode|nominatim|route|"
    r"highway|road|rd\.?|rue|avenue|ave\.?|place|plaza|drive|lane|boulevard|blvd|calle|"
    r"via|gasse|weg|quai|embankment"
)
_HARD_ANCHOR = re.compile(
    rf"\b(?:{_STREET_WORD})\b"
    r"|\b[a-z]{1,2}-?\d{1,4}\b"
    r"|\d{3,}"
    r"|\b[^\W\d_][\w'-]{2,}\s+\d{1,2}\b"
    r"|\b\d{1,2}\s+[^\W\d_][\w'-]{2,}",
    re.IGNORECASE,
)
# Actions that already tested a wall anchor: once one has run, the nudge is spent.
ANCHOR_CLEARING_ACTIONS = frozenset({
    "dish_analyze", "wall_shadow", "facade_sun", "ocr", "reverse", "match",
})
LOCK_DECISIONS = frozenset({"LOCK", "CONFIRMED"})
THRASH_ACTIONS = frozenset({"crop", "ocr", "web_search", "sat_grid", "nominatim", "reverse"})
LOOKUP_FAMILY = frozenset({"crop", "ocr", "web_search", "nominatim", "reverse", "meta_lookup"})
VERIFY_RESET = frozenset({
    "street", "street_walk", "match", "overpass_intersect", "skyline", "pose",
    "triangulate", "offstreet", "planning_photos", "structural_narrow", "oblique_aerial",
    "gsv_history", "lidar_skyline", "doc_exhaust",
    "dish_analyze", "wall_shadow", "facade_sun",
})

MAX_QUERY_CROPS = 3
MAX_WEB_SEARCHES = 5
MAX_REVERSES = 2
MAX_SAT_GRIDS = 2
MAX_LOOKUP_STREAK = 6


def _normalize_args(action: str, args: dict[str, Any]) -> str:
    if action == "web_search":
        q = str(args.get("query") or "")
        tokens = re.sub(r'["\'()]+', " ", q).casefold().split()
        return " ".join(tokens)
    if action == "nominatim":
        q = " ".join(str(args.get("query") or "").casefold().split())
        cc = str(args.get("countrycodes") or "").casefold().strip()
        return json.dumps({"q": q, "cc": cc}, sort_keys=True)
    if action in PHYSICS_ACTIONS:
        rounded = {
            key: round(value, 3) if isinstance(value, float) else value
            for key, value in args.items()
        }
        return json.dumps(rounded, sort_keys=True, default=str)
    return json.dumps(args, sort_keys=True, default=str)


def bare_facade_hint(action: str, args: dict[str, Any]) -> str | None:
    """Tag bare brick/wall guesses as unverified until a physics rail anchors them.

    A facade guess made without a street, road code or house number is a texture
    reading, not a lock: the wall normal, dish side and shadow must be checked
    before a visual lock or a finish is allowed to lean on it.
    """
    if action not in HYPOTHESIS_ACTIONS:
        return None
    text = " ".join(
        str(args.get(key) or "") for key in ("label", "evidence", "summary")
    ).casefold()
    text = _SOLAR_PANEL.sub(" ", text)
    if not _FACADE_WORDS.search(text):
        return None
    if _HARD_ANCHOR.search(text):
        return None
    return (
        "Unverified architecture hypothesis: a bare brick/wall reading has no hard "
        "anchor. Run dish_analyze, wall_shadow or facade_sun (or OCR/street) before "
        "any visual lock or finish."
    )


def _has_active_anchor(board: Any) -> bool:
    cands = getattr(board, "candidates", None)
    if not isinstance(cands, dict):
        return False
    return any(c.status != "excluded" for c in cands.values())


class LoopGuard:
    """Detect repeated searches, lookup-family thrashing, and tool budget exhaustion."""

    def __init__(self) -> None:
        self.seen: set[tuple[str, str]] = set()
        self.last_action = ""
        self.streak = 0
        self.lookup_streak = 0
        self.counts: dict[str, int] = {}
        self.query_crop_count = 0
        # Args are kept per action: a stale entry from another tool must never be
        # the evidence a later nudge is written from.
        self.args_by_action: dict[str, dict[str, Any]] = {}
        self.verified_match = False

    def duplicate_reason(
        self, action: str, args: dict[str, Any], board: Any = None,
    ) -> str | None:
        if action in DEDUPE_ACTIONS:
            key = (action, _normalize_args(action, args))
            if key in self.seen:
                return (
                    f"Duplicate {action} call skipped; reuse prior result and pivot "
                    "to street+match on top board candidate or overpass_intersect."
                )
        if action == "crop":
            img = str(args.get("image") or "query").strip().lower()
            is_query = img in {"query", "query.jpg", "query.jpeg", "query.png"}
            if is_query and self.query_crop_count >= MAX_QUERY_CROPS:
                return (
                    f"Crop budget ({MAX_QUERY_CROPS} query crops) reached; use existing "
                    "crops with nominatim, web_search, or street+match on top pin."
                )
        if action == "web_search" and self.counts.get("web_search", 0) >= MAX_WEB_SEARCHES:
            return (
                f"web_search budget ({MAX_WEB_SEARCHES}) exhausted; call nominatim, "
                "overpass_intersect, or street+match on active board pins."
            )
        if action == "reverse" and self.counts.get("reverse", 0) >= MAX_REVERSES:
            return (
                f"reverse budget ({MAX_REVERSES}) exhausted; inspect existing hits or "
                "call street+match on active board pins."
            )
        if action == "sat_grid" and self.counts.get("sat_grid", 0) >= MAX_SAT_GRIDS:
            return (
                f"sat_grid budget ({MAX_SAT_GRIDS}) exhausted; use street+match, "
                "nominatim, or overpass_intersect."
            )
        if (
            action in {"crop", "web_search", "reverse"}
            and not (action == "web_search" and self.counts.get("web_search", 0) == 0)
            and self.lookup_streak >= MAX_LOOKUP_STREAK
            and _has_active_anchor(board)
        ):
            return (
                f"{self.lookup_streak} lookup turns without visual verification; "
                "call street + match on the top active board candidate now."
            )
        if action in DEDUPE_ACTIONS:
            self.seen.add((action, _normalize_args(action, args)))
        return None

    def exhausted_tools(self) -> list[str]:
        out: list[str] = []
        if self.query_crop_count >= MAX_QUERY_CROPS:
            out.append("crop(query)")
        if self.counts.get("web_search", 0) >= MAX_WEB_SEARCHES:
            out.append("web_search")
        if self.counts.get("reverse", 0) >= MAX_REVERSES:
            out.append("reverse")
        if self.counts.get("sat_grid", 0) >= MAX_SAT_GRIDS:
            out.append("sat_grid")
        return out

    def record_dispatch(self, action: str, args: dict[str, Any]) -> None:
        self.counts[action] = self.counts.get(action, 0) + 1
        self.args_by_action[action] = dict(args)
        if action == "crop":
            img = str(args.get("image") or "query").strip().lower()
            if img in {"query", "query.jpg", "query.jpeg", "query.png"}:
                self.query_crop_count += 1
        if action in LOOKUP_FAMILY:
            self.lookup_streak += 1
        elif action in VERIFY_RESET:
            self.lookup_streak = 0

    def _anchor_cleared(self, action: str, payload: dict[str, Any]) -> bool:
        """Whether a wall anchor has already been tested, making the nudge stale."""
        if action == "match" and str(payload.get("decision") or "").upper() in LOCK_DECISIONS:
            self.verified_match = True
        if self.verified_match:
            return True
        return any(count > 0 for count in
                   (self.counts.get(name, 0) for name in ANCHOR_CLEARING_ACTIONS))

    def observe(self, action: str, last: dict[str, Any]) -> dict[str, Any]:
        if action == self.last_action and action in THRASH_ACTIONS:
            self.streak += 1
        else:
            self.last_action = action
            self.streak = 1 if action in THRASH_ACTIONS else 0
        if self.streak >= 3 or (self.lookup_streak >= 4 and action in LOOKUP_FAMILY):
            updated = dict(last)
            updated["next_hint"] = (
                f"Loop breaker ({action}, lookup_streak={self.lookup_streak}): "
                "Stop repeating lookups — call street + match on strongest candidate (h01/p01) or finish."
            )
            return updated
        if self._anchor_cleared(action, last):
            return last
        hint = bare_facade_hint(action, self.args_by_action.get(action, {}))
        if hint:
            updated = dict(last)
            existing = updated.get("next_hint")
            updated["next_hint"] = f"{hint} {existing}" if existing else hint
            return updated
        return last
