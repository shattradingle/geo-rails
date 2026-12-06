"""Anti-thrashing and duplicate-lookup guards for the detective loop."""

from __future__ import annotations

import json
from typing import Any

DEDUPE_ACTIONS = frozenset({"web_search", "nominatim", "sat_grid", "meta_lookup"})
THRASH_ACTIONS = frozenset({"crop", "ocr", "web_search", "sat_grid", "nominatim"})


class LoopGuard:
    """Detect repeated identical searches and consecutive single-tool thrashing."""

    def __init__(self) -> None:
        self.seen: set[tuple[str, str]] = set()
        self.last_action = ""
        self.streak = 0

    def duplicate_reason(self, action: str, args: dict[str, Any]) -> str | None:
        if action not in DEDUPE_ACTIONS:
            return None
        key = (action, json.dumps(args, sort_keys=True, default=str))
        if key in self.seen:
            return (
                f"Duplicate {action} call skipped; reuse prior result and pivot "
                "to street+match on top board candidate or overpass_intersect."
            )
        self.seen.add(key)
        return None

    def observe(self, action: str, last: dict[str, Any]) -> dict[str, Any]:
        if action == self.last_action and action in THRASH_ACTIONS:
            self.streak += 1
        else:
            self.last_action = action
            self.streak = 1 if action in THRASH_ACTIONS else 0
        if self.streak >= 3:
            updated = dict(last)
            updated["next_hint"] = (
                f"Loop breaker: {action} repeated {self.streak} turns in a row. "
                "Stop repeating lookups — call street + match on strongest candidate (h01/p01) or finish."
            )
            return updated
        return last
