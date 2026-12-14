"""Action schema for the detective loop, parsed once at the LLM boundary.

A model reply is untrusted text: it becomes an ``Action`` here or it is refused,
so every tool call downstream receives a validated name and an object of args.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

MAX_BATCH_ACTIONS = 3


@dataclass(frozen=True)
class Action:
    thought: str
    action: str
    args: dict[str, Any]


def _parse_args_obj(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str) and raw.strip().startswith("{"):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise TypeError("args must be an object") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError("args must be an object")
    return raw


def parse_action(doc: dict[str, Any]) -> Action:
    action = doc.get("action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must be a non-blank string")
    thought = doc.get("thought")
    return Action(thought.strip() if isinstance(thought, str) else "", action.strip(), _parse_args_obj(doc.get("args")))


def parse_actions(doc: dict[str, Any]) -> list[Action]:
    """Accept one action or an independent 2-3 action batch (finish only as last)."""
    raw_actions = doc.get("actions")
    if raw_actions is None and doc.get("action") == "actions":
        args = doc.get("args")
        raw_actions = args.get("actions") if isinstance(args, dict) and "actions" in args else (args if isinstance(args, list) else None)
    if raw_actions is None:
        return [parse_action(doc)]
    if not isinstance(raw_actions, list) or not raw_actions:
        raise ValueError("actions must be a non-empty list")
    if len(raw_actions) > MAX_BATCH_ACTIONS:
        raise ValueError(f"too many actions: {len(raw_actions)} > {MAX_BATCH_ACTIONS}")
    thought = doc.get("thought")
    base = thought.strip() if isinstance(thought, str) else ""
    actions: list[Action] = []
    for idx, item in enumerate(raw_actions):
        if not isinstance(item, dict):
            raise TypeError("each action must be an object")
        parsed = parse_action({"thought": base, **item})
        if parsed.action == "finish" and idx < len(raw_actions) - 1:
            raise ValueError("finish cannot be batched before other actions")
        actions.append(parsed)
    return actions
