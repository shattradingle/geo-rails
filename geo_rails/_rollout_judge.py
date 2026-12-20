"""Boundary parsing, judge prompts, and role resolution for multi-rollout runs.

Rollout payloads and judge replies are untrusted text, so every field is read
once here into typed rows.  The judge only ranks rollout candidates; it never
decides the final tier (``_detective_gate`` owns that).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TIER_RANK = {"ABSTAIN": 0, "PLAUSIBLE": 1, "RING": 2, "STRONG": 3, "CONFIRMED": 4}
CONFIRMED, RING, ABSTAIN = "CONFIRMED", "RING", "ABSTAIN"
MAX_CLUES = 8
MAX_REASON_CHARS = 400
MAX_SUMMARY_CHARS = 240

JUDGE_SYSTEM = (
    "You are a strict geolocation judge. You see compact summaries of several "
    "independent rollout attempts, never the images. Pick the rollout whose "
    "geometry (inliers, VPR similarity) and clues are most trustworthy and say "
    "which tier its own evidence supports (CONFIRMED, RING or ABSTAIN). You may "
    "NOT invent proof: a CONFIRMED answer is only accepted by the geometry gate "
    "when the rollout actually contains a lock. Reply with ONE JSON object: "
    '{"pick": <rollout index>, "tier": "CONFIRMED|RING|ABSTAIN", "reason": "..."}'
)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be numeric")
    return float(value)


def _opt_num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return int(value)


def _tier(value: Any) -> str:
    text = str(value or "").upper()
    return text if text in TIER_RANK else ABSTAIN


def _clue_name(pin: Any) -> str:
    if not isinstance(pin, Mapping):
        return ""
    for key in ("display_name", "label", "name", "title"):
        raw = pin.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()[:120]
    return ""


@dataclass(frozen=True)
class RolloutResult:
    """One rollout's best candidate, evidence summary and cost, parsed strictly."""

    index: int
    out_dir: Path
    tier: str
    candidate_id: str | None
    label: str
    lat: float | None
    lon: float | None
    inliers: int
    vpr_sim: float
    summary: str
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    board_path: Path
    trace: tuple[dict[str, Any], ...]
    clues: tuple[str, ...] = ()
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    def to_summary(self) -> dict[str, Any]:
        return {
            "index": self.index, "tier": self.tier,
            "candidate_id": self.candidate_id, "label": self.label,
            "lat": self.lat, "lon": self.lon, "inliers": self.inliers,
            "vpr_sim": self.vpr_sim, "summary": self.summary,
            "cost_usd": self.cost_usd, "board": str(self.board_path),
            "error": self.error,
        }


def _failed(index: int, out_dir: Path, message: str) -> RolloutResult:
    return RolloutResult(index, out_dir, ABSTAIN, None, "", None, None, 0, 0.0,
                         message, 0.0, 0, 0, out_dir / "board.json", (), (), message)


def parse_rollout(payload: Mapping[str, Any] | None, *, index: int,
                  out_dir: Path | str, error: str = "") -> RolloutResult:
    """Read one investigate payload into a typed rollout row; never guess fields."""
    root = Path(out_dir)
    if error or payload is None:
        return _failed(index, root, error or "rollout produced no payload")
    if not isinstance(payload, Mapping):
        raise TypeError(f"rollout payload must be an object, got {type(payload).__name__}")
    final = payload.get("final")
    final_map: Mapping[str, Any] = final if isinstance(final, Mapping) else {}
    ranking = payload.get("ranking")
    top = ranking[0] if isinstance(ranking, list) and ranking else {}
    top_map: Mapping[str, Any] = top if isinstance(top, Mapping) else {}
    trace_rows = payload.get("trace")
    trace = tuple(
        dict(entry) for entry in trace_rows if isinstance(entry, Mapping)
    ) if isinstance(trace_rows, list) else ()
    board_raw = payload.get("board")
    board_path = Path(board_raw) if isinstance(board_raw, str) and board_raw else root / "board.json"
    reasons = payload.get("reasons")
    reason_text = " / ".join(str(r) for r in reasons[:2]) if isinstance(reasons, list) else ""
    summary = str(payload.get("summary") or reason_text or "")[:MAX_SUMMARY_CHARS]
    intake = payload.get("intake")
    pins: list[Any] = []
    if isinstance(intake, Mapping):
        raw_pins = intake.get("pins")
        if isinstance(raw_pins, list):
            pins = raw_pins
    clues = tuple(
        name for name in (_clue_name(pin) for pin in pins) if name
    )
    cand = final_map.get("candidate_id")
    label = final_map.get("label")
    return RolloutResult(
        index=index, out_dir=root,
        tier=_tier(payload.get("tier")),
        candidate_id=str(cand) if isinstance(cand, str) and cand else None,
        label=str(label) if isinstance(label, str) else "",
        lat=_opt_num(final_map.get("lat")), lon=_opt_num(final_map.get("lon")),
        inliers=_count(top_map.get("inliers")),
        vpr_sim=_opt_num(top_map.get("dinov2_sim")) or 0.0,
        summary=summary,
        cost_usd=_finite(payload.get("est_cost_usd", 0.0), "est_cost_usd"),
        prompt_tokens=_count(payload.get("prompt_tokens")),
        completion_tokens=_count(payload.get("completion_tokens")),
        board_path=board_path, trace=trace, clues=clues,
        error=str(payload.get("error") or next(
            (flag for flag in ("timed_out", "timeout_no_finish", "budget_exhausted", "early_failure")
             if payload.get(flag)), "")),
    )


def best_index(rollouts: Sequence[RolloutResult]) -> int:
    """Deterministic fallback ranking: tier, inliers, VPR, then earliest index."""
    live = [row for row in rollouts if row.ok] or list(rollouts)
    if not live:
        raise ValueError("no rollouts to rank")
    return max(
        live,
        key=lambda row: (TIER_RANK.get(row.tier, 0), row.inliers, row.vpr_sim, -row.index),
    ).index


def merged_clues(results: Iterable[RolloutResult]) -> list[str]:
    clues: list[str] = []
    for row in results:
        for clue in row.clues:
            if clue not in clues:
                clues.append(clue)
    return clues[:MAX_CLUES]


def build_judge_messages(
    summaries: Sequence[Mapping[str, Any]], context: str | None,
    clues: Sequence[str] = (),
) -> list[dict[str, str]]:
    lines = [f"case context: {context.strip()}"] if context and context.strip() else []
    for row in summaries:
        lat, lon = row.get("lat"), row.get("lon")
        where = f"{lat:.5f},{lon:.5f}" if isinstance(lat, float) and isinstance(lon, float) else "unknown"
        line = (
            f"[{row.get('index')}] tier={row.get('tier')} candidate={row.get('candidate_id')} "
            f"at {where} label={row.get('label')!r} inliers={row.get('inliers')} "
            f"vpr={float(row.get('vpr_sim') or 0.0):.3f} note={row.get('summary')}"
        )
        if row.get("error"):
            line += f" ERROR={row.get('error')}"
        lines.append(line)
    if clues:
        lines.append("retrieved clues: " + "; ".join(clues))
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": "\n".join(lines) or "no rollouts"},
    ]


def parse_judgement(raw: Mapping[str, Any], total: int) -> dict[str, Any]:
    """Validate a judge reply; an out-of-range pick or unknown tier is an error."""
    pick = raw.get("pick", raw.get("index", raw.get("choice")))
    if isinstance(pick, bool) or not isinstance(pick, int):
        raise TypeError(f"judge pick must be an integer, got {pick!r}")
    if not 0 <= pick < total:
        raise ValueError(f"judge pick {pick} outside 0..{total - 1}")
    tier = _tier(raw.get("tier"))
    if str(raw.get("tier") or ABSTAIN).upper() not in TIER_RANK:
        raise ValueError(f"judge tier invalid: {raw.get('tier')!r}")
    reason = str(raw.get("reason") or "").strip()[:MAX_REASON_CHARS]
    return {"pick": pick, "tier": tier, "reason": reason}


def resolve_role(requested: str | None, *, fallbacks: Sequence[str] = ("fast", "vision")
                 ) -> str | None:
    """Map a requested role onto one that exists locally; unreadable settings pass through."""
    if not requested:
        return requested
    from ._detective_llm import load_roles

    try:
        settings = load_roles()
    except FileNotFoundError:
        return requested
    if requested in settings.roles:
        return requested
    return next((name for name in fallbacks if name in settings.roles), requested)


def _judge_totals(session: Any) -> dict[str, Any]:
    return {
        "cost_usd": round(float(session.est_cost_usd), 6),
        "prompt_tokens": int(session.prompt_tokens),
        "completion_tokens": int(session.completion_tokens),
        "model": session.model_used,
    }


def default_judge(
    summaries: Sequence[Mapping[str, Any]], *, context: str | None,
    role: str | None, clues: Sequence[str] = (), llm_fn: Any = None,
    settings: Any = None,
) -> dict[str, Any]:
    """Concise free/flash JSON verdict from summaries + clues only; degrades loudly."""
    from ._detective_llm import LlmError, LlmSession, load_roles

    try:
        settings = settings or load_roles()
    except FileNotFoundError as exc:
        return {"pick": None, "tier": None, "reason": f"judge disabled: {exc}",
                "cost_usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
    verdict_role = role if role and role in settings.roles else next(
        (name for name in ("judge", "fast", "vision") if name in settings.roles), None)
    if verdict_role is None:
        return {"pick": None, "tier": None, "reason": "no judge role configured",
                "cost_usd": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
    session = LlmSession(settings, verdict_role, True, llm_fn=llm_fn)
    messages = build_judge_messages(summaries, context, clues)
    try:
        verdict = parse_judgement(session.ask_json(messages), len(summaries) or 1)
    except (LlmError, ValueError, TypeError) as exc:
        return {"pick": None, "tier": None,
                "reason": f"judge failed: {type(exc).__name__}: {exc}",
                "role": verdict_role, **_judge_totals(session)}
    return {**verdict, "role": verdict_role, **_judge_totals(session)}
