"""Agentic vision-LLM detective loop over geo_rails v2 and the evidence board."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from . import _detective_prompt as prompt
from ._detective_gate import enforce_proof_gate as enforce_proof_gate
from ._detective_llm import (
    FREE_MODELS,
    LlmError,
    LlmSession,
    LlmSettings,
    Provider,
    load_roles,
)
from ._detective_media import MediaInfo, prepare_media
from ._detective_tools import ToolContext, ToolResult, dispatch
from .board import Board, render_proof
from .state import atomic_json


@dataclass(frozen=True)
class Action:
    thought: str
    action: str
    args: dict[str, Any]


def parse_action(doc: dict[str, Any]) -> Action:
    action = doc.get("action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must be a non-blank string")
    args = doc.get("args", {})
    if not isinstance(args, dict):
        raise TypeError("args must be an object")
    thought = doc.get("thought")
    return Action(thought.strip() if isinstance(thought, str) else "",
                  action.strip(), args)


def _offline_settings() -> LlmSettings:
    provider = Provider("freellmapi", "http://127.0.0.1:3001", (), (), {}, {})
    return LlmSettings({"freellmapi": provider}, {"vision": FREE_MODELS},
                       Path("<offline>"))


def _load_settings(llm_fn: Any) -> LlmSettings:
    try:
        return load_roles()
    except FileNotFoundError:
        if llm_fn is None:
            raise
        return _offline_settings()


def _messages(media: MediaInfo, context: str | None, board: Board, step: int,
              max_steps: int, history: list[dict[str, Any]],
              last: dict[str, Any] | None, artifact: str | None) -> tuple[list[dict], list[str]]:
    system = {"role": "system", "content": prompt.SYSTEM_PROMPT}
    if step == 0:
        text = prompt.initial_text(context, media.to_dict())
        images = [media.query_image]
        if media.contact_sheet:
            images.append(media.contact_sheet)
    else:
        text = prompt.turn_text(board, step, max_steps, history, last)
        images = [media.query_image]
        if artifact:
            images.append(artifact)
    return [system, {"role": "user", "content": text}], images


def _run_turn(session: LlmSession, media: MediaInfo, context: str | None,
              board: Board, ctx: ToolContext, step: int, max_steps: int,
              history: list[dict[str, Any]], last: dict[str, Any] | None,
              artifact: str | None) -> tuple[Action, ToolResult, dict[str, Any]]:
    messages, images = _messages(media, context, board, step, max_steps, history, last,
                                 artifact)
    doc = session.ask_json(messages, images)
    action = parse_action(doc)
    result = dispatch(action.action, action.args, ctx)
    return action, result, result.to_dict()


def _proposal(trace: list[dict[str, Any]], budget_exhausted: bool) -> tuple[str | None, str, str]:
    for entry in reversed(trace):
        result = entry.get("result")
        if entry.get("action") != "finish" or not isinstance(result, dict):
            continue
        cand = result.get("candidate_id")
        tier = str(result.get("proposed_tier") or "ABSTAIN")
        summary = str(result.get("summary") or "")
        return (cand if isinstance(cand, str) else None), tier, summary
    return None, "RING" if budget_exhausted else "ABSTAIN", ""


def _summary_sheet(query: Path, out: Path, title: str, lines: list[str]) -> None:
    with Image.open(query) as opened:
        image = opened.convert("RGB")
    image.thumbnail((720, 520), Image.Resampling.LANCZOS)
    height = image.height + 120 + 20 * len(lines)
    canvas = Image.new("RGB", (max(760, image.width), height), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), title[:120], fill=(245, 245, 245))
    canvas.paste(image, (12, 50))
    y = image.height + 62
    for line in lines:
        draw.text((16, y), line[:150], fill=(215, 215, 220))
        y += 20
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG")


def _render_proof(media: MediaInfo, out: Path, gate: dict[str, Any],
                  summary: str) -> str:
    artifact = gate.get("proof_artifact")
    metrics = {"tier": gate["tier"], "candidate": gate.get("candidate_id"),
               "lat": gate.get("lat"), "lon": gate.get("lon"),
               "summary": summary[:70]}
    if isinstance(artifact, str) and Path(artifact).is_file():
        try:
            render_proof(media.query_image, artifact, out,
                               f"{gate['tier']} proof", metrics)
            return str(out)
        except (OSError, ValueError):
            pass
    lines = [f"{key}: {value}" for key, value in metrics.items()]
    _summary_sheet(Path(media.query_image), out, f"{gate['tier']} proof", lines)
    return str(out)


def investigate(media_path: str, out_dir: str, context: str | None = None,
                max_steps: int = 15, model_role: str | None = None,
                free_first: bool = True, llm_fn: Any = None,
                settings: LlmSettings | None = None) -> dict[str, Any]:
    """Run the bounded loop, then let code (not the model) decide the tier."""
    if not 1 <= max_steps <= 60:
        raise ValueError("max_steps must be in 1..60")
    root = Path(out_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    media = prepare_media(media_path, root)
    board = Board(root / "board.json")
    session = LlmSession(settings or _load_settings(llm_fn), model_role,
                         free_first, llm_fn=llm_fn)
    ctx = ToolContext(Path(media.query_image), root, board,
                      image_size=(media.width, media.height))
    trace: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    last: dict[str, Any] | None = None
    artifact: str | None = media.contact_sheet
    llm_error = ""
    for step in range(max_steps):
        try:
            action, result, payload = _run_turn(
                session, media, context, board, ctx, step, max_steps,
                history, last, artifact)
        except (LlmError, ValueError) as exc:
            llm_error = f"{type(exc).__name__}: {exc}"
            break
        trace.append({"step": step, "thought": action.thought,
                      "action": action.action, "args": action.args,
                      "ok": result.ok, "result": payload})
        history.append({"step": step, "action": action.action, "ok": result.ok,
                        "thought": action.thought})
        last = prompt.compact_result(payload)
        if result.artifacts:
            artifact = result.artifacts[-1]
        board.save()
        if action.action == "finish":
            break
    proposed_id, tier, finish_summary = _proposal(trace, True)
    gate = enforce_proof_gate(board, trace, proposed_id, tier)
    proof = _render_proof(media, root / "proof.png", gate,
                          finish_summary or str(gate["reasons"]))
    payload = {
        "tier": gate["tier"], "final": {
            "candidate_id": gate["candidate_id"], "lat": gate["lat"],
            "lon": gate["lon"], "label": gate["label"]},
        "proposed_tier": gate["proposed_tier"], "downgraded": gate["downgraded"],
        "reasons": gate["reasons"], "summary": finish_summary or "no model summary",
        "steps": len(trace), "trace": trace, "media": media.to_dict(),
        "model_used": session.model_used, "turns": session.turns,
        "prompt_tokens": session.prompt_tokens,
        "completion_tokens": session.completion_tokens,
        "est_cost_usd": round(session.est_cost_usd, 6),
        "out_dir": str(root), "board": str(root / "board.json"),
        "proof_png": proof, "llm_errors": session.errors,
    }
    if llm_error:
        payload["error"] = llm_error
    atomic_json(root / "investigate.json", payload)
    return payload


def main(media_path: str, out_dir: str, **kwargs: Any) -> dict[str, Any]:
    return investigate(media_path, out_dir, **kwargs)
