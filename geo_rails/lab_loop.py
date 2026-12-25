"""Multi-round self-improvement loop, unseen graduation gate, and SOTA radar."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .lab_budget import BudgetExceededError, SprintBudget, search_safe_hf_models
from .lab_score import compare_scores, rainbolt_index

TOOLS_DIR: Path | None = (
    Path(os.environ["GEO_RAILS_TOOLS_DIR"]).expanduser()
    if os.environ.get("GEO_RAILS_TOOLS_DIR")
    else None
)


def run_cmd(
    cmd: list[str], cwd: Path, *, timeout: float = 300.0, env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    merged = (os.environ | env) if env else None
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout, env=merged, check=False)


def git_output(args: list[str], cwd: Path) -> str:
    proc = run_cmd(["git", *args], cwd=cwd, timeout=30.0)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _diff_chunks(diff: str, max_chars: int = 9000) -> list[str]:
    parts = [p if i == 0 else "diff --git " + p for i, p in enumerate(diff.split("\ndiff --git ")) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for part in parts:
        pieces = [part[j : j + max_chars] for j in range(0, len(part), max_chars)] if len(part) > max_chars else [part]
        for piece in pieces:
            if cur and len(cur) + len(piece) + 1 > max_chars:
                chunks.append(cur)
                cur = piece
            else:
                cur = f"{cur}\n{piece}".strip() if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


def _audit_chunk(repo: Path, exe: str, llm_roles: Path, sys_msg: str, chunk: str, idx: int, total: int) -> tuple[bool, str]:
    proc = None
    for role in ("verify", "sec"):
        try:
            proc = run_cmd([exe, str(llm_roles), "call", "--role", role, "--system", sys_msg, "--prompt", chunk], repo, timeout=180.0)
        except subprocess.TimeoutExpired:
            proc = None
            continue
        if proc.returncode == 0:
            break
    if proc is None:
        return False, f"audit timeout on chunk {idx}/{total}"
    if proc.returncode != 0:
        return False, f"audit error: {proc.stderr.strip()[-160:]}"
    text = " ".join(proc.stdout.split())
    return (False, text[:220]) if text.upper().startswith("FLAG") else (True, "ok")


def cross_family_audit(repo: Path, branch: str, exe: str) -> tuple[bool, str]:
    tdir = TOOLS_DIR or (
        Path(os.environ["GEO_RAILS_TOOLS_DIR"]).expanduser()
        if os.environ.get("GEO_RAILS_TOOLS_DIR")
        else None
    )
    llm_roles = (tdir / "llm_roles.py") if tdir is not None else None
    if llm_roles is None or not llm_roles.is_file():
        return True, "audit skipped (no llm_roles.py)"
    diff = git_output(["diff", f"HEAD..{branch}"], repo)
    if not diff.strip():
        return False, "empty branch diff"
    chunks = _diff_chunks(diff)
    if len(chunks) > 10:
        return False, f"branch diff too large to audit safely ({len(diff)} chars across {len(chunks)} chunks)"
    sys_msg = (
        "Audit this geo-rails branch diff strictly for bugs, malware/unsafe weight loading "
        "(pickle/torch.load/trust_remote_code), leaks, or eval cheating. Reply CLEAN or FLAG: <reason>."
    )
    for idx, chunk in enumerate(chunks, start=1):
        ok, msg = _audit_chunk(repo, exe, llm_roles, sys_msg, chunk, idx, len(chunks))
        if not ok:
            return False, msg
    return True, "audit CLEAN"


def gather_sota_hints(*, enable_hf: bool = True) -> dict[str, Any]:
    """Collect safe .safetensors geo/VPR candidates without failing offline loops."""
    if not enable_hf or os.environ.get("GEO_AUTO_SCOUT_HF", "1") == "0":
        return {"hf_models": []}
    models = search_safe_hf_models(
        ("osv5m", "geoclip", "streetclip", "visual place recognition"),
        limit_per_query=4,
    )
    return {"hf_models": models[:6]}


def check_unseen_graduation(
    worktree: Path,
    unseen_manifest: Path,
    unseen_baseline: dict[str, Any],
    unseen_limit: int,
    budget: SprintBudget,
    eval_fn: Callable[[Path, Path, int, Path, SprintBudget, float, str], tuple[dict[str, Any], float]],
    *,
    max_regression: float = 0.5,
) -> tuple[bool, dict[str, Any], float, str]:
    """Run candidate on the locked unseen exam and block slice-overfit patches."""
    est_usd = round(0.05 * unseen_limit, 3)
    with tempfile.TemporaryDirectory(prefix="geo_lab_unseen_") as eval_dir:
        after_m, cost = eval_fn(
            worktree, unseen_manifest, unseen_limit, Path(eval_dir),
            budget, est_usd, f"unseen_{unseen_limit}",
        )
    verdict = compare_scores(unseen_baseline, after_m, min_delta=-max_regression)
    if not verdict.accepted:
        return False, after_m, cost, f"unseen gate rejected: {verdict.reason}"
    return True, after_m, cost, f"unseen gate passed: {verdict.reason}"


def _next_round_report(
    base_metrics: dict[str, Any], prev_report: Path, tmp_dir: Path, round_num: int,
) -> Path:
    raw = json.loads(prev_report.read_text(encoding="utf-8"))
    raw["metrics"] = dict(base_metrics)
    out = tmp_dir / f"round_{round_num}_baseline.json"
    out.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return out


def _read_metrics(path: Path | None) -> dict[str, Any] | None:
    if not path or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("metrics") or {}


def _execute_rounds(
    repo: Path, active_report: Path, active_metrics: dict[str, Any],
    unseen_metrics: dict[str, Any] | None, manifest: Path,
    tournament_fn: Callable[..., dict[str, Any]], *,
    rounds: int, stop_after_no_gain: int, slice_limit: int,
    budget: SprintBudget, extra_ctx: str, tmp_path: Path,
    unseen_manifest: Path | None, unseen_limit: int, tournament_kwargs: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    history: list[dict[str, Any]] = []
    no_gain = 0
    stop_reason = "completed_rounds"
    min_round_usd = round(0.05 * slice_limit, 3)
    for idx in range(1, rounds + 1):
        try:
            budget.ensure_can_spend(min_round_usd, f"round_{idx}")
        except BudgetExceededError as exc:
            return history, active_metrics, f"budget_cap: {exc}"
        out = tournament_fn(
            repo, active_report, manifest, slice_limit=slice_limit, budget=budget,
            unseen_manifest=unseen_manifest, unseen_baseline=unseen_metrics,
            unseen_limit=unseen_limit, extra_context=extra_ctx, **tournament_kwargs,
        )
        merged = out.get("merged")
        history.append({
            "round": idx, "baseline_index": out.get("baseline_index"),
            "merged": merged, "spent_usd_total": budget.spent_usd, "outcomes": out.get("outcomes"),
        })
        if merged:
            no_gain = 0
            active_metrics = merged.get("metrics") or active_metrics
            active_report = _next_round_report(active_metrics, active_report, tmp_path, idx)
            if merged.get("unseen_metrics") is not None:
                unseen_metrics = merged["unseen_metrics"]
            continue
        no_gain += 1
        if no_gain >= stop_after_no_gain:
            return history, active_metrics, f"no_gain_limit ({no_gain}/{stop_after_no_gain})"
    return history, active_metrics, stop_reason


def run_multi_round_loop(
    repo: Path, baseline_report: Path, manifest: Path,
    tournament_fn: Callable[..., dict[str, Any]], *,
    rounds: int = 5, stop_after_no_gain: int = 3, max_usd: float = 5.0,
    slice_limit: int = 5, unseen_baseline_path: Path | None = None,
    unseen_manifest: Path | None = None, unseen_limit: int = 10,
    scout_hf: bool = False, **tournament_kwargs: Any,
) -> dict[str, Any]:
    """Run repeated tournament rounds under one shared $5 budget until target/stop."""
    if rounds < 1 or stop_after_no_gain < 1:
        raise ValueError("rounds and stop_after_no_gain must be >= 1")
    budget = SprintBudget(max_usd=max_usd)
    active_metrics = json.loads(baseline_report.read_text(encoding="utf-8")).get("metrics") or {}
    unseen_metrics = _read_metrics(unseen_baseline_path)
    hints = gather_sota_hints(enable_hf=scout_hf)
    extra_ctx = json.dumps(hints) if hints["hf_models"] else ""
    with tempfile.TemporaryDirectory(prefix="geo_loop_reports_") as tmp_dir:
        history, final_metrics, stop_reason = _execute_rounds(
            repo, baseline_report, active_metrics, unseen_metrics, manifest, tournament_fn,
            rounds=rounds, stop_after_no_gain=stop_after_no_gain, slice_limit=slice_limit,
            budget=budget, extra_ctx=extra_ctx, tmp_path=Path(tmp_dir),
            unseen_manifest=unseen_manifest, unseen_limit=unseen_limit,
            tournament_kwargs=tournament_kwargs,
        )
    return {
        "ok": True, "rounds_requested": rounds, "rounds_completed": len(history),
        "stop_reason": stop_reason, "final_rainbolt_index": rainbolt_index(final_metrics),
        "spent_usd": budget.spent_usd, "remaining_usd": budget.remaining_usd,
        "sota_hf_models": hints["hf_models"], "history": history,
    }
