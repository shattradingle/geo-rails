"""Worktree tournament runner for geo-rails with $5 cap and zero-malware gate."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR: Path | None = (
    Path(os.environ["GEO_RAILS_TOOLS_DIR"]).expanduser()
    if os.environ.get("GEO_RAILS_TOOLS_DIR")
    else None
)


def _tools_dir() -> Path | None:
    if TOOLS_DIR is not None:
        return Path(TOOLS_DIR)
    raw = os.environ.get("GEO_RAILS_TOOLS_DIR")
    return Path(raw).expanduser() if raw else None


def _lab_mods() -> tuple[Any, ...]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from geo_rails import _safe_weights, lab_budget, lab_loop, lab_score

    return _safe_weights, lab_budget, lab_loop, lab_score


def _run(
    cmd: list[str], cwd: Path, *, timeout: float = 300.0, env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    _, _, lab_loop, _ = _lab_mods()
    return lab_loop.run_cmd(cmd, cwd, timeout=timeout, env=env)


def _git_output(args: list[str], cwd: Path) -> str:
    _, _, lab_loop, _ = _lab_mods()
    return lab_loop.git_output(args, cwd)


def _summarize_misses(manifest_path: Path, report_path: Path, limit: int = 6) -> list[dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from geo_rails.geo_math import distance_m
    from scripts.eval_blind import load_manifest

    rows = {r.id: r for r in load_manifest(manifest_path)}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    misses: list[dict[str, Any]] = []
    for pred in report.get("predictions") or ():
        pid = str(pred.get("id") or "")
        row = rows.get(pid)
        if row is None:
            continue
        lat, lon = pred.get("lat"), pred.get("lon")
        err = distance_m(row.gt_lat, row.gt_lon, float(lat), float(lon)) if lat is not None and lon is not None else 2e7
        if err > 100.0:
            misses.append({"id": pid, "err_m": round(err, 1), "tier": pred.get("tier"), "tags": list(row.tags)})
    misses.sort(key=lambda m: (1 if 100.0 < m["err_m"] <= 1500.0 else 0, m["err_m"]), reverse=True)
    return misses[:limit]


def _default_propose(
    misses: list[dict[str, Any]], dead_ends: list[str], count: int, extra_context: str = "",
) -> list[str]:
    tdir = _tools_dir()
    llm_roles = (tdir / "llm_roles.py") if tdir is not None else None
    if llm_roles is None or not llm_roles.is_file():
        raise FileNotFoundError(
            "missing llm_roles.py (set GEO_RAILS_TOOLS_DIR or pass --hypotheses JSON)"
        )
    prompt = (
        f"Propose {count} concise, high-impact architectural hypotheses to fix these geo-rails misses "
        f"(never repeat dead ends). Output ONLY JSON object {{\"hypotheses\": [\"...\", ...]}}.\n"
        f"Misses: {json.dumps(misses)}\nDead ends: {json.dumps(dead_ends)}"
    )
    if extra_context:
        prompt += f"\nSafe SOTA context: {extra_context[:1500]}"
    proc = _run([sys.executable, str(llm_roles), "call", "--role", "verify", "--json", "--prompt", prompt], ROOT, timeout=90.0)
    if proc.returncode != 0:
        raise RuntimeError(f"proposal failed: {proc.stderr.strip()[-200:]}")
    hyps = json.loads(proc.stdout).get("hypotheses")
    if not isinstance(hyps, list) or not hyps:
        raise ValueError("LLM returned no hypotheses")
    return [str(h).strip() for h in hyps[:count] if str(h).strip()]


def _default_edit(worktree: Path, hypothesis: str) -> None:
    tdir = _tools_dir()
    ds_run = (tdir / "ds_run.sh") if tdir is not None else None
    if ds_run is None or not ds_run.is_file():
        raise FileNotFoundError(
            "missing ds_run.sh (set GEO_RAILS_TOOLS_DIR or pass --edit-cmd)"
        )
    task = (
        f"In {worktree}, implement ONE focused improvement for: {hypothesis}. "
        "Keep diff concise, non-test files <=350 lines, functions <=80 lines, no torch.load/pickle/trust_remote_code, "
        f"never edit locked harness files, skip cross_review, and run ruff check . + {sys.executable} -m pytest -q ONLY on changed test files and tests/test_v14_upgrades.py before exiting."
    )
    proc = _run(
        ["bash", str(ds_run), "--cwd", str(worktree), task],
        worktree,
        timeout=1800.0,
        env={"DS_SKIP_CHECK": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
    )
    if proc.returncode != 0:
        msg = (proc.stdout.strip() + "\n" + proc.stderr.strip()).strip()[-240:]
        raise RuntimeError(f"ds_run failed: {msg}")


def _snapshot_worktree_diff(worktree: Path) -> str:
    _run(["git", "add", "-N", "."], worktree, timeout=30.0)
    return _git_output(["diff"], worktree)


def _check_worktree_safety_and_hygiene(worktree: Path) -> tuple[bool, str]:
    sw, _, _, _ = _lab_mods()
    diff = _snapshot_worktree_diff(worktree)
    if not diff.strip():
        return False, "empty diff"
    findings = sw.audit_patch_safety(diff)
    if findings:
        return False, "safety gate rejected patch: " + "; ".join(findings[:3])
    ruff = _run(["ruff", "check", "geo_rails", "tests", "scripts"], worktree, timeout=60.0)
    if ruff.returncode != 0:
        return False, "ruff failed: " + ruff.stdout.strip()[:200]
    if shutil.which("deslop-scan"):
        scan = _run(["deslop-scan", "--diff", "."], worktree, timeout=60.0)
        if scan.returncode != 0:
            return False, "deslop-scan blocked: " + scan.stdout.strip()[:200]
    tests = _run([sys.executable, "-m", "pytest", "-q", "tests/test_v14_upgrades.py"], worktree, timeout=120.0)
    if tests.returncode != 0:
        return False, "unit tests failed: " + tests.stdout.strip()[-200:]
    return True, "ok"


def _run_replay(worktree: Path, manifest_path: Path, runs_root: Path) -> tuple[bool, dict[str, Any]]:
    proc = _run(
        [sys.executable, str(ROOT / "scripts/replay_lab.py"), "--manifest", str(manifest_path), "--runs-root", str(runs_root)],
        worktree, timeout=120.0, env={"PYTHONPATH": f"{worktree}:{ROOT}"},
    )
    if proc.returncode != 0:
        return False, {"reason": f"replay error: {proc.stderr.strip()[-180:]}"}
    out = json.loads(proc.stdout)
    verdict = out.get("verdict") or {}
    if verdict and not verdict.get("precision_ok", True):
        return False, {"reason": str(verdict.get("reason") or "replay precision veto")}
    return True, out


def _run_live_eval(
    worktree: Path, manifest: Path, limit: int, out_root: Path,
    budget: Any, est_usd: float, stage: str, eval_cmd: str | None,
) -> tuple[dict[str, Any], float]:
    budget.ensure_can_spend(est_usd, stage)
    cmd = (
        shlex.split(eval_cmd.format(worktree=str(worktree), manifest=str(manifest), limit=limit, out_root=str(out_root)))
        if eval_cmd else [
            sys.executable, str(ROOT / "scripts/eval_blind.py"),
            "--manifest", str(manifest), "--live", "--limit", str(limit),
            "--max-steps", "16", "--model", "vision", "--escalate-role", "vision-high",
            "--escalate-step", "6", "--workers", "1", "--out-root", str(out_root),
        ]
    )
    eval_env = {"PYTHONPATH": f"{worktree}:{ROOT}", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    proc = _run(cmd, worktree, timeout=2400.0, env=eval_env)
    if proc.returncode != 0:
        raise RuntimeError(f"{stage} eval failed: {proc.stderr.strip()[-240:]}")
    metrics = json.loads(proc.stdout).get("metrics") or {}
    actual_cost = float(metrics.get("mean_cost_usd") or 0.0) * int(metrics.get("n") or limit)
    budget.record(stage, actual_cost, f"{manifest.name} n={limit}")
    return metrics, actual_cost


def _cross_family_audit(repo: Path, branch: str) -> tuple[bool, str]:
    _, _, lab_loop, _ = _lab_mods()
    return lab_loop.cross_family_audit(repo, branch, sys.executable)


def _evaluate_candidate(
    worktree: Path, hypothesis: str, *, baseline_metrics: dict[str, Any], manifest: Path,
    replay_runs: Path | None, slice_limit: int, budget: Any,
    edit_cmd: str | None, eval_cmd: str | None,
) -> dict[str, Any]:
    _, _, _, lab_score = _lab_mods()
    try:
        if edit_cmd:
            cmd = shlex.split(edit_cmd.format(worktree=shlex.quote(str(worktree)), hypothesis=shlex.quote(hypothesis)))
            proc = _run(cmd, worktree, timeout=300.0)
            if proc.returncode != 0:
                return {"kept": False, "stage": "edit", "after": baseline_metrics, "cost": 0.0, "reason": proc.stderr.strip()[-180:] or "edit_cmd failed"}
        else:
            _default_edit(worktree, hypothesis)
        ok, why = _check_worktree_safety_and_hygiene(worktree)
        if not ok:
            return {"kept": False, "stage": "hygiene", "after": baseline_metrics, "cost": 0.0, "reason": why}
        pre_eval_diff = _snapshot_worktree_diff(worktree)
        if replay_runs and replay_runs.is_dir():
            r_ok, r_out = _run_replay(worktree, manifest, replay_runs)
            if not r_ok:
                return {"kept": False, "stage": "replay", "after": baseline_metrics, "cost": 0.0, "reason": r_out.get("reason", "replay veto")}
        with tempfile.TemporaryDirectory(prefix="geo_lab_eval_") as eval_dir:
            after_m, cost = _run_live_eval(
                worktree, manifest, slice_limit, Path(eval_dir), budget,
                round(0.05 * slice_limit, 3), f"slice_{slice_limit}", eval_cmd,
            )
        if _snapshot_worktree_diff(worktree) != pre_eval_diff:
            return {"kept": False, "stage": "toctou", "after": baseline_metrics, "cost": cost, "reason": "worktree mutated during evaluation"}
        verdict = lab_score.compare_scores(baseline_metrics, after_m)
        if not verdict.accepted:
            return {"kept": False, "stage": f"slice_{slice_limit}", "after": after_m, "cost": cost, "reason": verdict.reason}
        _run(["git", "add", "-A"], worktree, timeout=30.0)
        _run(["git", "commit", "-m", f"lab: {hypothesis[:65]}"], worktree, timeout=30.0)
        return {"kept": True, "stage": f"slice_{slice_limit}", "after": after_m, "cost": cost, "reason": verdict.reason, "verdict": asdict(verdict)}
    except Exception as exc:  # noqa: BLE001 - ensure worktree reverts cleanly
        return {"kept": False, "stage": "error", "after": baseline_metrics, "cost": 0.0, "reason": f"{type(exc).__name__}: {exc}"}


def _run_branch_gates(
    repo: Path, branch: str, wt_dir: Path, res: dict[str, Any], *,
    eval_cmd: str | None, unseen_manifest: Path | None, unseen_baseline: dict[str, Any] | None,
    unseen_limit: int, unseen_eval_cmd: str | None, budget: Any,
) -> dict[str, Any]:
    _, lab_budget, lab_loop, _ = _lab_mods()
    if res["kept"] and eval_cmd is None:
        a_ok, a_why = _cross_family_audit(repo, branch)
        if not a_ok:
            return {"kept": False, "stage": "audit", "after": res["after"], "cost": res["cost"], "reason": a_why}
    if res["kept"] and unseen_manifest is not None and unseen_baseline is not None:
        def _unseen_eval(wt, man, lim, out_r, bdg, est, stg):
            return _run_live_eval(wt, man, lim, out_r, bdg, est, stg, unseen_eval_cmd)
        try:
            u_ok, u_m, u_cost, u_why = lab_loop.check_unseen_graduation(
                wt_dir, unseen_manifest, unseen_baseline, unseen_limit, budget, _unseen_eval,
            )
        except lab_budget.BudgetExceededError as exc:
            return {"kept": False, "stage": "budget", "after": res["after"], "cost": res["cost"], "reason": str(exc)}
        res["cost"] = round(float(res["cost"]) + u_cost, 6)
        res["unseen_metrics"] = u_m
        if not u_ok:
            return {"kept": False, "stage": f"unseen_{unseen_limit}", "after": res["after"], "cost": res["cost"], "reason": u_why}
    return res


def run_tournament(
    repo: Path, baseline_report: Path, manifest: Path, *,
    replay_runs: Path | None = None, hypotheses_path: Path | None = None,
    branches: int = 2, slice_limit: int = 5, max_usd: float = 5.0,
    budget: Any | None = None, unseen_manifest: Path | None = None,
    unseen_baseline: dict[str, Any] | None = None, unseen_limit: int = 10,
    unseen_eval_cmd: str | None = None, extra_context: str = "",
    edit_cmd: str | None = None, eval_cmd: str | None = None, dry_run: bool = False,
) -> dict[str, Any]:
    _, lab_budget, _, lab_score = _lab_mods()
    active_budget = budget or lab_budget.SprintBudget(max_usd=max_usd)
    base_metrics = json.loads(baseline_report.read_text(encoding="utf-8")).get("metrics") or {}
    base_idx = lab_score.rainbolt_index(base_metrics)
    misses = _summarize_misses(manifest, baseline_report)
    dead_ends = lab_budget.read_dead_ends(repo / "DEAD_ENDS.md")
    queued = json.loads(hypotheses_path.read_text(encoding="utf-8")) if hypotheses_path else []
    hyps = lab_budget.pick_untested_hypotheses(queued, repo / "LAB_LOG.md", repo / "DEAD_ENDS.md", branches)
    if len(hyps) < branches:
        hyps.extend(_default_propose(misses, dead_ends + hyps, branches - len(hyps), extra_context=extra_context))
    run_id = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    if dry_run:
        return {"ok": True, "dry_run": True, "baseline_index": base_idx, "misses": misses, "hypotheses": hyps, "max_usd": active_budget.max_usd}
    winners: list[tuple[float, str, str, dict[str, Any]]] = []
    outcomes: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix=f"geo_wt_{run_id}_") as wt_root:
        for i, hyp in enumerate(hyps, start=1):
            branch, wt_dir = f"lab/{run_id}-c{i}", Path(wt_root) / f"c{i}"
            _git_output(["worktree", "add", "-b", branch, str(wt_dir), "HEAD"], repo)
            res = _evaluate_candidate(
                wt_dir, hyp, baseline_metrics=base_metrics, manifest=manifest, replay_runs=replay_runs,
                slice_limit=slice_limit, budget=active_budget, edit_cmd=edit_cmd, eval_cmd=eval_cmd,
            )
            res = _run_branch_gates(
                repo, branch, wt_dir, res, eval_cmd=eval_cmd, unseen_manifest=unseen_manifest,
                unseen_baseline=unseen_baseline, unseen_limit=unseen_limit,
                unseen_eval_cmd=unseen_eval_cmd, budget=active_budget,
            )
            after_idx = lab_score.rainbolt_index(res["after"])
            outcomes.append({"branch": branch, "hypothesis": hyp, "after_index": after_idx, **res})
            _run(["git", "worktree", "remove", "--force", str(wt_dir)], repo, timeout=30.0)
            if res["kept"]:
                winners.append((after_idx, branch, hyp, res))
            else:
                _run(["git", "branch", "-D", branch], repo, timeout=30.0)
                lab_budget.log_round(
                    repo / "LAB_LOG.md", repo / "DEAD_ENDS.md", round_id=run_id, branch=branch,
                    hypothesis=hyp, stage=res["stage"], before_idx=base_idx, after_idx=after_idx,
                    cost_usd=res["cost"], kept=False, reason=res["reason"],
                )
    merged: dict[str, Any] | None = None
    if winners:
        winners.sort(reverse=True)
        win_idx, win_branch, win_hyp, win_res = winners[0]
        _git_output(["merge", "--ff-only", win_branch], repo)
        lab_budget.log_round(
            repo / "LAB_LOG.md", repo / "DEAD_ENDS.md", round_id=run_id, branch=win_branch,
            hypothesis=win_hyp, stage=win_res["stage"], before_idx=base_idx, after_idx=win_idx,
            cost_usd=win_res["cost"], kept=True, reason=win_res["reason"],
        )
        for _, lose_branch, _, _ in winners[1:]:
            _run(["git", "branch", "-D", lose_branch], repo, timeout=15.0)
        merged = {"branch": win_branch, "hypothesis": win_hyp, "after_index": win_idx,
                  "metrics": win_res["after"], "unseen_metrics": win_res.get("unseen_metrics")}
    return {"ok": True, "baseline_index": base_idx, "spent_usd": active_budget.spent_usd, "merged": merged, "outcomes": outcomes}


def main(argv: list[str] | None = None) -> int:
    _, _, lab_loop, _ = _lab_mods()
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--repo", {"type": Path, "default": ROOT}), ("--baseline-report", {"type": Path, "required": True}),
        ("--manifest", {"type": Path, "required": True}), ("--replay-runs", {"type": Path, "default": None}),
        ("--hypotheses", {"type": Path, "default": None}), ("--branches", {"type": int, "default": 2}),
        ("--slice-limit", {"type": int, "default": 5}), ("--max-usd", {"type": float, "default": 5.0}),
        ("--rounds", {"type": int, "default": 1}), ("--stop-after-no-gain", {"type": int, "default": 3}),
        ("--unseen-manifest", {"type": Path, "default": None}), ("--unseen-baseline", {"type": Path, "default": None}),
        ("--unseen-limit", {"type": int, "default": 10}), ("--unseen-eval-cmd", {"default": None}),
        ("--scout-hf", {"action": "store_true"}), ("--edit-cmd", {"default": None}),
        ("--eval-cmd", {"default": None}), ("--dry-run", {"action": "store_true"}),
    ):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    repo = args.repo.expanduser().resolve()
    u_man = args.unseen_manifest.expanduser() if args.unseen_manifest else None
    u_base = args.unseen_baseline.expanduser() if args.unseen_baseline else None
    common = {
        "replay_runs": args.replay_runs.expanduser() if args.replay_runs else None,
        "hypotheses_path": args.hypotheses.expanduser() if args.hypotheses else None,
        "branches": args.branches, "edit_cmd": args.edit_cmd, "eval_cmd": args.eval_cmd,
        "dry_run": args.dry_run, "unseen_eval_cmd": args.unseen_eval_cmd,
    }
    if args.rounds > 1:
        out = lab_loop.run_multi_round_loop(
            repo, args.baseline_report.expanduser(), args.manifest.expanduser(), run_tournament,
            rounds=args.rounds, stop_after_no_gain=args.stop_after_no_gain, max_usd=args.max_usd,
            slice_limit=args.slice_limit, unseen_baseline_path=u_base, unseen_manifest=u_man,
            unseen_limit=args.unseen_limit, scout_hf=args.scout_hf, **common,
        )
    else:
        ub = json.loads(u_base.read_text(encoding="utf-8")).get("metrics") or {} if u_base and u_base.is_file() else None
        out = run_tournament(
            repo, args.baseline_report.expanduser(), args.manifest.expanduser(),
            slice_limit=args.slice_limit, max_usd=args.max_usd, unseen_manifest=u_man,
            unseen_baseline=ub, unseen_limit=args.unseen_limit, **common,
        )
    print(json.dumps(out, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
