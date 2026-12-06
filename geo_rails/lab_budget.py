"""Sprint budget ledger, dead-end memory, and safe HF model radar."""

from __future__ import annotations

import fcntl
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from ._safe_weights import HF_API_BASE, UnsafeWeightError, inspect_hf_repo

DEFAULT_MAX_USD = 5.0
SOTA_QUERIES = ("geolocalization", "streetclip", "visual place recognition", "geoclip")


class BudgetExceededError(RuntimeError):
    """Raised before dispatching a paid step that would breach the sprint cap."""


@dataclass
class SprintBudget:
    max_usd: float = DEFAULT_MAX_USD
    spent_usd: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def remaining_usd(self) -> float:
        return max(0.0, round(self.max_usd - self.spent_usd, 6))

    def ensure_can_spend(self, est_usd: float, stage: str) -> None:
        if est_usd < 0:
            raise ValueError("estimated spend cannot be negative")
        if self.spent_usd + est_usd > self.max_usd + 1e-9:
            raise BudgetExceededError(
                f"{stage}: est ${est_usd:.2f} + spent ${self.spent_usd:.2f} > cap ${self.max_usd:.2f}"
            )

    def record(self, stage: str, usd: float, detail: str = "") -> None:
        amount = max(0.0, float(usd))
        self.spent_usd = round(self.spent_usd + amount, 6)
        self.events.append({"stage": stage, "usd": round(amount, 6), "detail": detail})
        if self.spent_usd > self.max_usd + 1e-9:
            raise BudgetExceededError(
                f"{stage}: actual spent ${self.spent_usd:.2f} exceeded cap ${self.max_usd:.2f}"
            )


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
    )
    try:
        with handle:
            handle.write(text)
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def log_round(
    log_path: Path,
    dead_ends_path: Path,
    *,
    round_id: str,
    branch: str,
    hypothesis: str,
    stage: str,
    before_idx: float,
    after_idx: float,
    cost_usd: float,
    kept: bool,
    reason: str,
) -> None:
    """Append round outcome to LAB_LOG.md and record reverted swings in DEAD_ENDS.md."""
    status = "KEPT" if kept else "REVERTED"
    line = (
        f"- `{round_id}` `{branch}` [{status} @ {stage}] "
        f"Rainbolt `{before_idx:.2f} -> {after_idx:.2f}` (${cost_usd:.3f}): "
        f"{hypothesis} — {reason}\n"
    )
    lock_file = log_path.with_suffix(".lock")
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        prev = log_path.read_text(encoding="utf-8") if log_path.is_file() else "# Lab Rounds Log\n\n"
        atomic_write(log_path, prev + line)
        if not kept:
            d_prev = (
                dead_ends_path.read_text(encoding="utf-8")
                if dead_ends_path.is_file()
                else "# Dead Ends (Do Not Retry Unchanged)\n\n"
            )
            atomic_write(dead_ends_path, d_prev + f"- `{round_id}`: {hypothesis} — failed at {stage}: {reason}\n")


def read_dead_ends(path: Path, limit: int = 12) -> list[str]:
    if not path.is_file():
        return []
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("- ")]
    return lines[-limit:]


def pick_untested_hypotheses(
    queued: list[str], log_path: Path, dead_ends_path: Path, limit: int,
) -> list[str]:
    """Return up to `limit` queued hypotheses not already logged or reverted."""
    seen_blob = "\n".join(
        p.read_text(encoding="utf-8") for p in (log_path, dead_ends_path) if p.is_file()
    ).lower()
    fresh: list[str] = []
    for raw in queued:
        item = str(raw).strip()
        if item and item.lower() not in seen_blob:
            fresh.append(item)
            if len(fresh) >= limit:
                break
    return fresh


def search_safe_hf_models(
    queries: tuple[str, ...] = SOTA_QUERIES,
    *,
    limit_per_query: int = 5,
    timeout: float = 15.0,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Query HF for geo/VPR repos and keep only verified safetensors <= 2 GiB."""
    client = session or requests
    seen: set[str] = set()
    accepted: list[dict[str, Any]] = []
    for query in queries:
        try:
            resp = client.get(
                HF_API_BASE,
                params={"search": query, "sort": "downloads", "direction": "-1", "limit": limit_per_query},
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            rows = resp.json()
        except (requests.RequestException, ValueError):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            repo_id = str(row.get("id") or "")
            if not repo_id or repo_id in seen:
                continue
            seen.add(repo_id)
            try:
                spec = inspect_hf_repo(repo_id, timeout=timeout, session=session)
            except UnsafeWeightError:
                continue
            accepted.append({
                "repo_id": repo_id,
                "downloads": int(row.get("downloads") or 0),
                "total_mb": round(spec.total_bytes / (1024 * 1024), 1),
                "weight_files": [w.filename for w in spec.weight_files],
            })
    accepted.sort(key=lambda item: item["downloads"], reverse=True)
    return accepted[:10]
