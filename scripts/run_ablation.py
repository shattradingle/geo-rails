"""Reproducible C0-C3 matched benchmark runner for Geo Rails.

Reads strictly opaque model-facing inputs (``{"id", "image"}`` only, rejecting
any ground-truth, provenance, source, or tag keys), pins git/config/role/input
hashes, enforces a provider call and cost budget, records elapsed time and
per-call costs/failures honestly, and emits ``predictions.json`` files directly
scorable by ``scripts/eval_blind.py --manifest ... --rescore ...``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geo_rails._detective_llm import (  # noqa: E402
    CallBudget,
    LlmSettings,
    Provider,
    load_roles,
    resolve_chain,
)
from geo_rails._detective_prompt import TOOLS  # noqa: E402
from geo_rails.detective import investigate  # noqa: E402
from scripts._blind_io import _atomic_text  # noqa: E402
from scripts.eval_blind import _failure  # noqa: E402

ALLOWED_INPUT_KEYS = frozenset({"id", "image"})
C0_TOOLS = frozenset({"add_hypothesis", "finish"})
C1_TOOLS = frozenset({
    "crop", "ocr", "plonk", "geoclip", "meta_lookup",
    "exclude", "add_hypothesis", "finish",
})
ALL_TOOLS = frozenset(TOOLS.keys())
CONFIG_ORDER = ("C0", "C1", "C2", "C3")


@dataclass(frozen=True)
class BlindInput:
    id: str
    image: str


@dataclass(frozen=True)
class AblationConfig:
    config_id: str
    description: str
    auto_intake: bool
    auto_reverse: bool
    spot_snap: bool
    g3_tiebreak: bool
    allowed_tools: tuple[str, ...]
    max_steps: int
    model_role: str
    free_first: bool
    escalate_role: str | None
    escalate_step: int
    strict_routing: bool = True


@dataclass(frozen=True)
class PredictionRecord:
    id: str
    lat: float | None
    lon: float | None
    tier: str
    steps: int
    cost_usd: float
    error: str
    elapsed_s: float
    turns: int
    provider_calls: int
    model_used: str | None
    escalated_role: str | None
    budget_exhausted: bool
    early_failure: bool
    call_log: list[dict[str, Any]]
    proposed_tier: str = "ABSTAIN"
    proposed_lat: float | None = None
    proposed_lon: float | None = None
    timeout_no_finish: bool = False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(repo: Path = ROOT) -> dict[str, Any]:
    commit = "unknown"
    dirty = False
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=5.0,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain"],
            text=True, stderr=subprocess.DEVNULL, timeout=5.0,
        )
        dirty = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"git_commit": commit, "git_dirty": dirty}


def _parse_blind_row(raw: object, where: str) -> BlindInput:
    if not isinstance(raw, dict):
        raise TypeError(f"{where}: row must be a JSON object")
    keys = set(raw.keys())
    if keys != ALLOWED_INPUT_KEYS:
        extra = sorted(keys - ALLOWED_INPUT_KEYS)
        missing = sorted(ALLOWED_INPUT_KEYS - keys)
        raise ValueError(
            f"{where}: blind inputs must contain ONLY {sorted(ALLOWED_INPUT_KEYS)} "
            f"(extra={extra}, missing={missing})"
        )
    rid, image = raw["id"], raw["image"]
    if not isinstance(rid, str) or not rid.strip():
        raise ValueError(f"{where}: id must be non-blank text")
    if not isinstance(image, str) or not image.strip():
        raise ValueError(f"{where}: image must be non-blank text")
    return BlindInput(rid.strip(), image.strip())


def load_blind_inputs(path: str | Path) -> list[BlindInput]:
    """Load strictly opaque ``{"id", "image"}`` rows; reject any GT/provenance keys."""
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"blind inputs file missing: {target}")
    rows: list[BlindInput] = []
    seen_ids: set[str] = set()
    with target.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f"{target}:{lineno}"
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: {exc}") from exc
            row = _parse_blind_row(raw, where)
            if row.id in seen_ids:
                raise ValueError(f"{where}: duplicate id {row.id!r}")
            seen_ids.add(row.id)
            rows.append(row)
    if not rows:
        raise ValueError(f"{target}: blind inputs file has no rows")
    return rows


def resolve_input_image(row: BlindInput, base_dir: Path) -> Path:
    if row.image.startswith(("http://", "https://")):
        raise ValueError(f"{row.id}: remote image URLs are forbidden in blind ablation inputs")
    path = Path(row.image).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    if not path.is_file():
        raise FileNotFoundError(f"{row.id}: input image missing: {path}")
    return path


def select_inputs(
    rows: list[BlindInput], limit: int | None = None, ids: str | None = None,
) -> list[BlindInput]:
    if ids:
        wanted = list(dict.fromkeys(p.strip() for p in ids.split(",") if p.strip()))
        if not wanted:
            raise ValueError("--ids must contain at least one id")
        by_id = {row.id: row for row in rows}
        missing = [item for item in wanted if item not in by_id]
        if missing:
            raise ValueError(f"unknown --ids: {', '.join(missing)}")
        chosen = [by_id[item] for item in wanted]
        return chosen[:limit] if limit is not None else chosen
    return rows[:limit] if limit is not None else list(rows)


def build_configs(
    *,
    selected: Sequence[str] = CONFIG_ORDER,
    max_steps: int = 15,
    model_role: str = "vision",
    free_first: bool = True,
    escalate_role: str = "vision-high",
    escalate_step: int = 6,
    allow_paid_reverse: bool = False,
    strict_routing: bool = True,
) -> list[AblationConfig]:
    c2_tools = tuple(sorted(ALL_TOOLS if allow_paid_reverse else (ALL_TOOLS - {"reverse"})))
    catalog = {
        "C0": AblationConfig(
            config_id="C0",
            description="Vision-only baseline: single model, no intake, no deterministic rails, no snap/G3",
            auto_intake=False,
            auto_reverse=False,
            spot_snap=False,
            g3_tiebreak=False,
            allowed_tools=tuple(sorted(C0_TOOLS)),
            max_steps=max_steps,
            model_role=model_role,
            free_first=free_first,
            escalate_role=None,
            escalate_step=escalate_step,
            strict_routing=strict_routing,
        ),
        "C1": AblationConfig(
            config_id="C1",
            description="+ Cheap deterministic clues: Turn-0 OCR/cues_auto/PLONK/GeoCLIP/StreetCLIP, local clue tools only",
            auto_intake=True,
            auto_reverse=False,
            spot_snap=False,
            g3_tiebreak=True,
            allowed_tools=tuple(sorted(C1_TOOLS)),
            max_steps=max_steps,
            model_role=model_role,
            free_first=free_first,
            escalate_role=None,
            escalate_step=escalate_step,
            strict_routing=strict_routing,
        ),
        "C2": AblationConfig(
            config_id="C2",
            description="+ Geometric verification path: street/match/pose tools, spot_snap, deterministic proof gate",
            auto_intake=True,
            auto_reverse=allow_paid_reverse,
            spot_snap=True,
            g3_tiebreak=True,
            allowed_tools=c2_tools,
            max_steps=max_steps,
            model_role=model_role,
            free_first=free_first,
            escalate_role=None,
            escalate_step=escalate_step,
            strict_routing=strict_routing,
        ),
        "C3": AblationConfig(
            config_id="C3",
            description="+ Escalation: C2 plus mid-run role escalation for unresolved cases",
            auto_intake=True,
            auto_reverse=allow_paid_reverse,
            spot_snap=True,
            g3_tiebreak=True,
            allowed_tools=c2_tools,
            max_steps=max_steps,
            model_role=model_role,
            free_first=free_first,
            escalate_role=escalate_role,
            escalate_step=escalate_step,
            strict_routing=strict_routing,
        ),
    }
    ordered: list[AblationConfig] = []
    for cid in selected:
        key = cid.strip().upper()
        if key not in catalog:
            raise ValueError(f"unknown config id: {cid!r} (expected subset of {CONFIG_ORDER})")
        ordered.append(catalog[key])
    return ordered


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return round(ordered[idx], 4)


def _offline_dry_settings(model_role: str, escalate_role: str) -> LlmSettings:
    free_prov = Provider(
        "freellmapi", "http://127.0.0.1:0", (), (), {},
        {"gemini-3.8-flash": (0.0, 0.0), "glm-5.3-flash": (0.0, 0.0)},
    )
    dry_prov = Provider(
        "dryrun", "http://127.0.0.1:0", (), (), {},
        {"base": (0.0, 0.0), "escalated": (0.0, 0.0)},
    )
    roles = {
        "vision": ("dryrun/base",),
        model_role: ("dryrun/base",),
        escalate_role: ("dryrun/escalated",),
    }
    return LlmSettings({"freellmapi": free_prov, "dryrun": dry_prov}, roles, Path("<dry-run>"))


def _chain_summary(
    settings: LlmSettings, role: str, free_first: bool, *, strict: bool = False,
) -> dict[str, Any]:
    chain = resolve_chain(settings, role, free_first, strict=strict)
    free_models: list[str] = []
    paid_models: list[dict[str, Any]] = []
    for mid in chain:
        in_r, out_r = settings.rates_for(mid)
        if in_r == 0.0 and out_r == 0.0:
            free_models.append(mid)
        else:
            paid_models.append({"model_id": mid, "in_per_1m": in_r, "out_per_1m": out_r})
    return {
        "role": role,
        "free_first": free_first,
        "chain": chain,
        "free_models": free_models,
        "paid_models": paid_models,
    }


def run_preflight(
    inputs_path: str | Path,
    configs: list[AblationConfig],
    *,
    limit: int | None = None,
    ids: str | None = None,
    max_provider_calls: int | None = None,
    max_cost_usd: float | None = None,
    roles_path: str | Path | None = None,
    settings: LlmSettings | None = None,
) -> dict[str, Any]:
    """Validate opaque inputs, pinned configs, role chains, and budget without spending."""
    t0 = time.perf_counter()
    target = Path(inputs_path).expanduser()
    rows = load_blind_inputs(target)
    selected = select_inputs(rows, limit, ids)
    missing_images: list[str] = []
    for row in selected:
        try:
            resolve_input_image(row, target.parent)
        except (FileNotFoundError, ValueError) as exc:
            missing_images.append(str(exc))
    llm_settings = settings or load_roles(roles_path)
    roles_file = llm_settings.path
    roles_sha = sha256_file(roles_file) if roles_file.is_file() else "in-memory"
    chains: dict[str, Any] = {}
    warnings: list[str] = []
    any_paid = False
    for cfg in configs:
        base_c = _chain_summary(
            llm_settings, cfg.model_role, cfg.free_first, strict=cfg.strict_routing,
        )
        esc_c = (
            _chain_summary(
                llm_settings, cfg.escalate_role, False, strict=cfg.strict_routing,
            )
            if cfg.escalate_role else None
        )
        if base_c["paid_models"] or (esc_c and esc_c["paid_models"]):
            any_paid = True
        chains[cfg.config_id] = {"base": base_c, "escalate": esc_c}
    if any_paid:
        warnings.append(
            "Resolved model chains include paid OpenRouter models; live runs can incur spend if free models fail or escalate."
        )
    if any(cfg.auto_reverse for cfg in configs):
        warnings.append("auto_reverse is enabled; SerpAPI quota will be consumed.")
    if max_provider_calls is None or max_provider_calls <= 0:
        warnings.append("max_provider_calls is unset or <= 0; live run requires an explicit positive cap.")
    worst_case_calls = sum(len(selected) * cfg.max_steps for cfg in configs)
    ok = not missing_images and bool(selected)
    return {
        "ok": ok,
        "ready_for_live": ok and bool(max_provider_calls and max_provider_calls > 0),
        "cold_start_s": round(time.perf_counter() - t0, 4),
        **git_provenance(),
        "inputs_path": str(target),
        "inputs_sha256": sha256_file(target),
        "total_rows": len(rows),
        "selected_count": len(selected),
        "selected_ids": [r.id for r in selected],
        "missing_images": missing_images,
        "roles_path": str(roles_file),
        "roles_sha256": roles_sha,
        "budget": {
            "max_provider_calls": max_provider_calls,
            "max_cost_usd": max_cost_usd,
            "worst_case_calls_unbounded": worst_case_calls,
        },
        "configs": [asdict(cfg) for cfg in configs],
        "resolved_chains": chains,
        "warnings": warnings,
    }


def _num(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, int | float):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _record_from_payload(rid: str, payload: dict[str, Any], wall_s: float) -> PredictionRecord:
    final = payload.get("final") if isinstance(payload.get("final"), dict) else {}
    proposal = payload.get("model_proposal") or {}
    steps = payload.get("steps")
    error = _failure(payload)
    tier = str(payload.get("tier") or "ABSTAIN")
    budget_exhausted = bool(payload.get("budget_exhausted", False))
    call_log = payload.get("call_log") if isinstance(payload.get("call_log"), list) else []
    return PredictionRecord(
        id=rid,
        lat=_num(final.get("lat")),
        lon=_num(final.get("lon")),
        tier=tier,
        steps=int(steps) if isinstance(steps, int) and not isinstance(steps, bool) else 0,
        cost_usd=round(_num(payload.get("est_cost_usd")) or 0.0, 6),
        error=error,
        elapsed_s=round(_num(payload.get("elapsed_s")) or wall_s, 4),
        turns=int(payload.get("turns") or 0),
        provider_calls=int(payload.get("provider_calls") or len(call_log)),
        model_used=payload.get("model_used") if isinstance(payload.get("model_used"), str) else None,
        escalated_role=payload.get("escalated_role") if isinstance(payload.get("escalated_role"), str) else None,
        budget_exhausted=budget_exhausted,
        early_failure=bool(error or budget_exhausted or tier == "ERROR"),
        call_log=call_log,
        proposed_tier=str(proposal.get("tier") or "ABSTAIN"),
        proposed_lat=_num(proposal.get("lat")),
        proposed_lon=_num(proposal.get("lon")),
        timeout_no_finish=bool(payload.get("timeout_no_finish")),
    )


def _make_dry_run_llm(cfg: AblationConfig) -> Callable[..., dict[str, Any]]:
    """Deterministic zero-spend LLM stub exercising each config's owning path."""
    state = {"turn": 0}

    def _reply(action: str, args: dict[str, Any], thought: str) -> dict[str, Any]:
        body = json.dumps({"thought": thought, "action": action, "args": args})
        return {
            "choices": [{"message": {"content": body}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 35},
        }

    def _fn(_messages: Any, timeout: float = 60.0) -> dict[str, Any]:
        _ = timeout
        step = state["turn"]
        state["turn"] += 1
        if cfg.config_id == "C0":
            if step == 0:
                return _reply("add_hypothesis", {"lat": 51.5, "lon": -0.1, "label": "dry-c0", "evidence": "vision-only"}, "vision guess")
            return _reply("finish", {"candidate_id": "h01", "proposed_tier": "RING", "summary": "dry C0"}, "done")
        if cfg.config_id == "C1":
            if step == 0:
                return _reply("add_hypothesis", {"lat": 51.5, "lon": -0.1, "label": "dry-c1", "evidence": "intake-clues"}, "clue guess")
            return _reply("finish", {"candidate_id": "h01", "proposed_tier": "RING", "summary": "dry C1"}, "done")
        if cfg.config_id == "C3" and step < cfg.escalate_step:
            return _reply("add_hypothesis", {"lat": 51.5 + step * 0.001, "lon": -0.1, "label": f"dry-c3-{step}", "evidence": "probe"}, "iterate to escalation")
        if step == 0:
            return _reply("add_hypothesis", {"lat": 51.5, "lon": -0.1, "label": "dry-c2", "evidence": "geom-probe"}, "propose")
        return _reply("finish", {"candidate_id": "h01", "proposed_tier": "RING", "summary": f"dry {cfg.config_id}"}, "done")

    return _fn


def _summarize_records(records: list[PredictionRecord], total_s: float) -> dict[str, Any]:
    elapsed = [r.elapsed_s for r in records if r.elapsed_s > 0.0]
    return {
        "n": len(records),
        "total_elapsed_s": round(total_s, 4),
        "p50_elapsed_s": _percentile(elapsed, 50.0),
        "p95_elapsed_s": _percentile(elapsed, 95.0),
        "total_provider_calls": sum(r.provider_calls for r in records),
        "total_turns": sum(r.turns for r in records),
        "total_cost_usd": round(sum(r.cost_usd for r in records), 6),
        "early_failures": sum(1 for r in records if r.early_failure),
        "budget_exhausted_items": sum(1 for r in records if r.budget_exhausted),
        "escalated_items": sum(1 for r in records if r.escalated_role),
        "tier_counts": {
            tier: sum(1 for r in records if r.tier == tier)
            for tier in ("CONFIRMED", "RING", "ABSTAIN", "ERROR")
        },
    }


def _load_completed_payload(saved: Path) -> dict[str, Any] | None:
    if not saved.is_file():
        return None
    try:
        payload = json.loads(saved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if str(payload.get("error") or "").strip():
        return None
    if bool(payload.get("budget_exhausted", False)):
        return None
    if payload.get("tier") not in {"CONFIRMED", "RING", "ABSTAIN"}:
        return None
    return payload


def _validate_resume_doc(
    pred_path: Path, cfg: AblationConfig, preflight: dict[str, Any],
) -> None:
    if not pred_path.is_file():
        return
    try:
        prior = json.loads(pred_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot resume corrupt predictions file {pred_path}: {exc}") from exc
    if not isinstance(prior, dict):
        raise TypeError(f"cannot resume non-object predictions file {pred_path}")
    if prior.get("inputs_sha256") != preflight["inputs_sha256"]:
        raise ValueError(f"resume mismatch on inputs_sha256 in {pred_path}")
    prior_roles = prior.get("roles_sha256")
    curr_roles = preflight["roles_sha256"]
    if prior_roles != "in-memory" and curr_roles != "in-memory" and prior_roles != curr_roles:
        raise ValueError(f"resume mismatch on roles_sha256 in {pred_path}")
    if prior.get("config") != json.loads(json.dumps(asdict(cfg))):
        raise ValueError(f"resume mismatch on config {cfg.config_id} in {pred_path}")


def _incomplete_reasons(stats: dict[str, Any], expected_n: int) -> list[str]:
    reasons: list[str] = []
    if stats["n"] != expected_n:
        reasons.append(f"count_mismatch({stats['n']}/{expected_n})")
    if stats["budget_exhausted_items"] > 0:
        reasons.append(f"budget_exhausted_items({stats['budget_exhausted_items']})")
    if stats["early_failures"] > 0:
        reasons.append(f"early_failures({stats['early_failures']})")
    if stats["tier_counts"]["ERROR"] > 0:
        reasons.append(f"error_items({stats['tier_counts']['ERROR']})")
    return reasons


def _pin_run(out_root, target, preflight, all_rows, dry_run):
    source = hashlib.sha256()
    for path in sorted([*ROOT.joinpath("geo_rails").rglob("*.py"),
                        *ROOT.joinpath("geo_rails/data").rglob("*.json"), Path(__file__).resolve(), ROOT / "scripts/eval_blind.py"]):
        source.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    index = os.environ.get("GEO_RAILS_REFERENCE_INDEX")
    places = os.environ.get("GEO_RAILS_REFERENCE_PLACES")
    identity = {
        "reference_index_sha256": sha256_file(Path(index).expanduser()) if index else None,
        "reference_places_sha256": sha256_file(Path(places).expanduser()) if places else None,
        "reference_hybrid": os.getenv("GEO_RAILS_REFERENCE_HYBRID") == "1",
        "reference_min_similarity": os.getenv("GEO_RAILS_REFERENCE_MIN_SIM"),
        "source_sha256": source.hexdigest(),
        "inputs_sha256": preflight["inputs_sha256"],
        "roles_sha256": preflight["roles_sha256"],
        "mode": "dry_run" if dry_run else "live",
        "images": {r.id: sha256_file(resolve_input_image(r, target.parent)) for r in all_rows},
    }
    stamp = out_root / "run_identity.json"
    if stamp.exists():
        if json.loads(stamp.read_text()) != identity:
            raise ValueError("run identity mismatch: use a new output directory")
    elif any(out_root.glob("*/items/*/investigate.json")):
        raise ValueError("unversioned results: use a new output directory")
    else:
        _atomic_text(stamp, json.dumps(identity, sort_keys=True))
    return identity


def _pin_config(cfg_root, cfg, preflight, resume):
    pred_path = cfg_root / "predictions.json"
    if not resume and (pred_path.exists() or (cfg_root / "items").exists()):
        raise ValueError("existing results: use --resume or a new output directory")
    _validate_resume_doc(pred_path, cfg, preflight)
    config_stamp = cfg_root / "config.json"
    config_json = json.dumps([asdict(cfg), preflight["resolved_chains"][cfg.config_id]], sort_keys=True)
    if config_stamp.exists() and config_stamp.read_text() != config_json:
        raise ValueError(f"resume mismatch on config {cfg.config_id}")
    _atomic_text(config_stamp, config_json)
    return pred_path


def _merge_records(records, all_rows, cfg_root):
    merged = {r.id: r for r in records}
    for item in all_rows:
        if item.id not in merged:
            payload = _load_completed_payload(cfg_root / "items" / item.id / "investigate.json")
            if payload is not None:
                merged[item.id] = _record_from_payload(item.id, payload, 0.0)
    cumulative = [merged[r.id] for r in all_rows if r.id in merged]
    return cumulative


def run_ablation(
    inputs_path: str | Path,
    out_dir: str | Path,
    configs: list[AblationConfig],
    *,
    limit: int | None = None,
    ids: str | None = None,
    max_provider_calls: int | None = None,
    max_cost_usd: float | None = None,
    resume: bool = False,
    dry_run: bool = False,
    roles_path: str | Path | None = None,
    settings: LlmSettings | None = None,
    llm_factory: Callable[[AblationConfig, BlindInput], Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    """Run matched C0-C3 configs on identical opaque IDs under a shared budget."""
    t_start = time.perf_counter()
    target = Path(inputs_path).expanduser()
    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    effective_settings = settings or (
        _offline_dry_settings(configs[0].model_role, configs[-1].escalate_role or "vision-high")
        if dry_run else load_roles(roles_path)
    )
    preflight = run_preflight(
        target, configs, limit=limit, ids=ids,
        max_provider_calls=max_provider_calls, max_cost_usd=max_cost_usd,
        settings=effective_settings,
    )
    if not preflight["ok"]:
        raise RuntimeError(f"preflight failed: {preflight['missing_images']}")
    all_rows = load_blind_inputs(target)
    rows = select_inputs(all_rows, limit, ids)
    identity = _pin_run(out_root, target, preflight, all_rows, dry_run)
    budget = CallBudget(max_calls=max_provider_calls, max_cost_usd=max_cost_usd)
    cold_start_s = round(time.perf_counter() - t_start, 4)

    config_summaries: dict[str, Any] = {}
    for cfg in configs:
        cfg_root = out_root / cfg.config_id
        cfg_root.mkdir(parents=True, exist_ok=True)
        pred_path = _pin_config(cfg_root, cfg, preflight, resume)
        cfg_t0 = time.perf_counter()
        records: list[PredictionRecord] = []
        for row in rows:
            item_dir = cfg_root / "items" / row.id
            saved = item_dir / "investigate.json"
            if resume:
                payload = _load_completed_payload(saved)
                if payload is not None:
                    records.append(_record_from_payload(row.id, payload, 0.0))
                    continue
            if budget.exhausted:
                reason = budget.exhausted_reason or "provider call budget exhausted"
                records.append(PredictionRecord(
                    id=row.id, lat=None, lon=None, tier="ERROR", steps=0,
                    cost_usd=0.0, error=f"BudgetExceededError: {reason}",
                    elapsed_s=0.0, turns=0, provider_calls=0,
                    model_used=None, escalated_role=None,
                    budget_exhausted=True, early_failure=True, call_log=[],
                ))
                continue
            if item_dir.exists():
                # An interrupted run may otherwise seed a retry with stale board evidence.
                archive = cfg_root / "attempts" / row.id
                archive.mkdir(parents=True, exist_ok=True)
                item_dir.rename(archive / str(time.time_ns()))
            img = resolve_input_image(row, target.parent)
            llm_fn = (
                llm_factory(cfg, row) if llm_factory is not None
                else (_make_dry_run_llm(cfg) if dry_run else None)
            )
            item_t0 = time.perf_counter()
            try:
                payload = investigate(
                    str(img),
                    str(item_dir),
                    max_steps=cfg.max_steps,
                    model_role=cfg.model_role,
                    free_first=cfg.free_first,
                    llm_fn=llm_fn,
                    settings=effective_settings,
                    auto_intake=cfg.auto_intake,
                    spot_snap=cfg.spot_snap,
                    escalate_role=cfg.escalate_role,
                    escalate_step=cfg.escalate_step,
                    allowed_tools=cfg.allowed_tools,
                    auto_reverse=cfg.auto_reverse,
                    g3_tiebreak=cfg.g3_tiebreak,
                    call_budget=budget,
                    strict_routing=cfg.strict_routing,
                )
                records.append(_record_from_payload(row.id, payload, time.perf_counter() - item_t0))
            except (OSError, ValueError, TypeError, RuntimeError, TimeoutError) as exc:
                records.append(PredictionRecord(
                    id=row.id, lat=None, lon=None, tier="ERROR", steps=0,
                    cost_usd=0.0, error=f"{type(exc).__name__}: {exc}",
                    elapsed_s=round(time.perf_counter() - item_t0, 4),
                    turns=0, provider_calls=0, model_used=None, escalated_role=None,
                    budget_exhausted=budget.exhausted, early_failure=True, call_log=[],
                ))
        cfg_elapsed = time.perf_counter() - cfg_t0
        cfg_stats = _summarize_records(records, cfg_elapsed)
        reasons = _incomplete_reasons(cfg_stats, len(rows))
        cfg_complete = not reasons
        # Keep batch status separate from the full, manifest-ordered score input.
        cumulative = _merge_records(records, all_rows, cfg_root)
        stats = _summarize_records(cumulative, sum(r.elapsed_s for r in cumulative))
        missing = _incomplete_reasons(stats, len(all_rows))
        pred_doc = {
            "schema_version": 2,
            "source_sha256": identity["source_sha256"],
            "reference_index_sha256": identity["reference_index_sha256"],
            "reference_places_sha256": identity["reference_places_sha256"],
            "reference_hybrid": identity["reference_hybrid"],
            "reference_min_similarity": identity["reference_min_similarity"],
            "expected_count": len(all_rows),
            "mode": "dry_run" if dry_run else "live",
            "complete": not missing,
            "incomplete_reasons": missing,
            "config": asdict(cfg),
            "resolved_chain": preflight["resolved_chains"][cfg.config_id],
            "git_commit": preflight["git_commit"],
            "git_dirty": preflight["git_dirty"],
            "inputs_path": preflight["inputs_path"],
            "inputs_sha256": preflight["inputs_sha256"],
            "roles_sha256": preflight["roles_sha256"],
            "selected_ids": [r.id for r in cumulative],
            "cold_start_s": cold_start_s,
            "batch_budget": budget.snapshot(),
            "stats": stats,
            "predictions": [asdict(r) for r in cumulative],
        }
        _atomic_text(pred_path, json.dumps(pred_doc, indent=2, sort_keys=True) + "\n")
        config_summaries[cfg.config_id] = {
            "predictions_path": str(pred_path),
            "complete": cfg_complete,
            "incomplete_reasons": reasons,
            "stats": cfg_stats,
        }

    all_complete = (
        all(entry["complete"] for entry in config_summaries.values())
        and not budget.exhausted
    )
    summary = {
        "ok": all_complete,
        "complete": all_complete,
        "mode": "dry_run" if dry_run else "live",
        "cold_start_s": cold_start_s,
        "total_elapsed_s": round(time.perf_counter() - t_start, 4),
        "git_commit": preflight["git_commit"],
        "git_dirty": preflight["git_dirty"],
        "inputs_path": preflight["inputs_path"],
        "inputs_sha256": preflight["inputs_sha256"],
        "selected_ids": preflight["selected_ids"],
        "budget": budget.snapshot(),
        "configs": config_summaries,
    }
    _atomic_text(out_root / "ablation_summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, help="Path to strict opaque blind_inputs.jsonl")
    parser.add_argument("--out-dir", default="/tmp/geo_ablation_dry", help="Output directory for predictions and summary")
    parser.add_argument("--configs", default="C0,C1,C2,C3", help="Comma-separated subset of C0,C1,C2,C3")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of rows")
    parser.add_argument("--ids", default=None, help="Optional comma-separated opaque IDs")
    parser.add_argument("--max-steps", type=int, default=15, help="Max detective steps per image")
    parser.add_argument("--model-role", default="vision", help="Base LLM role from llm_roles.json")
    parser.add_argument("--no-free-first", action="store_true", help="Disable free-first routing")
    parser.add_argument("--no-strict-routing", action="store_true", help="Allow default FREE_MODELS fallback injection")
    parser.add_argument("--escalate-role", default="vision-high", help="C3 escalation role")
    parser.add_argument("--escalate-step", type=int, default=6, help="C3 escalation step")
    parser.add_argument("--allow-paid-reverse", action="store_true", help="Enable SerpAPI reverse in C2/C3 (default off)")
    parser.add_argument("--max-provider-calls", type=int, default=None, help="Hard provider call cap across the run")
    parser.add_argument("--max-cost-usd", type=float, default=None, help="Optional hard USD cost cap across the run")
    parser.add_argument("--roles-path", default=None, help="Optional override for llm_roles.json")
    parser.add_argument("--resume", action="store_true", help="Reuse completed item investigate.json files")
    parser.add_argument("--preflight", action="store_true", help="Validate inputs, chains, and budget without running")
    parser.add_argument("--dry-run", action="store_true", help="Zero-spend end-to-end dry run with local stub LLM")
    parser.add_argument("--live", action="store_true", help="Execute real provider calls (requires --confirm-live)")
    parser.add_argument("--confirm-live", action="store_true", help="Explicit confirmation required for --live")
    args = parser.parse_args(argv)

    selected_cfgs = [c.strip() for c in args.configs.split(",") if c.strip()]
    configs = build_configs(
        selected=selected_cfgs,
        max_steps=args.max_steps,
        model_role=args.model_role,
        free_first=not args.no_free_first,
        escalate_role=args.escalate_role,
        escalate_step=args.escalate_step,
        allow_paid_reverse=args.allow_paid_reverse,
        strict_routing=not args.no_strict_routing,
    )
    if args.live:
        if not args.confirm_live:
            print("Refusing --live without --confirm-live.", file=sys.stderr)
            return 2
        if not args.max_provider_calls or args.max_provider_calls <= 0:
            print("Refusing --live without a positive --max-provider-calls cap.", file=sys.stderr)
            return 2
        result = run_ablation(
            args.inputs, args.out_dir, configs,
            limit=args.limit, ids=args.ids,
            max_provider_calls=args.max_provider_calls,
            max_cost_usd=args.max_cost_usd,
            resume=args.resume, dry_run=False,
            roles_path=args.roles_path,
        )
    elif args.dry_run:
        result = run_ablation(
            args.inputs, args.out_dir, configs,
            limit=args.limit, ids=args.ids,
            max_provider_calls=args.max_provider_calls,
            max_cost_usd=args.max_cost_usd,
            resume=args.resume, dry_run=True,
            roles_path=args.roles_path,
        )
    else:
        result = run_preflight(
            args.inputs, configs,
            limit=args.limit, ids=args.ids,
            max_provider_calls=args.max_provider_calls,
            max_cost_usd=args.max_cost_usd,
            roles_path=args.roles_path,
        )
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
