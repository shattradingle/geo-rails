"""Deterministic Turn-0 auto-intake: spend $0 on parallel non-LLM rails.

Every worker returns a small typed-enough dict and degrades to ``ok: False`` on
domain/IO failure, so missing weights or an offline host never kill a run.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import cues_auto, geoclip, ocr_anchor, plonk
from ._detective_media import MediaInfo
from ._detective_tools_base import ToolContext, next_id, upsert_candidate
from ._match_mask import prepare_match_query
from .board import Board

logger = logging.getLogger(__name__)

INTAKE_ERRORS = (
    OSError, ValueError, RuntimeError, TimeoutError, LookupError, ImportError,
)
WORKERS = 4
OCR_TOP_LINES = 15
TOP_HOTSPOTS = 5
RAIL_TIMEOUT_S = 15.0


def _ocr_worker(ctx: ToolContext) -> dict[str, Any]:
    lines = ocr_anchor.ocr_image(ctx.query_image)
    rows = [
        {"text": line.text, "confidence": round(float(line.confidence), 4),
         "box": list(line.box)}
        for line in lines
    ]
    rows.sort(key=lambda row: row["confidence"], reverse=True)
    return {"ok": True, "lines": rows[:OCR_TOP_LINES],
            "count": len(rows), "empty": not rows}


def _cues_worker(ctx: ToolContext) -> dict[str, Any]:
    result = cues_auto.extract_visual_cues(ctx.query_image)
    return {
        "ok": True,
        "hard_cues": [f"{c.trait}:{c.value}" for c in result.hard_cues],
        "soft_cues": [f"{c.trait}:{c.value}" for c in result.soft_cues],
        "recommended_meta_args": dict(result.recommended_meta_args),
    }


def _hotspot_rows(result: Any) -> list[dict[str, Any]]:
    return [
        {"lat": float(spot.lat), "lon": float(spot.lon),
         "probability": round(float(spot.probability), 6),
         "count": int(spot.count)}
        for spot in result.hotspots[:TOP_HOTSPOTS]
    ]


def _register(board: Board, rows: list[dict[str, Any]], source: str) -> list[str]:
    ids: list[str] = []
    # RLock: allocate and insert under one lock so PLONK and GeoCLIP cannot
    # both pick p01 before either writes it.
    with board.lock:
        for row in rows:
            label = f"{source} hotspot {row['lat']:.4f},{row['lon']:.4f}"
            ids.append(upsert_candidate(
                board, label, row["lat"], row["lon"], f"turn0 {source} prior",
                next_id(board, "p")))
    return ids


def _plonk_worker(ctx: ToolContext) -> dict[str, Any]:
    result = plonk.predict_plonk(
        ctx.query_image, num_samples=64, top_k=TOP_HOTSPOTS,
        timeout=min(ctx.timeout, RAIL_TIMEOUT_S),
    )
    rows = _hotspot_rows(result)
    return {"ok": True, "hotspots": rows,
            "registered": _register(ctx.board, rows, "plonk")}


def _geoclip_worker(ctx: ToolContext) -> dict[str, Any]:
    result = geoclip.predict_geoclip(
        ctx.query_image, top_k=TOP_HOTSPOTS,
        timeout=min(ctx.timeout, RAIL_TIMEOUT_S),
    )
    rows = _hotspot_rows(result)
    return {"ok": True, "hotspots": rows,
            "registered": _register(ctx.board, rows, "geoclip")}


def _mask_worker(ctx: ToolContext) -> dict[str, Any]:
    path = prepare_match_query(ctx.query_image, ctx.out_dir, auto_mask=True)
    distinct = path.resolve() != ctx.query_image.resolve()
    return {"ok": True, "path": str(path) if distinct else None}


def _guard(name: str, fn: Any, ctx: ToolContext) -> dict[str, Any]:
    try:
        return fn(ctx)
    except INTAKE_ERRORS as exc:
        logger.warning("turn0 intake %s failed: %s: %s", name,
                       type(exc).__name__, exc)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_turn0_intake(media: MediaInfo, board: Board, ctx: ToolContext) -> dict[str, Any]:
    """Run OCR, cue tagging, PLONK, GeoCLIP and person masking in parallel."""
    logger.debug("turn0 intake for %s with %d board candidates",
                 media.query_image, len(board.candidates))
    jobs = {
        "ocr": _ocr_worker,
        "cues": _cues_worker,
        "plonk": _plonk_worker,
        "geoclip": _geoclip_worker,
        "mask": _mask_worker,
    }
    # Submit the four model rails first so max_workers=4 starts them together;
    # masking is cheap and must never delay the priors.
    order = ("ocr", "cues", "plonk", "geoclip", "mask")
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {name: pool.submit(_guard, name, jobs[name], ctx)
                   for name in order}
        results = {name: futures[name].result() for name in order}
    ocr = results["ocr"]
    masked = results["mask"]
    ocr_empty = bool(ocr.get("empty", True)) if ocr.get("ok") else False
    return {
        "ocr": ocr,
        "ocr_empty": ocr_empty,
        "cues": results["cues"],
        "plonk": results["plonk"],
        "geoclip": results["geoclip"],
        "masked_query": masked.get("path") if masked.get("ok") else None,
        "mask": masked,
    }
