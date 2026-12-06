"""Deterministic Turn-0 auto-intake: spend $0 on parallel non-LLM rails.

Every worker returns a small typed-enough dict and degrades to ``ok: False`` on
domain/IO failure, so missing weights or an offline host never kill a run.
"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from . import _reverse_serpapi, cues_auto, geoclip, meta, ocr_anchor, plonk
from ._detective_media import MediaInfo
from ._detective_tools_base import ToolContext, next_id, upsert_candidate
from ._match_mask import prepare_match_query
from ._ocr_clues import extract_clues
from .board import Board

logger = logging.getLogger(__name__)

INTAKE_ERRORS = (
    OSError, ValueError, RuntimeError, TimeoutError, LookupError, ImportError,
)
WORKERS = 5
OCR_TOP_LINES = 15
TOP_HOTSPOTS = 5
RAIL_TIMEOUT_S = 45.0
REVERSE_TIMEOUT_S = 20.0
AUTO_REVERSE_MAX_OCR_LINES = 1
MIN_OCR_CONF = 0.40
MIN_ALNUM_CHARS = 2
_REPEATED_WORD = re.compile(r"\b(\w{2,})\b(?:[\s,.;:!?-]+\1\b){2,}",
                            re.IGNORECASE)
_WRAPPED_SUBTITLE = re.compile(r"^\([^()]{3,60}\)$")
_MUSIC_CHROME = re.compile(
    r"^(original sound|add a comment|add yours|now playing|for you)\b",
    re.IGNORECASE)
_WATERMARK = re.compile(
    r"^(?:[@©c]?\s*20\d{2}\s*(?:[g6]?[o0]{2}gle|street\s*view|map\s*data)"
    r"|(?:google|street\s*view|map\s*data)\b)",
    re.IGNORECASE)


def _is_overlay_line(text: str) -> bool:
    """Detect lyric runs, watermarks, and player chrome without location signal."""
    clean = " ".join(text.split())
    return bool(
        _REPEATED_WORD.search(clean)
        or _WRAPPED_SUBTITLE.match(clean)
        or _MUSIC_CHROME.match(clean)
        or _WATERMARK.match(clean)
    )


def _near_overlay(box: list[Any], overlay_boxes: list[list[Any]]) -> bool:
    if len(box) != 4:
        return False
    x1, y1, x2, y2 = (float(v) for v in box)
    for other in overlay_boxes:
        if len(other) != 4:
            continue
        ox1, oy1, ox2, oy2 = (float(v) for v in other)
        x_gap = max(ox1 - x2, x1 - ox2, 0.0)
        y_gap = max(oy1 - y2, y1 - oy2, 0.0)
        if x_gap <= 80.0 and y_gap <= 150.0:
            return True
    return False


def _ocr_worker(ctx: ToolContext) -> dict[str, Any]:
    lines = ocr_anchor.ocr_image(ctx.query_image)
    rows = [
        {"text": line.text, "confidence": round(float(line.confidence), 4),
         "box": list(line.box)}
        for line in lines
    ]
    usable: list[dict[str, Any]] = []
    overlays: list[dict[str, Any]] = []
    ignored = 0
    for row in rows:
        text = str(row["text"])
        if (float(row["confidence"]) < MIN_OCR_CONF
                or sum(ch.isalnum() for ch in text) < MIN_ALNUM_CHARS):
            ignored += 1
            continue
        # A lyric overlay is not physical text; keep it separate from the
        # no-text gate so street/shop signs still count as usable OCR.
        if _is_overlay_line(text) and not extract_clues([text]).clues:
            overlays.append(row)
            continue
        usable.append(row)
    if overlays:
        ov_boxes = [row["box"] for row in overlays]
        kept: list[dict[str, Any]] = []
        for row in usable:
            text = str(row["text"])
            if _near_overlay(row["box"], ov_boxes) and not extract_clues([text]).clues:
                overlays.append(row)
            else:
                kept.append(row)
        usable = kept
    usable.sort(key=lambda row: row["confidence"], reverse=True)
    overlays.sort(key=lambda row: row["confidence"], reverse=True)
    return {"ok": True, "lines": usable[:OCR_TOP_LINES],
            "overlay_lines": overlays[:OCR_TOP_LINES],
            "count": len(usable), "ignored_count": ignored,
            "empty": not usable}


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
    from . import geo_math

    ids: list[str] = []
    chosen: list[tuple[float, float]] = []
    # RLock: allocate and insert under one lock so PLONK and GeoCLIP cannot
    # both pick p01 before either writes it.
    with board.lock:
        for row in rows:
            lat, lon = float(row["lat"]), float(row["lon"])
            if any(geo_math.distance_m(lat, lon, a, b) < 25_000.0 for a, b in chosen):
                continue
            label = f"{source} hotspot {lat:.4f},{lon:.4f}"
            ids.append(upsert_candidate(
                board, label, lat, lon, f"turn0 {source} prior",
                next_id(board, "p")))
            chosen.append((lat, lon))
            if len(chosen) >= 3:
                break
    return ids


def _plonk_worker(ctx: ToolContext) -> dict[str, Any]:
    result = plonk.predict_plonk(
        ctx.query_image, num_samples=64, top_k=TOP_HOTSPOTS,
        timeout=max(ctx.timeout, RAIL_TIMEOUT_S),
    )
    rows = _hotspot_rows(result)
    return {"ok": True, "hotspots": rows,
            "registered": _register(ctx.board, rows, "plonk")}


def _geoclip_worker(ctx: ToolContext) -> dict[str, Any]:
    result = geoclip.predict_geoclip(
        ctx.query_image, top_k=TOP_HOTSPOTS,
        timeout=max(ctx.timeout, RAIL_TIMEOUT_S),
    )
    rows = _hotspot_rows(result)
    return {"ok": True, "hotspots": rows,
            "registered": _register(ctx.board, rows, "geoclip")}


def _mask_worker(ctx: ToolContext) -> dict[str, Any]:
    path = prepare_match_query(ctx.query_image, ctx.out_dir, auto_mask=True)
    distinct = path.resolve() != ctx.query_image.resolve()
    return {"ok": True, "path": str(path) if distinct else None}


def _meta_worker(ctx: ToolContext) -> dict[str, Any]:
    result = meta.hierarchical_predict(
        ctx.query_image,
        observed_cues=(),
        top=5,
        timeout=max(ctx.timeout, RAIL_TIMEOUT_S),
    )
    return {
        "ok": result.status == "ok",
        "countries": [
            {"label": s.label, "score": round(float(s.score), 4)}
            for s in result.country_scores[:4]
        ],
        "cities": [
            {"label": c.label, "score": round(float(c.score), 4)}
            for c in result.city_scores[:5]
        ],
    }


def _should_auto_reverse(ocr: dict[str, Any]) -> bool:
    if os.environ.get("GEO_AUTO_REVERSE", "1").strip() == "0":
        return False
    if not _reverse_serpapi.load_api_key():
        return False
    if not ocr.get("ok"):
        return True
    return bool(ocr.get("empty")) or int(ocr.get("count") or 0) <= AUTO_REVERSE_MAX_OCR_LINES


def _reverse_worker(ctx: ToolContext) -> dict[str, Any]:
    result = _reverse_serpapi.serpapi_lens_reverse(
        ctx.query_image, timeout=min(max(ctx.timeout, 15.0), REVERSE_TIMEOUT_S),
    )
    if result is None:
        return {"ok": False, "skipped": True, "reason": "no_api_key"}
    hits = [
        {"title": h.title, "url": h.url, "snippet": h.snippet}
        for h in result.hits[:6]
    ]
    out = {
        "ok": result.status == "ok",
        "engine": result.engine,
        "status": result.status,
        "tags": list(result.tags[:5]),
        "hits": hits,
        "detail": result.detail,
    }
    ctx.reverse_cache[str(ctx.query_image.resolve())] = {
        "ok": out["ok"],
        "results": hits,
        "tags": out["tags"],
        "engines": [{"engine": result.engine, "status": result.status,
                     "count": len(hits), "detail": result.detail}],
    }
    return out


def _guard(name: str, fn: Any, ctx: ToolContext) -> dict[str, Any]:
    try:
        return fn(ctx)
    except INTAKE_ERRORS as exc:
        logger.warning("turn0 intake %s failed: %s: %s", name,
                       type(exc).__name__, exc)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_turn0_intake(media: MediaInfo, board: Board, ctx: ToolContext) -> dict[str, Any]:
    """Run OCR, cues, PLONK, GeoCLIP, StreetCLIP meta, masking, and conditional Lens."""
    logger.debug("turn0 intake for %s with %d board candidates",
                 media.query_image, len(board.candidates))
    jobs = {
        "ocr": _ocr_worker,
        "cues": _cues_worker,
        "plonk": _plonk_worker,
        "geoclip": _geoclip_worker,
        "meta": _meta_worker,
        "mask": _mask_worker,
    }
    order = ("ocr", "cues", "plonk", "geoclip", "meta", "mask")
    reverse_result: dict[str, Any] = {"ok": False, "skipped": True}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {name: pool.submit(_guard, name, jobs[name], ctx)
                   for name in order}
        ocr = futures["ocr"].result()
        rev_future = (
            pool.submit(_guard, "reverse", _reverse_worker, ctx)
            if _should_auto_reverse(ocr) else None
        )
        results = {name: (ocr if name == "ocr" else futures[name].result())
                   for name in order}
        if rev_future is not None:
            reverse_result = rev_future.result()
    masked = results["mask"]
    ocr_empty = bool(ocr.get("empty", True)) if ocr.get("ok") else False
    return {
        "ocr": ocr,
        "ocr_empty": ocr_empty,
        "cues": results["cues"],
        "plonk": results["plonk"],
        "geoclip": results["geoclip"],
        "meta": results["meta"],
        "reverse": reverse_result,
        "masked_query": masked.get("path") if masked.get("ok") else None,
        "mask": masked,
    }
