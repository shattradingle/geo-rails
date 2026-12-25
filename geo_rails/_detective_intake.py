"""Deterministic Turn-0 auto-intake: spend $0 on parallel non-LLM rails.

Every worker returns a small typed-enough dict and degrades to ``ok: False`` on
domain/IO failure, so missing weights or an offline host never kill a run.
"""

from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import (
    _country_geo,
    _localizability,
    _reverse_serpapi,
    _turn0_routing,
    cues_auto,
    geoclip,
    meta,
    ocr_anchor,
    plonk,
    reference_index,
)
from ._detective_deadline import await_future, current_deadline, expired, shutdown_pool
from ._detective_intake_consensus import (
    register_consensus_priors,
    register_geoclip_points,
)
from ._detective_media import MediaInfo
from ._detective_tools_base import ToolContext
from ._match_mask import extract_pure_crops, person_box_for, prepare_match_query
from ._ocr_clues import extract_clues
from .board import Board

logger = logging.getLogger(__name__)

INTAKE_ERRORS = (
    OSError, ValueError, RuntimeError, TimeoutError, LookupError, ImportError,
)
WORKERS = 5
OCR_TOP_LINES = 15
TOP_HOTSPOTS = 10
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


def _inside_person(box: list[Any], person_box: tuple[int, int, int, int] | None) -> bool:
    if person_box is None or len(box) != 4:
        return False
    bx1, by1, bx2, by2 = (float(v) for v in box)
    px1, py1, px2, py2 = person_box
    area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area <= 0.0:
        return False
    inter = max(0.0, min(bx2, px2) - max(bx1, px1)) * max(0.0, min(by2, py2) - max(by1, py1))
    return (inter / area) >= 0.60


def _ocr_worker(
    ctx: ToolContext, person_box: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    lines = ocr_anchor.ocr_image(ctx.query_image)
    rows = [
        {"text": line.text, "confidence": round(float(line.confidence), 4),
         "box": list(line.box)}
        for line in lines
    ]
    usable: list[dict[str, Any]] = []
    overlays: list[dict[str, Any]] = []
    ov_boxes: list[list[Any]] = []
    ignored = 0
    for row in rows:
        text = str(row["text"])
        if (float(row["confidence"]) < MIN_OCR_CONF
                or sum(ch.isalnum() for ch in text) < MIN_ALNUM_CHARS):
            ignored += 1
            continue
        # Quarantine lyrics, player chrome, and apparel/cap text on a foreground person.
        has_clues = bool(extract_clues([text]).clues)
        if _is_overlay_line(text) and not has_clues:
            overlays.append(row)
            ov_boxes.append(row["box"])
            continue
        if _inside_person(row["box"], person_box) and not has_clues:
            overlays.append(row)
            continue
        usable.append(row)
    if ov_boxes:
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
    # Texture floods and lorry liveries must not vote as place text, so they leave
    # ``lines`` here; a pure noise flood then reports empty and the no-text gate fires.
    kept, movable, dropped = _turn0_routing.filter_turn0_ocr_rows(usable)
    return {"ok": True, "lines": kept[:OCR_TOP_LINES],
            "overlay_lines": overlays[:OCR_TOP_LINES],
            "movable_lines": [str(row["text"]) for row in movable][:OCR_TOP_LINES],
            "count": len(kept), "ignored_count": ignored + dropped,
            "empty": not kept}


def _cues_worker(ctx: ToolContext) -> dict[str, Any]:
    result = cues_auto.extract_visual_cues(ctx.query_image)
    return {
        "ok": True,
        "hard_cues": [f"{c.trait}:{c.value}" for c in result.hard_cues],
        "soft_cues": [f"{c.trait}:{c.value}" for c in result.soft_cues],
        "recommended_meta_args": dict(result.recommended_meta_args),
        # Scene/typology riders decide Turn-0 routing; offline cue fakes omit them.
        "scene_context": dict(getattr(result, "scene_context", {}) or {}),
        "typology": [dict(row) for row in getattr(result, "typology", ()) or ()],
    }


def _hotspot_rows(result: Any) -> list[dict[str, Any]]:
    return [
        {"lat": float(spot.lat), "lon": float(spot.lon),
         "probability": round(float(spot.probability), 6),
         "count": int(spot.count)}
        for spot in result.hotspots[:TOP_HOTSPOTS]
    ]


def _plonk_worker(ctx: ToolContext) -> dict[str, Any]:
    result = plonk.predict_plonk(
        ctx.query_image, num_samples=64, top_k=TOP_HOTSPOTS,
        timeout=max(ctx.timeout, RAIL_TIMEOUT_S),
    )
    rows = _hotspot_rows(result)
    return {"ok": True, "hotspots": rows}


def _geoclip_worker(ctx: ToolContext) -> dict[str, Any]:
    result = geoclip.predict_geoclip(
        ctx.query_image, top_k=TOP_HOTSPOTS,
        timeout=max(ctx.timeout, RAIL_TIMEOUT_S),
    )
    points = [p.to_dict() for p in getattr(result, "predictions", ())[:TOP_HOTSPOTS]]
    return {"ok": True, "hotspots": _hotspot_rows(result), "predictions": points}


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
    count = int(ocr.get("count") or 0)
    if bool(ocr.get("empty")) or count <= AUTO_REVERSE_MAX_OCR_LINES:
        return True
    lines = [row for row in (ocr.get("lines") or ()) if isinstance(row, dict)]
    if count <= 2 and lines:
        texts = [str(row.get("text") or "").strip() for row in lines]
        if all(len(t) <= 12 for t in texts) and not extract_clues(texts).clues:
            return True
    return False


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


def _crop_covers_enough(crop: Path, source: Path, min_share: float = 0.20) -> bool:
    from PIL import Image

    with Image.open(crop) as c_im, Image.open(source) as s_im:
        c_area = c_im.width * c_im.height
        s_area = max(1, s_im.width * s_im.height)
    return (c_area / float(s_area)) >= min_share


def _await_rail(name: str, fut: Any, deadline: float | None) -> tuple[bool, dict[str, Any]]:
    done, val = await_future(fut, deadline)
    if not done:
        return True, {"ok": False, "error": f"TimeoutError: {name} exceeded Turn-0 deadline"}
    return False, val


def _retrieve_worker(ctx: ToolContext, plonk_future: Any, deadline: float) -> dict:
    """Only hybrid retrieval depends on PLONK. Other intake jobs can run concurrently."""
    spots = None
    if os.getenv("GEO_RAILS_REFERENCE_HYBRID") == "1":
        _, result = _await_rail("plonk", plonk_future, deadline)
        if result.get("ok"):
            spots = result.get("hotspots") or None
    if expired(deadline):
        raise TimeoutError("retrieval exceeded Turn-0 deadline")
    return reference_index.retrieve(ctx, plonk_hotspots=spots, allow_visual_fallback=True)


def _run_intake_pool(
    ctx: ToolContext, prior_ctx: ToolContext, person_box: tuple[int, int, int, int] | None,
    jobs: dict[str, Any], order: tuple[str, ...], *,
    allow_rev: bool, use_retrieval: bool, eff_deadline: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    reverse_result: dict[str, Any] = (
        {"ok": False, "skipped": True}
        if allow_rev
        else {"ok": False, "skipped": True, "reason": "disabled_by_config"}
    )
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    timed_out = False
    try:
        futures: dict[str, Any] = {
            "ocr": pool.submit(_guard, "ocr", lambda c: _ocr_worker(c, person_box), ctx),
            **{name: pool.submit(_guard, name, jobs[name], prior_ctx) for name in jobs},
        }
        if use_retrieval:
            futures["retrieval"] = pool.submit(
                _guard, "retrieval", lambda c: _retrieve_worker(c, futures["plonk"], eff_deadline), ctx,
            )
            order = (*order, "retrieval")
        hit, ocr = _await_rail("ocr", futures["ocr"], eff_deadline)
        timed_out |= hit
        rev_future = (
            pool.submit(_guard, "reverse", _reverse_worker, prior_ctx)
            if (allow_rev and _should_auto_reverse(ocr) and not expired(eff_deadline)) else None
        )
        results: dict[str, Any] = {"ocr": ocr}
        for name in order:
            if name != "ocr":
                hit, results[name] = _await_rail(name, futures[name], eff_deadline)
                timed_out |= hit
        if rev_future is not None:
            hit, reverse_result = _await_rail("reverse", rev_future, min(eff_deadline, time.monotonic() + REVERSE_TIMEOUT_S))
            timed_out |= hit
    finally:
        shutdown_pool(pool, timed_out)
    return results, reverse_result


def run_turn0_intake(
    media: MediaInfo, board: Board, ctx: ToolContext, *,
    auto_reverse: bool = True, deadline: float | None = None,
) -> dict[str, Any]:
    """Run masking + pure-bg extraction first, then OCR, cues, priors, meta, and conditional Lens."""
    logger.debug("turn0 intake for %s with %d board candidates",
                 media.query_image, len(board.candidates))
    masked = _guard("mask", _mask_worker, ctx)
    masked_path = masked.get("path") if masked.get("ok") else None
    pure_crops: list[Path] = []
    person_box: tuple[int, int, int, int] | None = None
    if isinstance(masked_path, str):
        try:
            pure_crops = extract_pure_crops(ctx.query_image, ctx.out_dir, auto_mask=True)
            person_box = person_box_for(ctx.query_image)
        except INTAKE_ERRORS as exc:
            logger.debug("turn0 pure crop skipped: %s", exc)
    # Only swap full query for pure_bg when a real foreground person covers the scene
    # (never let caption strips alone chop away half of a street photo like u06).
    use_pure = bool(pure_crops and person_box is not None and _crop_covers_enough(pure_crops[0], ctx.query_image))
    prior_ctx = replace(ctx, query_image=pure_crops[0]) if use_pure else ctx
    use_retrieval = bool(
        os.getenv("GEO_RAILS_REFERENCE_INDEX")
        and (ctx.allowed_tools is None or "match" in ctx.allowed_tools)
    )
    jobs = {
        "cues": _cues_worker,
        "plonk": _plonk_worker,
        "geoclip": _geoclip_worker,
        "meta": _meta_worker,
    }
    order = ("ocr", *jobs)
    allow_rev = bool(auto_reverse and ctx.auto_reverse)
    intake_deadline = time.monotonic() + max(ctx.timeout, RAIL_TIMEOUT_S)
    query_deadline = deadline if deadline is not None else current_deadline()
    eff_deadline = (
        min(intake_deadline, query_deadline)
        if query_deadline is not None
        else intake_deadline
    )
    results, reverse_result = _run_intake_pool(
        ctx, prior_ctx, person_box, jobs, order,
        allow_rev=allow_rev, use_retrieval=use_retrieval, eff_deadline=eff_deadline,
    )
    ocr = results["ocr"]
    register_consensus_priors(
        board, results["plonk"], results["geoclip"],
        meta_res=results["meta"], cues_res=results["cues"],
    )
    meta_c = (results["meta"].get("countries") or ()) if isinstance(results["meta"], dict) else ()
    pref_names = [
        str(r["label"]) for r in meta_c[:2]
        if isinstance(r, dict) and float(r.get("score") or 0.0) >= 0.35 and r.get("label")
    ]
    elim_names = (
        (results["cues"].get("recommended_meta_args") or {}).get("eliminated", ())
        if isinstance(results["cues"], dict) else ()
    )
    ocr_empty = bool(ocr.get("empty", True)) if ocr.get("ok") else False
    routing = _turn0_routing.build_turn0_routing(results["cues"], ocr_empty=ocr_empty)
    report = {
        "ocr": ocr,
        "ocr_empty": ocr_empty,
        "cues": results["cues"],
        "plonk": results["plonk"],
        "geoclip": results["geoclip"],
        "meta": results["meta"],
        "reverse": reverse_result,
        "masked_query": masked_path,
        "mask": masked,
        "prior_on_query": not use_pure,
        "preferred_countries": sorted(_country_geo.iso2_set(pref_names)),
        "eliminated_countries": sorted(_country_geo.iso2_set(list(elim_names))),
        "routing": routing,
    }
    if "retrieval" in results:
        reference_index.register(ctx, results["retrieval"])
        report["retrieval"] = results["retrieval"]
    register_geoclip_points(board, results["geoclip"])
    report["localizability"] = _localizability.assess_localizability(report)
    return report
