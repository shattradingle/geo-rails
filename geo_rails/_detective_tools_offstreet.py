"""Detective tool handlers for off-street imagery, planning PDFs, structural narrowing, and obliques."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from . import oblique_venue, offstreet, planning_photos, structural_narrow
from ._detective_tools_base import (
    ToolContext,
    ToolResult,
    _integer,
    _number,
    _str_list,
    fill_candidate_coords,
    upsert_candidate,
)
from ._offstreet_safe import safe_float
from ._sheets import contact_sheet
from ._street_render import next_seq, stage_views

ACTIONS = frozenset({"offstreet", "planning_photos", "structural_narrow", "oblique_aerial"})
_MATCH_HINT = "Call match with this candidate_id (or crop the facade as query_image) to verify geometrically."
_CTX_LOCK = threading.Lock()


def _opt_str(raw: dict[str, Any], key: str) -> str:
    val = raw.get(key)
    if val is None:
        return ""
    if not isinstance(val, str):
        raise TypeError(f"{key} must be text")
    return val.strip()


def _opt_str_list(raw: dict[str, Any], key: str) -> tuple[str, ...]:
    val = raw.get(key)
    if val is None:
        return ()
    return tuple(_str_list(raw, key))


def _unique_sheet_path(out_dir: Path, prefix: str) -> Path:
    with _CTX_LOCK:
        out_dir.mkdir(parents=True, exist_ok=True)
        seq = next_seq(out_dir, prefix)
        candidate = out_dir / f"{prefix}{seq:02d}_sheet.png"
        while candidate.exists():
            seq += 1
            candidate = out_dir / f"{prefix}{seq:02d}_sheet.png"
        candidate.touch(exist_ok=False)
        return candidate


def _register_views(
    ctx: ToolContext, views: list[dict[str, Any]], cid: str, label: str,
    lat: float, lon: float, evidence_kind: str, sheet_prefix: str,
) -> tuple[str, list[Path], Path | None]:
    usable: list[Path] = []
    coords_updates: dict[str, tuple[float, float]] = {}
    for v in views:
        raw_path = v.get("path")
        if v.get("status") == "ok" and isinstance(raw_path, str) and Path(raw_path).is_file():
            p = Path(raw_path)
            usable.append(p)
            vlat, vlon = safe_float(v.get("lat")), safe_float(v.get("lon"))
            if vlat is not None and vlon is not None and -90 <= vlat <= 90 and -180 <= vlon <= 180:
                coords_updates[str(p.resolve())] = (vlat, vlon)
    if not usable:
        return cid, [], None
    sheet_path = _unique_sheet_path(ctx.out_dir, sheet_prefix)
    artifact = contact_sheet(usable[:12], sheet_path)
    with _CTX_LOCK:
        ctx.view_coords.update(coords_updates)
        cid = cid or upsert_candidate(ctx.board, label, lat, lon, f"{evidence_kind} fetched")
        existing = list(ctx.candidate_views.get(cid) or ())
        for p in usable:
            sp = str(p)
            if sp not in existing:
                existing.append(sp)
        ctx.candidate_views[cid] = existing
        if cid in ctx.board.candidates:
            ctx.board.record_evidence(cid, evidence_kind, float(len(usable)), str(artifact), f"{len(usable)} views")
    return cid, usable, artifact


def run_offstreet(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    raw = fill_candidate_coords(raw, ctx)
    lat = _number(raw, "lat", lo=-90.0, hi=90.0)
    lon = _number(raw, "lon", lo=-180.0, hi=180.0)
    radius_m = _number(raw, "radius_m", lo=10.0, hi=2000.0, default=200.0)
    pitch = _number(raw, "pitch", lo=-45.0, hi=45.0, default=-12.0)
    fov = _number(raw, "fov", lo=20.0, hi=120.0, default=80.0)
    max_per = _integer(raw, "max_per_source", lo=1, hi=12, default=4)
    cid = _opt_str(raw, "candidate_id")
    keywords = _opt_str_list(raw, "keywords")
    sources = _opt_str_list(raw, "sources") or ("lookaround", "geograph", "commons", "wikidata")
    out_dir = ctx.out_dir / "offstreet"
    seq = next_seq(out_dir, "os")
    errors: dict[str, str] = {}

    def _fetch(stage: Path) -> list[dict[str, Any]]:
        core_sources = tuple(s for s in sources if s != "wikidata")
        got: list[dict[str, Any]] = []
        if core_sources:
            res = offstreet.fetch_offstreet_views(
                lat, lon, stage, sources=core_sources, radius_m=radius_m,
                max_per_source=max_per, pitch=pitch, fov=fov, keywords=keywords,
            )
            got.extend(res["views"])
            errors.update(res["errors"])
        if "wikidata" in sources:
            try:
                got.extend(oblique_venue.fetch_wikidata_geo_photos(
                    lat, lon, stage, radius_m=radius_m, max_views=max_per, keywords=keywords,
                ))
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
                errors["wikidata"] = f"{type(exc).__name__}: {exc}"
        return got

    views = stage_views(out_dir, f"_os{seq:02d}", f"os{seq:02d}_", _fetch)
    cid, usable, artifact = _register_views(
        ctx, views, cid, f"offstreet {lat:.5f},{lon:.5f}", lat, lon, "offstreet_views", "offstreet_",
    )
    slim = [
        {k: v[k] for k in ("source", "path", "lat", "lon", "heading", "distance_m", "title", "coverage_type") if k in v}
        for v in views[:12]
    ]
    payload: dict[str, Any] = {
        "candidate_id": cid, "count": len(usable), "views": slim,
        "view_paths": [str(p) for p in usable[:12]], "errors": errors,
    }
    if usable:
        payload["next_hint"] = _MATCH_HINT
    return ToolResult("offstreet", bool(usable), payload, (str(artifact),) if artifact else ())


def run_planning_photos(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    lat = _number(raw, "lat", lo=-90.0, hi=90.0)
    lon = _number(raw, "lon", lo=-180.0, hi=180.0)
    radius_m = _number(raw, "radius_m", lo=20.0, hi=1500.0, default=250.0)
    max_apps = _integer(raw, "max_apps", lo=1, hi=15, default=6)
    max_photos = _integer(raw, "max_photos", lo=1, hi=16, default=8)
    cid = _opt_str(raw, "candidate_id")
    keywords = _opt_str_list(raw, "keywords") or ("rear", "courtyard", "elevation", "listed")
    out_dir = ctx.out_dir / "planning"
    seq = next_seq(out_dir, "pl")
    meta: dict[str, Any] = {"applications_checked": 0, "errors": {}}

    def _fetch(stage: Path) -> list[dict[str, Any]]:
        res = planning_photos.fetch_planning_photos(
            lat, lon, stage, radius_m=radius_m, max_apps=max_apps,
            max_photos=max_photos, keywords=keywords,
        )
        meta["applications_checked"] = res["applications_checked"]
        meta["errors"] = res["errors"]
        return list(res["views"])

    views = stage_views(out_dir, f"_pl{seq:02d}", f"pl{seq:02d}_", _fetch)
    cid, usable, artifact = _register_views(
        ctx, views, cid, f"planning {lat:.5f},{lon:.5f}", lat, lon, "planning_photos", "planning_",
    )
    slim = [
        {k: v[k] for k in ("address", "app_uid", "doc_title", "lat", "lon", "distance_m", "path") if k in v}
        for v in views[:12]
    ]
    payload: dict[str, Any] = {
        "candidate_id": cid, "count": len(usable),
        "applications_checked": meta["applications_checked"],
        "views": slim, "view_paths": [str(p) for p in usable[:12]], "errors": meta["errors"],
    }
    if usable:
        payload["next_hint"] = _MATCH_HINT
    return ToolResult("planning_photos", bool(usable), payload, (str(artifact),) if artifact else ())


def run_structural_narrow(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    lat = _number(raw, "lat", lo=-90.0, hi=90.0)
    lon = _number(raw, "lon", lo=-180.0, hi=180.0)
    radius_m = _number(raw, "radius_m", lo=20.0, hi=2000.0, default=350.0)
    keywords = _opt_str_list(raw, "keywords")
    grades = _opt_str_list(raw, "grades")
    asset_ref = _opt_str(raw, "asset_ref") or None
    material = _opt_str(raw, "material") or None
    min_lv = _number(raw, "min_levels", lo=1.0, hi=80.0) if raw.get("min_levels") is not None else None
    max_lv = _number(raw, "max_levels", lo=1.0, hi=80.0) if raw.get("max_levels") is not None else None
    if min_lv is not None and max_lv is not None and min_lv > max_lv:
        raise ValueError(f"min_levels ({min_lv}) cannot exceed max_levels ({max_lv})")
    levels = (min_lv, max_lv) if (min_lv is not None or max_lv is not None) else None
    pin_top = _integer(raw, "pin_top", lo=0, hi=5, default=0)
    res = structural_narrow.narrow_structural(
        lat, lon, radius_m=radius_m, keywords=keywords, grades=grades,
        asset_ref=asset_ref, levels=levels, material=material,
    )
    pinned: list[str] = []
    for cand in res["candidates"][:pin_top]:
        cid = upsert_candidate(
            ctx.board, str(cand["label"]), float(cand["lat"]), float(cand["lon"]),
            f"structural_narrow ({cand['source']}): {', '.join(cand.get('reasons') or ())}",
        )
        pinned.append(cid)
    payload = {
        "count": res["count"], "candidates": res["candidates"][:12],
        "pinned_ids": pinned, "errors": res["errors"],
    }
    return ToolResult("structural_narrow", bool(res["count"]), payload)


def run_oblique_aerial(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    lat = _number(raw, "lat", lo=-90.0, hi=90.0)
    lon = _number(raw, "lon", lo=-180.0, hi=180.0)
    zoom = _integer(raw, "zoom", lo=17, hi=20, default=19)
    out_dir = ctx.out_dir / "oblique"
    seq = next_seq(out_dir, "ob")
    meta: dict[str, Any] = {"mode": "", "earth_3d_url": ""}

    def _fetch(stage: Path) -> list[dict[str, Any]]:
        res = oblique_venue.fetch_oblique_aerial(lat, lon, stage, zoom=zoom)
        meta["mode"] = res["mode"]
        meta["earth_3d_url"] = res["earth_3d_url"]
        return list(res["views"])

    views = stage_views(out_dir, f"_ob{seq:02d}", f"ob{seq:02d}_", _fetch)
    usable = [Path(v["path"]) for v in views if Path(v["path"]).is_file()]
    artifact: Path | None = None
    if usable:
        artifact = contact_sheet(usable[:4], _unique_sheet_path(ctx.out_dir, "oblique_"))
    payload = {
        "mode": meta["mode"], "count": len(usable),
        "earth_3d_url": meta["earth_3d_url"], "view_paths": [str(p) for p in usable],
    }
    return ToolResult("oblique_aerial", bool(usable), payload, (str(artifact),) if artifact else ())


def run(action: str, raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if action == "offstreet":
        return run_offstreet(raw, ctx)
    if action == "planning_photos":
        return run_planning_photos(raw, ctx)
    if action == "structural_narrow":
        return run_structural_narrow(raw, ctx)
    if action == "oblique_aerial":
        return run_oblique_aerial(raw, ctx)
    return ToolResult(action, False, {}, error=f"unknown offstreet action: {action!r}")
