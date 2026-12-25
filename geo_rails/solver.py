"""Legacy v2 fixed-stage solver (superseded by ``geo_rails.detective.investigate``).

Retained for backward-compatible ``geo-rails solve`` CLI and direct imports:
intake -> global priors -> filters -> sweep -> board. Every optional stage is
isolated so a missing model, offline tile server, or bad hand-off becomes a
warning on the result instead of losing the whole case.
"""
# ruff: noqa: I001
from __future__ import annotations
import hashlib
import logging
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
import numpy as np
from . import (
    _match_mask, _turn0_routing, board, chronoloc, cluster, cues_auto, geoclip,
    match, meta, ocr_anchor, overpass, plonk, profile_audio, skyline, street_api,
    video,
)
from ._solver_intake import _intake
from ._solver_support import (
    _candidate_views, _warn, ocr_hints, prioritize_near_rows, reject_eliminated_and_far,
)
from .state import atomic_json, default_work_dir

# _intake lives in _solver_intake, but tests patch these handles via solver.*.
__all__ = ("solve_media", "street_api", "video", "profile_audio", "_match_mask")

logger = logging.getLogger(__name__)
DEFAULT_HEADINGS = (0, 90, 180, 270)
MAX_SWEEP = 6
SOLVE_ROOT = default_work_dir("solve")
_HASH_BYTES = 1 << 16
# Off-road frames have no street sweep to rank; surface the DEM/satellite rails
# instead of returning an abstain with no evidence at all.
OFFROAD_WILD_SHARE = 0.40
OFFROAD_ROAD_FLOOR = 0.05
OFFROAD_MAX_ROWS = 3
OFFROAD_TIMEOUT_S = 60.0
OFFROAD_SAT_ZOOM = 16
OFFROAD_SAT_SPAN_DEG = 0.005
OFFROAD_SAT_CELLS = 12
OFFROAD_SAT_PROMPTS = {
    "open_water": "an aerial view of a lake, reservoir or coastline with open water",
    "nature_trail": "an aerial view of a track, trail or path through wild terrain",
}
OFFROAD_SAT_DEFAULT = "an aerial view of the landscape matching the reference photo"


def default_out_dir(
    media: str | os.PathLike[str], root: Path | None = None
) -> Path:
    """Per-image run dir so two solves never share (and reload) one board.json.

    Keyed on a short digest of the file head, so re-running one image lands in
    the same dir (its board is reset) while a new image always gets its own.
    """
    path = Path(media)
    if not path.is_file():
        raise FileNotFoundError(f"media missing: {path}")
    with path.open("rb") as handle:
        digest = hashlib.sha1(handle.read(_HASH_BYTES)).hexdigest()[:8]
    return (root or SOLVE_ROOT) / f"{path.stem}_{digest}"
def _global_priors(images: Path | Sequence[Path], global_model: str, timeout: float,
                   warnings: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    paths = [images] if isinstance(images, Path) else list(images)
    raw, used = [], []
    for image in paths:
        for name, predictor in (("geoclip", geoclip.predict_geoclip),
                                ("plonk", plonk.predict_plonk)):
            if global_model not in (name, "both"):
                continue
            try:
                result = predictor(image, timeout=timeout)
                raw.extend(h.to_dict() for h in result.hotspots)
                used.append({"model": name, "backend": result.backend,
                             "seconds": result.latency_s, "image": image.name})
            except (OSError, RuntimeError, ValueError) as exc:
                _warn(warnings, name, exc)
    if not raw:
        return [], used
    points = np.array([[h["lat"], h["lon"]] for h in raw], dtype=np.float64)
    weights = np.array([max(1e-9, float(h["probability"])) for h in raw])
    try:
        fused = geoclip.cluster_hotspots(points, weights, radius_km=50.0, top_k=8)
        return [h.to_dict() for h in fused], used
    except (TypeError, ValueError) as exc:
        _warn(warnings, "hotspot_fusion", exc)
        return raw, used
def _cue_stage(image: Path, warnings: list[dict[str, str]]) -> dict[str, Any]:
    try:
        extraction = cues_auto.extract_visual_cues(image)
    except (OSError, RuntimeError, ValueError) as exc:
        _warn(warnings, "cues", exc)
        return {"hard": [], "soft": [], "eliminated": []}
    hard = [f"{cue.trait}:{cue.value}" for cue in extraction.hard_cues]
    eliminated: list[dict[str, Any]] = []
    try:
        filtered = meta.filter_regions(tuple(hard))
        eliminated = [{"country": item.country, "reasons": list(item.reasons)}
                      for item in filtered.eliminated]
    except (ValueError, TypeError) as exc:
        _warn(warnings, "meta_exclusions", exc)
    return {"hard": hard, "soft": [c.to_dict() for c in extraction.soft_cues],
            "eliminated": eliminated, "scene_context": dict(extraction.scene_context),
            "typology": [dict(row) for row in extraction.typology]}
def _parse_overpass_cues(cues: Any) -> list[tuple[str, str]]:
    tags: list[tuple[str, str]] = []
    for raw in cues or ():
        if isinstance(raw, (tuple, list)) and len(raw) == 2:
            tags.append((str(raw[0]), str(raw[1])))
            continue
        key, sep, value = str(raw).partition("=")
        if not sep or not key or not value:
            raise ValueError(f"overpass cue must be key=value: {raw!r}")
        tags.append((key, value))
    return tags
def _focal_point(near: Any, hotspots: list[dict[str, Any]]) -> tuple[float, float] | None:
    if near is not None:
        return float(near[0]), float(near[1])
    if hotspots:
        return float(hotspots[0]["lat"]), float(hotspots[0]["lon"])
    return None
def _overpass_pins(cues: Any, near: Any, hotspots: list[dict[str, Any]],
                   timeout: float, warnings: list[dict[str, str]]) -> list[dict[str, Any]]:
    if not cues:
        return []
    try:
        tags = _parse_overpass_cues(cues)
        focal = _focal_point(near, hotspots)
        if focal is None:
            _warn(warnings, "overpass", ValueError("need --near or a global hotspot"))
            return []
        lat, lon = focal
        found = overpass.fetch_candidates(
            (lat - 0.02, lon - 0.03, lat + 0.02, lon + 0.03), tags, 8, timeout=timeout)
    except (OSError, RuntimeError, ValueError) as exc:
        _warn(warnings, "overpass", exc)
        return []
    prob = 0.75 if near is not None else 0.35
    return [{"id": f"o{i:02d}", "label": c.label, "lat": c.lat, "lon": c.lon,
             "probability": prob} for i, c in enumerate(found, start=1)]
def _hotspot_members(hotspot: dict[str, Any]) -> list[tuple[float, float]]:
    """Ordered member coords from a fused hotspot, keeping only parseable rows."""
    members: list[tuple[float, float]] = []
    for item in hotspot.get("top_points") or ():
        if not isinstance(item, dict):
            continue
        lat, lon = item.get("lat"), item.get("lon")
        if isinstance(lat, bool) or isinstance(lon, bool):
            continue
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            continue
        members.append((float(lat), float(lon)))
    return members


def _candidates(intake: dict[str, Any], hotspots: list[dict[str, Any]],
                overpass_pins: list[dict[str, Any]], near: Any = None) -> list[dict[str, Any]]:
    rows = [{"id": f"h{i:02d}", "label": f"hotspot {i}", "lat": h["lat"],
             "lon": h["lon"], "probability": float(h["probability"]),
             "members": _hotspot_members(h)}
            for i, h in enumerate(hotspots, start=1)]
    rows += [{"id": f"p{i:02d}", "label": p["display_name"], "lat": float(p["lat"]),
              "lon": float(p["lon"]), "probability": float(p["score"])}
             for i, p in enumerate(intake["pins"], start=1)]
    rows += overpass_pins
    deduped: list[dict[str, Any]] = []
    for row in prioritize_near_rows(rows, near):
        if all(geoclip.haversine_km(row["lat"], row["lon"], r["lat"], r["lon"]) > 0.04
               for r in deduped):
            deduped.append(row)
    return deduped
def _sun_gate(row: dict[str, Any], sun_date: str | None, shadow_bearing: float | None,
              sky_condition: str | None, timeout: float) -> tuple[bool, float | None]:
    if not sun_date:
        return True, None
    score = 0.0
    if shadow_bearing is not None:
        windows = chronoloc.solve_time_from_shadow(
            row["lat"], row["lon"], sun_date, shadow_bearing_deg=shadow_bearing)
        if not windows:
            return False, 0.0
        score = 1.0
    if sky_condition:
        weather = chronoloc.fetch_hourly_weather(
            row["lat"], row["lon"], sun_date, sun_date, timeout=timeout)
        ranked = chronoloc.score_weather_match(weather, sky_condition)
        score = max(score, float(ranked[0]["score"]) if ranked else 0.0)
    return True, round(score, 4)
def _apply_filters(rows: list[dict[str, Any]], image: Path, *, sun_date: str | None,
                   shadow_bearing: float | None, sky_condition: str | None,
                   skyline_check: bool, timeout: float,
                   warnings: list[dict[str, str]],
                   eliminated: list[dict[str, Any]] | None = None,
                   near: Any = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, pre_rejected = reject_eliminated_and_far(rows, eliminated, near)
    ridge: np.ndarray | None = None
    if skyline_check:
        try:
            ridge = skyline.extract_photo_ridge(str(image))
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "skyline_photo", exc)
    kept, rejected = [], list(pre_rejected)
    for row in rows:
        try:
            ok, sun_score = _sun_gate(row, sun_date, shadow_bearing, sky_condition, timeout)
            row["sun_score"] = sun_score
            if not ok:
                rejected.append({**row, "reason": "no sun/shadow window on given date"})
                continue
            if ridge is not None:
                grid = skyline.fetch_dem_mosaic(row["lat"], row["lon"])
                horizon = skyline.raycast_horizon(grid, row["lat"], row["lon"])
                fit = skyline.match_skyline(ridge, horizon)
                row["skyline_score"] = fit["score"]
                if fit["score"] <= 0.05:
                    rejected.append({**row, "reason": "DEM ridge disagrees with photo"})
                    continue
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, f"filter:{row['id']}", exc)
        kept.append(row)
    return kept, rejected
def _hypothesis_views(row: dict[str, Any], root: Path, headings: tuple[int, ...],
                      warnings: list[dict[str, str]], *,
                      pitches: tuple[float, ...]) -> list[dict[str, Any]]:
    """Centroid sweep first, then the merged cluster's own member coords."""
    views = _candidate_views(row, root, headings, warnings, pitches=pitches)
    if views:
        return views
    probes = cluster.dedupe_member_points(
        (float(row["lat"]), float(row["lon"])), row.get("members") or ())
    for lat, lon in probes:
        views = _candidate_views({**row, "lat": lat, "lon": lon}, root, headings,
                                 warnings, pitches=pitches, warn_empty=False)
        if views:
            return views
    if probes:
        warnings.append({"stage": f"sweep:{row['id']}", "error": (
            f"zero street views for candidate {row['id']} at its centroid or any "
            f"of {len(probes)} member points")})
    return []


def _sweep_rank(image: Path, rows: list[dict[str, Any]], root: Path, *,
                headings: tuple[int, ...], match_timeout: float,
                use_vpr: bool, screen_xfeat: bool,
                warnings: list[dict[str, str]],
                pitches: tuple[float, ...] = (0.0,),
                vpr_upper_frac: float | None = None) -> tuple[list[dict[str, Any]], dict[str, str]]:
    paths: list[str] = []
    owner: dict[str, str] = {}
    seen: set[tuple[str, float, str]] = set()
    for row in rows[:MAX_SWEEP]:
        views = _hypothesis_views(row, root, headings, warnings, pitches=pitches)
        for view in views:
            panoid = view.get("panoid")
            if panoid and view.get("path"):
                key = (str(panoid), round(float(view.get("heading") or 0.0), 1),
                       Path(str(view["path"])).stem.partition("_p")[2])
                if key in seen:
                    continue
                seen.add(key)
            if view.get("status") == "ok" and Path(view["path"]).is_file():
                paths.append(view["path"])
                owner[view["path"]] = row["id"]
    if not paths:
        return [], owner
    try:
        extra = {"vpr_upper_frac": vpr_upper_frac} if vpr_upper_frac is not None else {}
        ranking = match.rank_candidates(image, paths, timeout=match_timeout, use_vpr=use_vpr,
                                        screen_xfeat=screen_xfeat, screen_top_k=10, **extra)
    except (OSError, RuntimeError, ValueError) as exc:
        _warn(warnings, "ranking", exc)
        return [], owner
    return ranking, owner
def _scene_share(scene: dict[str, Any], key: str) -> float | None:
    """One finite scene-context share, or None when the wire shape is junk."""
    scores = scene.get("scores")
    if not isinstance(scores, dict):
        return None
    value = scores.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _offroad_trigger(cues: dict[str, Any]) -> str | None:
    """Name why a zero-view frame is off-road; None keeps the plain abstain."""
    scene = cues.get("scene_context")
    if not isinstance(scene, dict):
        return None
    road = _scene_share(scene, "road_street")
    wild = sum(
        share for key in ("nature_trail", "open_water")
        if (share := _scene_share(scene, key)) is not None
    )
    if wild >= OFFROAD_WILD_SHARE:
        return f"nature_trail+open_water={wild:.2f}"
    if road is not None and road < OFFROAD_ROAD_FLOOR:
        return f"road_street={road:.2f}"
    return None


def _offroad_sat_cells(
    row: dict[str, Any], cues: dict[str, Any], timeout: float,
) -> list[dict[str, Any]]:
    """Small aerial grid around one hypothesis; the import stays optional."""
    from . import sat_scan

    lat, lon = float(row["lat"]), float(row["lon"])
    span = OFFROAD_SAT_SPAN_DEG
    scene = cues.get("scene_context")
    context = scene.get("context") if isinstance(scene, dict) else None
    prompt = OFFROAD_SAT_PROMPTS.get(str(context), OFFROAD_SAT_DEFAULT)
    cells = sat_scan.scan_bbox(
        (lat - span, lon - span, lat + span, lon + span),
        zoom=OFFROAD_SAT_ZOOM, prompts=(prompt,), top_k=2,
        max_cells=OFFROAD_SAT_CELLS, timeout=timeout,
    )
    return [{"id": row["id"], **cell.to_dict()} for cell in cells]


def _offroad_evidence(
    image: Path, rows: list[dict[str, Any]], cues: dict[str, Any],
    warnings: list[dict[str, str]], *, timeout: float = OFFROAD_TIMEOUT_S,
) -> dict[str, list[dict[str, Any]]]:
    """DEM horizon + satellite scan fallback; each rail degrades to a warning."""
    evidence: dict[str, list[dict[str, Any]]] = {"skyline": [], "sat_scan": []}
    ridge: np.ndarray | None = None
    try:
        ridge = skyline.extract_photo_ridge(str(image))
    except (OSError, RuntimeError, ValueError) as exc:
        _warn(warnings, "offroad_ridge", exc)
    for row in rows[:OFFROAD_MAX_ROWS]:
        if ridge is not None:
            try:
                grid = skyline.fetch_dem_mosaic(
                    float(row["lat"]), float(row["lon"]), timeout=timeout)
                horizon = skyline.raycast_horizon(
                    grid, float(row["lat"]), float(row["lon"]))
                fit = skyline.match_skyline(ridge, horizon)
            except (OSError, RuntimeError, ValueError) as exc:
                _warn(warnings, f"offroad_dem:{row['id']}", exc)
            else:
                score = round(float(fit["score"]), 4)
                row["skyline_score"] = score
                evidence["skyline"].append({
                    "id": row["id"], "score": score,
                    "heading_deg": round(float(fit["best_heading_deg"]), 1),
                })
        try:
            evidence["sat_scan"].extend(_offroad_sat_cells(row, cues, timeout))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, f"offroad_sat:{row['id']}", exc)
    return evidence


def _offroad_stage(
    run_sweep: bool, ranking: list[dict[str, Any]], rows: list[dict[str, Any]],
    cues: dict[str, Any], image: Path, warnings: list[dict[str, str]],
) -> dict[str, Any] | None:
    """Run the off-road rails only when the street sweep found nothing and the
    scene says the frame is not a road; otherwise stay on the normal abstain."""
    if not run_sweep or ranking or not rows:
        return None
    reason = _offroad_trigger(cues)
    if reason is None:
        return None
    offroad: dict[str, Any] = {"triggered": True, "reason": reason,
                               "skyline": [], "sat_scan": []}
    offroad.update(_offroad_evidence(image, rows, cues, warnings))
    return offroad


def _finish_board(image: Path, root: Path, rows: list[dict[str, Any]],
                  rejected: list[dict[str, Any]], ranking: list[dict[str, Any]],
                  owner: dict[str, str], warnings: list[dict[str, str]],
                  match_decision: str | None = None) -> tuple[dict[str, Any], str | None]:
    ledger = board.Board(root / "board.json", reset=True)
    for row in (*rows, *rejected):
        ledger.add_candidate(row["id"], row["label"], row["lat"], row["lon"],
                             probability_share=row["probability"])
    for row in rejected:
        ledger.exclude_candidate(row["id"], row["reason"], str(image), f"candidate {row['id']} only")
    for entry in ranking:
        cid = owner.get(str(entry.get("path")))
        if cid is None:
            continue
        path = str(entry["path"])
        ledger.record_evidence(cid, "lightglue_inliers", float(entry.get("inliers") or 0), path, "ABSTAIN-gated")
        ledger.record_evidence(cid, "vpr_similarity", float(entry.get("dinov2_sim") or 0), path, str(entry.get("backend") or ""))
    for row in rows:
        skyline_score = row.get("skyline_score")
        if isinstance(skyline_score, (int, float)) and not isinstance(skyline_score, bool):
            ledger.record_evidence(
                row["id"], "offroad_skyline", float(skyline_score), str(image),
                "street sweep was empty; DEM horizon fallback")
    ledger.save()
    final = ledger.finalize(match_decision=match_decision)
    winner = ledger.candidates.get(final["winner"])
    if winner is not None:
        final.update(lat=winner.lat, lon=winner.lon, label=winner.label)
    proof = None
    if ranking and Path(str(ranking[0]["path"])).is_file():
        try:
            proof = str(board.render_proof(
                image, ranking[0]["path"], root / "proof.png", "geo_rails solve proof",
                {"tier": final["tier"], "combined": ranking[0].get("combined_score", 0),
                 "inliers": ranking[0].get("inliers", 0)}))
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "proof", exc)
    return final, proof
def solve_media(media_path: str | os.PathLike[str], out_dir: str | os.PathLike[str],
                global_model: str = "both", run_ocr: bool = True,
                run_cues: bool = True, run_sweep: bool = True,
                use_vpr: bool = True, screen_xfeat: bool = True,
                refine: bool = True, auto_mask: bool = True,
                sun_date: str | None = None, shadow_bearing: float | None = None,
                sky_condition: str | None = None, skyline_check: bool = False,
                overpass_cues: Any = None, near: Any = None,
                rollouts: int = 1) -> dict[str, Any]:
    """Run every available stage and persist solve.json plus board.json atomically.

    ``rollouts > 1`` delegates to the multi-rollout ensemble (judge + proof gate)
    before the single-pass sweep, keeping one solver implementation.
    """
    if rollouts > 1:
        from .multi_rollout import run_multi_rollout
        return run_multi_rollout(
            media_path, out_dir=out_dir, rollouts=rollouts, investigate_fn=solve_media,
            global_model=global_model, run_ocr=run_ocr, run_cues=run_cues,
            run_sweep=run_sweep, use_vpr=use_vpr, screen_xfeat=screen_xfeat,
            refine=refine, auto_mask=auto_mask, sun_date=sun_date,
            shadow_bearing=shadow_bearing, sky_condition=sky_condition,
            skyline_check=skyline_check, overpass_cues=overpass_cues, near=near)
    media = Path(media_path)
    if not media.is_file():
        raise FileNotFoundError(f"media missing: {media}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    warnings: list[dict[str, str]] = []
    intake = _intake(media, root, run_ocr=run_ocr, auto_mask=auto_mask,
                     warnings=warnings)
    image = Path(intake["image"])
    prior_sources = ([Path(p) for p in intake.get("prior_crops") or ()]
                     or [Path(intake.get("raw_image") or intake["image"])])
    if run_ocr and intake["ocr"] and not intake["pins"]:
        city, country = ocr_hints(intake["ocr"])
        if city or country:
            try:
                retried = ocr_anchor.extract_and_resolve(
                    image, city_hint=city, country_hint=country)
                if retried.get("pins"):
                    intake["ocr"] = retried
                    intake["pins"] = list(retried.get("pins") or [])
            except (OSError, RuntimeError, ValueError) as exc:
                _warn(warnings, "ocr_hints", exc)
    hotspots, models = _global_priors(prior_sources, global_model, 900.0, warnings)
    cues = (_cue_stage(prior_sources[0], warnings) if run_cues
            else {"hard": [], "soft": [], "eliminated": []})
    # Rare typology alone can justify an OSM intersect; an explicit --cues always wins.
    routing = _turn0_routing.build_turn0_routing(cues)
    op = _overpass_pins(overpass_cues or routing["overpass_tags"], near, hotspots, 90.0, warnings)
    rows = _candidates(intake, hotspots, op, near=near)
    rows, rejected = _apply_filters(
        rows, image, sun_date=sun_date, shadow_bearing=shadow_bearing,
        sky_condition=sky_condition, skyline_check=skyline_check,
        timeout=20.0, warnings=warnings, eliminated=cues.get("eliminated"), near=near)
    ranking: list[dict[str, Any]] = []
    owner: dict[str, str] = {}
    if run_sweep and rows:
        headings = DEFAULT_HEADINGS if refine else (0, 180)
        ranking, owner = _sweep_rank(
            image, rows, root, headings=headings, match_timeout=300.0,
            use_vpr=use_vpr, screen_xfeat=screen_xfeat, warnings=warnings,
            pitches=(0.0, -15.0), vpr_upper_frac=0.62 if use_vpr else None)
    decision = (match.classify_match_decision(ranking) if ranking
                else {"decision": "ABSTAIN", "tier": "ABSTAIN",
                      "reason": "no swept candidates"})
    offroad = _offroad_stage(run_sweep, ranking, rows, cues, image, warnings)
    final, proof = _finish_board(image, root, rows, rejected, ranking, owner,
                                 warnings, decision["decision"])
    payload = {"media": str(media), "image": str(image), "out_dir": str(root),
               "intake": intake, "models": models, "cues": cues,
               "hotspots": hotspots, "candidates": rows,
               "excluded": [{"id": r["id"], "reason": r["reason"]} for r in rejected],
               "ranking": ranking, "decision": decision, "final": final,
               "proof_png": proof, "warnings": warnings}
    if offroad is not None:
        payload["offroad"] = offroad
    atomic_json(root / "solve.json", payload)
    return payload
