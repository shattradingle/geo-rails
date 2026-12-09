"""Unified solver: intake -> global priors -> filters -> sweep -> board.
Every optional stage is isolated: a missing model, offline tile server or bad
hand-off becomes a warning on the result instead of losing the whole case.
"""
# ruff: noqa: I001
from __future__ import annotations
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
import numpy as np
from . import (
    _match_mask, _turn0_routing, board, chronoloc, cues_auto, geoclip, match, meta,
    ocr_anchor, overpass, plonk, profile_audio, skyline, street_api, video,
)
from ._solver_support import (
    _candidate_views, _warn, ocr_hints, prioritize_near_rows, reject_eliminated_and_far,
)
from .state import atomic_json

__all__ = ("solve_media", "street_api")

logger = logging.getLogger(__name__)
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
DEFAULT_HEADINGS = (0, 90, 180, 270)
YOLO_ONNX = Path.home() / "tmp/geo/models/yolo11n.onnx"
MAX_SWEEP = 6
def _person_mask(image: Path, root: Path) -> tuple[Path, float | None]:
    import onnxruntime as ort
    from . import crops
    if not YOLO_ONNX.is_file():
        raise FileNotFoundError(f"YOLO model missing: {YOLO_ONNX}")
    frame = crops.load_image(image)
    session = ort.InferenceSession(str(YOLO_ONNX), providers=["CPUExecutionProvider"])
    box = crops.detect_person(session, frame)
    height, width = frame.shape[:2]
    share = box.width * box.height / float(width * height)
    if share <= 0.15:
        return image, None
    target = root / "intake_masked.png"
    crops.save_png(target, crops.mask_person(frame, box))
    return target, round(share, 4)
def _intake(media: Path, root: Path, *, run_ocr: bool, auto_mask: bool,
            warnings: list[dict[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {"media": str(media), "image": str(media), "raw_image": str(media),
                           "prior_crops": [], "is_video": False, "video": None, "audio": None,
                           "ocr": None, "pins": []}
    image, is_video = media, media.suffix.lower() in VIDEO_SUFFIXES
    if is_video:
        out["is_video"] = True
        try:
            out["video"] = clip = video.extract_best_frames(media, root / "video")
            frames = clip.get("frames") or []
            if frames:
                image = Path(frames[0]["outputs"]["frame"])
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "video", exc)
        try:
            out["audio"] = profile_audio.analyse_clip(media)
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "audio", exc)
    out["raw_image"] = str(image)
    if auto_mask:
        try:
            out["prior_crops"] = [
                str(p) for p in _match_mask.extract_pure_crops(image, root, auto_mask=True)
            ]
            image, out["person_mask_area"] = _person_mask(image, root)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "person_mask", exc)
    if run_ocr:
        try:
            out["ocr"] = ocr = ocr_anchor.extract_and_resolve(image)
            out["pins"] = list(ocr.get("pins") or [])
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, "ocr", exc)
    out["image"] = str(image)
    return out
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
def _candidates(intake: dict[str, Any], hotspots: list[dict[str, Any]],
                overpass_pins: list[dict[str, Any]], near: Any = None) -> list[dict[str, Any]]:
    rows = [{"id": f"h{i:02d}", "label": f"hotspot {i}", "lat": h["lat"],
             "lon": h["lon"], "probability": float(h["probability"])}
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
        views = _candidate_views(row, root, headings, warnings, pitches=pitches)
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
def _finish_board(image: Path, root: Path, rows: list[dict[str, Any]],
                  rejected: list[dict[str, Any]], ranking: list[dict[str, Any]],
                  owner: dict[str, str], warnings: list[dict[str, str]],
                  match_decision: str | None = None) -> tuple[dict[str, Any], str | None]:
    ledger = board.Board(root / "board.json")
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
                overpass_cues: Any = None, near: Any = None) -> dict[str, Any]:
    """Run every available stage and persist solve.json plus board.json atomically."""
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
    final, proof = _finish_board(image, root, rows, rejected, ranking, owner,
                                 warnings, decision["decision"])
    payload = {"media": str(media), "image": str(image), "out_dir": str(root),
               "intake": intake, "models": models, "cues": cues,
               "hotspots": hotspots, "candidates": rows,
               "excluded": [{"id": r["id"], "reason": r["reason"]} for r in rejected],
               "ranking": ranking, "decision": decision, "final": final,
               "proof_png": proof, "warnings": warnings}
    atomic_json(root / "solve.json", payload)
    return payload
