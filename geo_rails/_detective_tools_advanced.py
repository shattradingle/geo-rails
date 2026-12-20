"""Detective tool handlers for GSV history, 1m LiDAR skyline, multi-frame fuse, audio/night, doc exhaust, and rectification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import (
    doc_exhaust,
    global_street,
    lidar_skyline,
    multi_frame,
    night_audio,
    rectify,
)
from ._detective_tools_base import (
    ToolContext,
    ToolResult,
    _integer,
    _number,
    _text,
    derivative_folder,
    resolve_image,
    upsert_candidate,
)
from ._detective_tools_offstreet import (
    _CTX_LOCK,
    _MATCH_HINT,
    _opt_str,
    _register_views,
)
from ._offstreet_safe import safe_float
from ._street_render import next_seq, stage_views

ACTIONS = frozenset({
    "gsv_history", "lidar_skyline", "multi_frame_fuse",
    "audio_night_cues", "doc_exhaust", "rectify_crop",
})


def run_gsv_history(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    lat = _number(raw, "lat", lo=-90.0, hi=90.0)
    lon = _number(raw, "lon", lo=-180.0, hi=180.0)
    radius_m = _number(raw, "radius_m", lo=10.0, hi=250.0, default=60.0)
    max_dates = _integer(raw, "max_dates", lo=1, hi=5, default=2)
    pitch = _number(raw, "pitch", lo=-45.0, hi=45.0, default=-12.0)
    cid = _opt_str(raw, "candidate_id")
    prefer_winter = raw.get("prefer_winter", True)
    if not isinstance(prefer_winter, bool):
        raise TypeError("prefer_winter must be true or false")
    out_dir = ctx.out_dir / "gsv_hist"
    seq = next_seq(out_dir, "gh")
    views = stage_views(
        out_dir, f"_gh{seq:02d}", f"gh{seq:02d}_",
        lambda stage: global_street.fetch_gsv_historical_views(
            lat, lon, stage, radius_m=radius_m, max_dates=max_dates,
            prefer_winter=prefer_winter, pitch=pitch,
        ),
    )
    cid, usable, artifact = _register_views(
        ctx, views, cid, f"gsv_hist {lat:.5f},{lon:.5f}", lat, lon, "gsv_history", "gsv_hist_",
    )
    slim = [
        {k: v[k] for k in ("panoid", "date", "heading", "lat", "lon", "path") if k in v}
        for v in views[:12]
    ]
    payload: dict[str, Any] = {
        "candidate_id": cid, "count": len(usable), "views": slim,
        "view_paths": [str(p) for p in usable[:12]],
    }
    if usable:
        payload["next_hint"] = _MATCH_HINT
    return ToolResult("gsv_history", bool(usable), payload, (str(artifact),) if artifact else ())


def run_lidar_skyline(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    lat = _number(raw, "lat", lo=-90.0, hi=90.0)
    lon = _number(raw, "lon", lo=-180.0, hi=180.0)
    half_m = _integer(raw, "half_size_m", lo=20, hi=150, default=65)
    dsm, meta = lidar_skyline.fetch_ea_dsm_patch(lat, lon, half_size_m=half_m)
    sky = lidar_skyline.raycast_urban_skyline(dsm, pixel_m=meta["pixel_m"], max_range_m=max(15.0, half_m - 5.0))
    payload: dict[str, Any] = {
        "lat": lat, "lon": lon, "sky_view_factor": sky["sky_view_factor"],
        "mean_obstruction_deg": sky["mean_obstruction_deg"],
        "max_obstruction_deg": sky["max_obstruction_deg"],
        "canyon_class": sky["canyon_class"], "ground_elev_m": sky["ground_elev_m"],
    }
    raw_img = _opt_str(raw, "image")
    if raw_img:
        img_path = resolve_image(raw_img, ctx)
        payload["match"] = lidar_skyline.match_courtyard_skyline(img_path, sky["horizon_deg"])
    return ToolResult("lidar_skyline", True, payload)


def run_multi_frame_fuse(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    raw_frames = raw.get("frames")
    if not isinstance(raw_frames, list) or len(raw_frames) < 2:
        raise ValueError("frames must be a list of at least 2 frame objects")
    frames: list[multi_frame.FrameHypotheses] = []
    for idx, item in enumerate(raw_frames):
        if not isinstance(item, dict) or not isinstance(item.get("candidates"), list):
            raise TypeError(f"frame {idx} must be an object with a candidates list")
        fid = str(item.get("frame_id") or f"frame_{idx}")
        ts = safe_float(item.get("timestamp_s"))
        frames.append(multi_frame.FrameHypotheses(fid, ts, tuple(item["candidates"])))
    max_speed = _number(raw, "max_speed_mps", lo=0.1, hi=50.0, default=1.8)
    default_rad = _number(raw, "default_radius_m", lo=20.0, hi=25000.0, default=400.0)
    pin_top = _integer(raw, "pin_top", lo=0, hi=5, default=0)
    res = multi_frame.intersect_frame_candidates(frames, max_speed_mps=max_speed, default_radius_m=default_rad)
    pinned: list[str] = []
    for cl in res["clusters"][:pin_top]:
        cid = upsert_candidate(
            ctx.board, f"multi_frame ({cl['frame_count']}/{cl['total_frames']})",
            float(cl["lat"]), float(cl["lon"]),
            f"multi_frame_fuse spread={cl['spread_m']}m score={cl['score']}",
        )
        pinned.append(cid)
    return ToolResult("multi_frame_fuse", bool(res["count"]), {**res, "pinned_ids": pinned})


def run_audio_night_cues(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    payload: dict[str, Any] = {}
    img_ref = _opt_str(raw, "image") or "query"
    if img_ref:
        img_path = resolve_image(img_ref, ctx)
        payload["night_sky"] = night_audio.analyze_night_sky(img_path)
    media_raw = _opt_str(raw, "media_path")
    if media_raw:
        media = Path(media_raw).expanduser().resolve()
        allowed_roots = (ctx.out_dir.resolve(), ctx.query_image.resolve().parent)
        if not any(media.is_relative_to(root) for root in allowed_roots):
            raise ValueError(f"media_path must stay inside workspace/run dir: {media_raw!r}")
        if not media.is_file():
            raise FileNotFoundError(f"media missing: {media_raw}")
        run_w = bool(raw.get("run_whisper", False)) if isinstance(raw.get("run_whisper", False), bool) else False
        payload["audio"] = night_audio.analyze_clip_cues(media, run_whisper=run_w)
    return ToolResult("audio_night_cues", bool(payload), payload)


def run_doc_exhaust(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    lat = _number(raw, "lat", lo=-90.0, hi=90.0)
    lon = _number(raw, "lon", lo=-180.0, hi=180.0)
    radius_m = _number(raw, "radius_m", lo=20.0, hi=1500.0, default=300.0)
    max_apps = _integer(raw, "max_apps", lo=1, hi=10, default=5)
    max_photos = _integer(raw, "max_photos", lo=1, hi=12, default=6)
    cid = _opt_str(raw, "candidate_id")
    out_dir = ctx.out_dir / "doc_exhaust"
    seq = next_seq(out_dir, "de")
    meta: dict[str, Any] = {"sightlines": [], "errors": {}}

    def _fetch(stage: Path) -> list[dict[str, Any]]:
        res = doc_exhaust.fetch_lbc_and_appeal_docs(
            lat, lon, stage, radius_m=radius_m, max_apps=max_apps, max_photos=max_photos,
        )
        meta["sightlines"] = res["sightlines"]
        meta["errors"] = res["errors"]
        return list(res["views"])

    views = stage_views(out_dir, f"_de{seq:02d}", f"de{seq:02d}_", _fetch)
    cid, usable, artifact = _register_views(
        ctx, views, cid, f"doc_exhaust {lat:.5f},{lon:.5f}", lat, lon, "doc_exhaust", "doc_exhaust_",
    )
    payload: dict[str, Any] = {
        "candidate_id": cid, "count": len(usable), "sightlines": meta["sightlines"],
        "view_paths": [str(p) for p in usable[:12]], "errors": meta["errors"],
    }
    if usable:
        payload["next_hint"] = _MATCH_HINT
    ok = bool(usable or meta["sightlines"])
    return ToolResult("doc_exhaust", ok, payload, (str(artifact),) if artifact else ())


def run_rectify_crop(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    src = resolve_image(_text(raw, "image", "query"), ctx)
    out_dir = derivative_folder(src, ctx, "rectified")
    with _CTX_LOCK:
        out_dir.mkdir(parents=True, exist_ok=True)
        seq = next_seq(out_dir, "rc")
        dst = out_dir / f"rc{seq:02d}_{src.stem}.jpg"
        while dst.exists():
            seq += 1
            dst = out_dir / f"rc{seq:02d}_{src.stem}.jpg"
        dst.touch(exist_ok=False)
    res = rectify.rectify_facade(src, dst)
    if not res.get("rectified") and dst.exists():
        dst.unlink(missing_ok=True)
    artifact = (res["path"],) if res.get("rectified") and Path(res["path"]).is_file() else ()
    return ToolResult("rectify_crop", True, res, artifact)


def run(action: str, raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if action == "gsv_history":
        return run_gsv_history(raw, ctx)
    if action == "lidar_skyline":
        return run_lidar_skyline(raw, ctx)
    if action == "multi_frame_fuse":
        return run_multi_frame_fuse(raw, ctx)
    if action == "audio_night_cues":
        return run_audio_night_cues(raw, ctx)
    if action == "doc_exhaust":
        return run_doc_exhaust(raw, ctx)
    if action == "rectify_crop":
        return run_rectify_crop(raw, ctx)
    return ToolResult(action, False, {}, error=f"unknown advanced action: {action!r}")
