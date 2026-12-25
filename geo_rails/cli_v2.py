"""v2 CLI surfaces: global priors, physics, cues, board and the unified solver."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from . import (
    board,
    chronoloc,
    cli_extra,
    cues_auto,
    geoclip,
    ocr_anchor,
    pin,
    plonk,
    pose,
    sat_scan,
    satellite,
    skyline,
    solver,
    street_api,
)
from ._cli_v2_physics import add_physics_parsers
from .state import default_work_dir

SKY = sorted(chronoloc.SKY_CONDITIONS)


def _print(payload: object) -> None:
    print(json.dumps(payload, indent=2, default=str))


def cmd_intake(args: argparse.Namespace) -> int:
    payload = ocr_anchor.extract_and_resolve(
        args.image, resolve_nominatim=not args.no_nominatim,
        max_queries=args.max_queries)
    _print(payload)
    return 0 if payload.get("pins") or payload.get("lines") else 1


def cmd_geoclip(args: argparse.Namespace) -> int:
    result = geoclip.predict_geoclip(
        args.image, args.top_k, args.radius_km, timeout=args.timeout)
    _print(result.to_dict())
    return 0 if result.hotspots else 1


def cmd_plonk(args: argparse.Namespace) -> int:
    result = plonk.predict_plonk(
        args.image, num_samples=args.samples, num_steps=args.steps,
        top_k=args.top_k, radius_km=args.radius_km, timeout=args.timeout,
        weights_dir=args.weights_dir)
    _print(result.to_dict())
    return 0 if result.hotspots else 1


def cmd_street(args: argparse.Namespace) -> int:
    views = street_api.fetch_street_views(
        args.lat, args.lon, args.out_dir,
        headings=cli_extra.parse_headings(args.headings),
        sources=tuple(v.strip() for v in args.sources.split(",")),
        radius_m=args.radius)
    _print(views)
    return 0 if any(v["status"] == "ok" for v in views) else 1


def cmd_sun(args: argparse.Namespace) -> int:
    if args.shadow_bearing is not None or args.shadow_ratio is not None:
        windows = chronoloc.solve_time_from_shadow(
            args.lat, args.lon, args.date, args.shadow_bearing, args.shadow_ratio)
        _print({"windows": windows})
        return 0 if windows else 1
    when = datetime.fromisoformat(f"{args.date}T{args.utc}")
    _print(chronoloc.solar_position(args.lat, args.lon, when))
    return 0


def cmd_skyline(args: argparse.Namespace) -> int:
    grid = skyline.fetch_dem_mosaic(
        args.lat, args.lon, args.radius_km, args.zoom, timeout=args.timeout)
    horizon = skyline.raycast_horizon(grid, args.lat, args.lon)
    payload: dict[str, Any] = {
        "zoom": grid.zoom,
        "shape": list(grid.elevations.shape),
        "horizon_min_deg": round(float(horizon.min()), 3),
        "horizon_max_deg": round(float(horizon.max()), 3),
    }
    if args.photo:
        ridge = skyline.extract_photo_ridge(args.photo)
        payload["match"] = skyline.match_skyline(
            ridge, horizon, (args.fov,) if args.fov else (45.0, 60.0, 75.0))
    _print(payload)
    return 0


def _landmarks(raw: str) -> list[pose.Landmark]:
    text = Path(raw).read_text(encoding="utf-8") if Path(raw).is_file() else raw
    rows = json.loads(text)
    if not isinstance(rows, list) or not rows:
        raise ValueError("landmarks must be a non-empty JSON list")
    out: list[pose.Landmark] = []
    for row in rows:
        if isinstance(row, dict):
            keys = ("name", "px", "py", "lat", "lon", "elev_m")
            if not all(key in row for key in keys):
                raise TypeError(f"landmark is missing keys: {row!r}")
            out.append(pose.Landmark(
                str(row["name"]), float(row["px"]), float(row["py"]),
                float(row["lat"]), float(row["lon"]), float(row["elev_m"])))
        elif isinstance(row, (list, tuple)):
            out.append(pose.Landmark(*row))
        else:
            raise TypeError(f"bad landmark row: {row!r}")
    return out


def cmd_pose(args: argparse.Namespace) -> int:
    solved = pose.solve_pose(
        _landmarks(args.landmarks), args.width, args.height,
        init_lat=args.init_lat, init_lon=args.init_lon,
        init_elev_m=args.init_elev, init_hfov_deg=args.hfov,
        pixel_sigma=args.pixel_sigma, mc_trials=args.trials, seed=args.seed)
    _print(solved)
    return 0 if solved["reproj_rms_px"] <= args.max_rms else 1


def cmd_sat_scan(args: argparse.Namespace) -> int:
    rows = sat_scan.scan_bbox(
        pin.parse_bbox(args.bbox), zoom=args.zoom, provider=args.provider,
        query=args.query, top_k=args.top_k, timeout=args.timeout)
    _print([asdict(row) for row in rows])
    return 0 if rows else 1


def cmd_cues(args: argparse.Namespace) -> int:
    result = cues_auto.extract_visual_cues(args.image, timeout=args.timeout)
    _print({
        "image": result.image,
        "hard_cues": [cue.to_dict() for cue in result.hard_cues],
        "soft_cues": [cue.to_dict() for cue in result.soft_cues],
        "recommended_meta_args": result.recommended_meta_args,
        "scene_context": result.scene_context,
        "typology": list(result.typology),
    })
    return 0 if result.hard_cues or result.soft_cues else 1


def cmd_board(args: argparse.Namespace) -> int:
    ledger = board.Board(args.path)
    if args.add:
        cid, label, lat, lon = args.add
        ledger.add_candidate(cid, label, float(lat), float(lon),
                             probability_share=1.0)
    if args.exclude:
        cid, reason, artifact, covers = args.exclude
        ledger.exclude_candidate(cid, reason, artifact, covers)
    if args.confirm:
        ledger.confirm_candidate(args.confirm)
    final = ledger.finalize()
    _print({"final": final,
            "candidates": [cand.to_dict() for cand in ledger.candidates.values()]})
    return 0 if final["tier"] != "ABSTAIN" else 1


def cmd_solve(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir or solver.default_out_dir(args.media))
    payload = solver.solve_media(
        args.media, out_dir, global_model=args.global_model,
        run_ocr=not args.no_ocr, run_cues=not args.no_cues,
        run_sweep=not args.no_sweep, use_vpr=not args.no_vpr,
        screen_xfeat=not args.no_xfeat, refine=not args.no_refine,
        auto_mask=not args.no_mask, sun_date=args.sun_date,
        shadow_bearing=args.shadow_bearing, sky_condition=args.sky_condition,
        skyline_check=args.skyline, overpass_cues=args.overpass,
        near=tuple(args.near) if args.near else None)
    _print({"decision": payload["decision"], "final": payload["final"],
            "warnings": payload["warnings"], "solve_json": str(out_dir / "solve.json")})
    return 0 if payload["decision"]["tier"] != "ABSTAIN" else 1


def _add_intake_parsers(sub: argparse._SubParsersAction) -> None:
    intake = sub.add_parser("intake", help="OCR + clues + Nominatim pins")
    intake.add_argument("image")
    intake.add_argument("--no-nominatim", action="store_true")
    intake.add_argument("--max-queries", type=int, default=5)
    intake.set_defaults(func=cmd_intake)

def _add_prior_parsers(sub: argparse._SubParsersAction) -> None:
    geo = sub.add_parser("geoclip", help="GeoCLIP global hotspot prior")
    geo.add_argument("image")
    geo.add_argument("--top-k", type=int, default=5)
    geo.add_argument("--radius-km", type=float, default=100.0)
    geo.add_argument("--timeout", type=float, default=900.0)
    geo.set_defaults(func=cmd_geoclip)

    plonk_cmd = sub.add_parser("plonk", help="PLONK global hotspot prior")
    plonk_cmd.add_argument("image")
    plonk_cmd.add_argument("--samples", type=int, default=64)
    plonk_cmd.add_argument("--steps", type=int, default=32)
    plonk_cmd.add_argument("--top-k", type=int, default=5)
    plonk_cmd.add_argument("--radius-km", type=float, default=100.0)
    plonk_cmd.add_argument("--timeout", type=float, default=900.0)
    plonk_cmd.add_argument("--weights-dir")
    plonk_cmd.set_defaults(func=cmd_plonk)

    street = sub.add_parser("street", help="direct-HTTP street-level views")
    street.add_argument("lat", type=float)
    street.add_argument("lon", type=float)
    street.add_argument("--out-dir", default=str(default_work_dir("street")))
    street.add_argument("--headings", default="0,90,180,270")
    street.add_argument("--sources", default="gsv,panoramax,kartaview")
    street.add_argument("--radius", type=float, default=60.0)
    street.set_defaults(func=cmd_street)

def _add_physics_parsers(sub: argparse._SubParsersAction) -> None:
    sun = sub.add_parser("sun", help="solar position / shadow time windows")
    sun.add_argument("--lat", type=float, required=True)
    sun.add_argument("--lon", type=float, required=True)
    sun.add_argument("--date", required=True, help="YYYY-MM-DD")
    sun.add_argument("--utc", default="12:00:00")
    sun.add_argument("--shadow-bearing", type=float)
    sun.add_argument("--shadow-ratio", type=float)
    sun.set_defaults(func=cmd_sun)

    sky = sub.add_parser("skyline", help="DEM horizon and photo ridge match")
    sky.add_argument("--lat", type=float, required=True)
    sky.add_argument("--lon", type=float, required=True)
    sky.add_argument("--radius-km", type=float, default=15.0)
    sky.add_argument("--zoom", type=int, default=11)
    sky.add_argument("--photo")
    sky.add_argument("--fov", type=float)
    sky.add_argument("--timeout", type=float, default=20.0)
    sky.set_defaults(func=cmd_skyline)

    pose_cmd = sub.add_parser("pose", help="multi-landmark camera resection")
    pose_cmd.add_argument("--landmarks", required=True, help="JSON file or inline list")
    pose_cmd.add_argument("--width", type=int, required=True)
    pose_cmd.add_argument("--height", type=int, required=True)
    pose_cmd.add_argument("--init-lat", type=float)
    pose_cmd.add_argument("--init-lon", type=float)
    pose_cmd.add_argument("--init-elev", type=float)
    pose_cmd.add_argument("--hfov", type=float, default=60.0)
    pose_cmd.add_argument("--pixel-sigma", type=float, default=2.0)
    pose_cmd.add_argument("--trials", type=int, default=30)
    pose_cmd.add_argument("--seed", type=int, default=0)
    pose_cmd.add_argument("--max-rms", type=float, default=8.0)
    pose_cmd.set_defaults(func=cmd_pose)

    scan = sub.add_parser("sat-scan", help="aerial CLIP grid scan")
    scan.add_argument("--bbox", required=True, help="south,west,north,east")
    scan.add_argument("--query")
    scan.add_argument("--provider", choices=sorted(satellite.TILE_URLS), default="google")
    scan.add_argument("--zoom", type=int, default=17)
    scan.add_argument("--top-k", type=int, default=5)
    scan.add_argument("--timeout", type=float, default=20.0)
    scan.set_defaults(func=cmd_sat_scan)

    cues = sub.add_parser("cues", help="zero-shot street-furniture cues")
    cues.add_argument("image")
    cues.add_argument("--timeout", type=float, default=900.0)
    cues.set_defaults(func=cmd_cues)

    add_physics_parsers(sub)

def cmd_investigate(args: argparse.Namespace) -> int:
    from . import detective

    payload = detective.investigate(
        args.media, args.out_dir, context=args.context,
        max_steps=args.max_steps, model_role=args.model_role,
        free_first=not args.no_free_first)
    _print({
        "tier": payload["tier"], "final": payload["final"],
        "steps": payload["steps"], "model_used": payload["model_used"],
        "est_cost_usd": payload["est_cost_usd"],
        "out_dir": payload["out_dir"],
    })
    return 0 if payload["tier"] != "ABSTAIN" else 1


def _add_detective_parser(sub: argparse._SubParsersAction) -> None:
    cmd = sub.add_parser("investigate",
                         help="agentic vision-LLM detective loop")
    cmd.add_argument("media")
    cmd.add_argument("--out-dir", default=str(default_work_dir("investigate")))
    cmd.add_argument("--context")
    cmd.add_argument("--max-steps", type=int, default=15)
    cmd.add_argument("--model-role", default=None)
    cmd.add_argument("--no-free-first", action="store_true")
    cmd.set_defaults(func=cmd_investigate)


def _add_board_solve_parsers(sub: argparse._SubParsersAction) -> None:
    board_cmd = sub.add_parser("board", help="evidence board state")
    board_cmd.add_argument("--path", default="board.json")
    board_cmd.add_argument("--add", nargs=4, metavar=("ID", "LABEL", "LAT", "LON"))
    board_cmd.add_argument("--exclude", nargs=4,
                           metavar=("ID", "REASON", "ARTIFACT", "COVERS"))
    board_cmd.add_argument("--confirm")
    board_cmd.set_defaults(func=cmd_board)

    solve = sub.add_parser(
        "solve", help="[legacy v2] fixed-stage solve (prefer 'investigate')"
    )
    solve.add_argument("media")
    solve.add_argument("--out-dir", default=None, help="run dir (default: per-image)")
    solve.add_argument("--global-model", choices=["geoclip", "plonk", "both", "none"],
                       default="both")
    solve.add_argument("--no-ocr", action="store_true")
    solve.add_argument("--no-cues", action="store_true")
    solve.add_argument("--no-sweep", action="store_true")
    solve.add_argument("--no-vpr", action="store_true")
    solve.add_argument("--no-xfeat", action="store_true")
    solve.add_argument("--no-refine", action="store_true")
    solve.add_argument("--no-mask", action="store_true")
    solve.add_argument("--sun-date", help="YYYY-MM-DD")
    solve.add_argument("--shadow-bearing", type=float)
    solve.add_argument("--sky-condition", choices=SKY)
    solve.add_argument("--skyline", action="store_true")
    solve.add_argument("--overpass", action="append", help="key=value tag")
    solve.add_argument("--near", nargs=2, type=float, metavar=("LAT", "LON"))
    solve.set_defaults(func=cmd_solve)
def cmd_indoor(args: argparse.Namespace) -> int:
    from . import indoor, room_memory
    clues = indoor.analyze_indoor(args.media, out_dir=args.out_dir, allow_vision=not args.no_vision)
    fp = room_memory.match_or_register_scene(
        args.store, args.subject, args.media, scene_hint=str(clues.get("scene_type") or "room"),
        clues={"country_hints": clues.get("country_hints"), "car_trim": clues.get("car_trim")},
    )
    print(json.dumps({"indoor": clues, "roomprint": fp}, indent=2))
    return 0


def add_parsers(sub: argparse._SubParsersAction) -> None:
    _add_intake_parsers(sub)
    _add_prior_parsers(sub)
    _add_physics_parsers(sub)
    _add_board_solve_parsers(sub)
    _add_detective_parser(sub)
    ind = sub.add_parser("indoor", help="reflection/socket/car forensics + roomprint")
    ind.add_argument("media")
    ind.add_argument("--subject", default="default")
    ind.add_argument(
        "--store",
        default=os.environ.get(
            "GEO_RAILS_ROOMPRINTS_PATH",
            str(Path.home() / ".config/geo_rails/roomprints.json"),
        ),
    )
    ind.add_argument("--out-dir", default=str(default_work_dir("indoor")))
    ind.add_argument("--no-vision", action="store_true")
    ind.set_defaults(func=cmd_indoor)
    from ._cli_v3 import add_v3_parsers
    add_v3_parsers(sub)
