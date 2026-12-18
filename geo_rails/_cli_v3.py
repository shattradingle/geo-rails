"""v3 CLI subcommands: doctor, shadow, rays, standards, codes, export and mcp."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from . import (
    camera_calib,
    celestial,
    doctor,
    export,
    forensics,
    geo_ranker,
    indoor_clues,
    mcp_server,
    ray_intersect,
    shadow_finder,
    trajectory,
    wayback,
)


def _print(payload: object) -> None:
    print(json.dumps(payload, indent=2, default=str))


def cmd_doctor(args: argparse.Namespace) -> int:
    report = doctor.run_doctor(check_network=args.network, timeout=args.timeout)
    _print(report)
    return 0 if report["ok"] else 1


def cmd_shadow(args: argparse.Namespace) -> int:
    res = shadow_finder.find_shadow_bands(
        args.date,
        args.time,
        object_height=args.height,
        shadow_length=args.shadow_length,
        sun_altitude_deg=args.sun_alt,
        shadow_bearing_deg=args.shadow_bearing,
        time_mode=args.time_mode,
        step_deg=args.step,
        alt_tol_deg=args.alt_tol,
    )
    _print(res)
    return 0 if res["match_count"] > 0 else 1


def cmd_rays(args: argparse.Namespace) -> int:
    raw_text = Path(args.rays).read_text(encoding="utf-8") if Path(args.rays).is_file() else args.rays
    rays = json.loads(raw_text)
    solved = ray_intersect.intersect_alignment_rays(rays, sigma_bearing_deg=args.sigma_deg)
    _print(solved)
    return 0


def cmd_standards(args: argparse.Namespace) -> int:
    matches = indoor_clues.filter_countries_by_standards(
        plug=args.plug,
        voltage=args.voltage,
        frequency_hz=args.freq,
        drive_side=args.drive,
        currency=args.currency,
        emergency=args.emergency,
        dial_code=args.dial,
    )
    _print({"count": len(matches), "matches": matches})
    return 0 if matches else 1


def cmd_codes(args: argparse.Namespace) -> int:
    if args.payload:
        codes = [indoor_clues.interpret_code_payload(args.payload)]
    else:
        codes = indoor_clues.decode_codes_from_image(args.image)
    _print({"count": len(codes), "codes": codes})
    return 0 if codes else 1


def cmd_export(args: argparse.Namespace) -> int:
    case_data = json.loads(Path(args.case_json).read_text(encoding="utf-8"))
    fmt = args.format.lower()
    if fmt == "geojson":
        fc = export.export_geojson(case_data, args.out)
        if not args.out:
            _print(fc)
    elif fmt == "kml":
        kml = export.export_kml(case_data, args.out)
        if not args.out:
            print(kml)
    elif fmt == "html":
        if not args.out:
            raise ValueError("--out is required for html export")
        export.export_html_report(case_data, args.out)
    else:
        raise ValueError(f"unsupported format: {fmt!r}")
    return 0


def cmd_mcp(_args: argparse.Namespace) -> int:
    return mcp_server.serve_stdio()


def cmd_forensics(args: argparse.Namespace) -> int:
    rep = forensics.analyze_image_forensics(args.image, save_thumbnail_to=args.save_thumb)
    _print(rep)
    return 0


def cmd_celestial(args: argparse.Namespace) -> int:
    if args.day_length is not None:
        _print(celestial.solve_lat_from_day_length(args.date, args.day_length))
        return 0
    if args.lat is None or args.lon is None:
        raise ValueError("provide --lat and --lon (or --day-length)")
    out: dict[str, object] = {"twilight": celestial.solar_twilight_times(args.lat, args.lon, args.date)}
    if args.time:
        t = args.time if len(args.time) > 5 else f"{args.time}:00"
        dt = datetime.fromisoformat(f"{args.date}T{t}").replace(tzinfo=UTC)
        out["moon_position"] = celestial.moon_position(args.lat, args.lon, dt)
        out["moon_illumination"] = celestial.moon_illumination(dt)
    _print(out)
    return 0


def cmd_wayback(args: argparse.Namespace) -> int:
    res = wayback.fetch_wayback_timeline(
        args.lat, args.lon, args.out_dir, zoom=args.zoom, count=args.count, target_date=args.target_date
    )
    _print(res)
    return 0 if res["count"] > 0 else 1


def cmd_rerank(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.candidates_json).read_text(encoding="utf-8"))
    ranked = geo_ranker.distance_aware_rerank(raw, sigma_km=args.sigma_km)
    clusters = geo_ranker.geodesic_dbscan(raw, eps_m=args.eps_m)
    _print({"reranked": ranked, "clusters": clusters})
    return 0


def cmd_calib(args: argparse.Namespace) -> int:
    res = camera_calib.calibrate_from_image(args.image)
    _print(res)
    return 0 if res.get("ok") else 1


def cmd_trajectory(args: argparse.Namespace) -> int:
    frames = json.loads(Path(args.frames_json).read_text(encoding="utf-8"))
    res = trajectory.solve_trajectory(
        frames, max_speed_mps=args.max_speed, max_jump_km=args.max_jump_km
    )
    _print(res)
    return 0 if res["feasible"] else 1


def _add_physics_v3_parsers(sub: argparse._SubParsersAction) -> None:
    sh = sub.add_parser("shadow", help="global/regional ShadowFinder band solver")
    sh.add_argument("--date", required=True, help="YYYY-MM-DD")
    sh.add_argument("--time", required=True, help="HH:MM or HH:MM:SS")
    sh.add_argument("--height", type=float, default=None)
    sh.add_argument("--shadow-length", type=float, default=None)
    sh.add_argument("--sun-alt", type=float, default=None)
    sh.add_argument("--shadow-bearing", type=float, default=None)
    sh.add_argument("--time-mode", choices=("utc", "local_solar"), default="utc")
    sh.add_argument("--step", type=float, default=2.0)
    sh.add_argument("--alt-tol", type=float, default=3.0)
    sh.set_defaults(func=cmd_shadow)

    ry = sub.add_parser("rays", help="intersect 2-12 alignment/sighting rays with error ellipse")
    ry.add_argument("rays", help="JSON string or path to JSON ray list")
    ry.add_argument("--sigma-deg", type=float, default=0.5)
    ry.set_defaults(func=cmd_rays)

    ce = sub.add_parser("celestial", help="lunar position/illumination, twilight phases & day-length latitude band")
    ce.add_argument("--date", required=True, help="YYYY-MM-DD")
    ce.add_argument("--time", default=None, help="UTC HH:MM")
    ce.add_argument("--lat", type=float, default=None)
    ce.add_argument("--lon", type=float, default=None)
    ce.add_argument("--day-length", type=float, default=None)
    ce.set_defaults(func=cmd_celestial)

    cb = sub.add_parser("calib", help="Manhattan-world vanishing-point single-image camera calibration")
    cb.add_argument("image")
    cb.set_defaults(func=cmd_calib)


def _add_intel_v3_parsers(sub: argparse._SubParsersAction) -> None:
    doc = sub.add_parser("doctor", help="check dependencies, assets and optional network")
    doc.add_argument("--network", action="store_true")
    doc.add_argument("--timeout", type=float, default=5.0)
    doc.set_defaults(func=cmd_doctor)

    st = sub.add_parser("standards", help="intersect offline country infrastructure standards")
    st.add_argument("--plug")
    st.add_argument("--voltage", type=int)
    st.add_argument("--freq", type=int)
    st.add_argument("--drive", choices=("left", "right"))
    st.add_argument("--currency")
    st.add_argument("--emergency")
    st.add_argument("--dial")
    st.set_defaults(func=cmd_standards)

    cd = sub.add_parser("codes", help="decode QR/barcode/EMV/SEPA/GS1/WiFi OSINT signals")
    grp = cd.add_mutually_exclusive_group(required=True)
    grp.add_argument("--image")
    grp.add_argument("--payload")
    cd.set_defaults(func=cmd_codes)

    ex = sub.add_parser("export", help="export case JSON to GeoJSON, KML or offline HTML report")
    ex.add_argument("case_json")
    ex.add_argument("--format", choices=("geojson", "kml", "html"), default="geojson")
    ex.add_argument("--out", default=None)
    ex.set_defaults(func=cmd_export)

    mc = sub.add_parser("mcp", help="run stdio JSON-RPC 2.0 MCP server for AI agents")
    mc.set_defaults(func=cmd_mcp)

    fr = sub.add_parser("forensics", help="extract EXIF, GPS, 35mm FOV, thumbnail crop mismatch & C2PA markers")
    fr.add_argument("image")
    fr.add_argument("--save-thumb", default=None)
    fr.set_defaults(func=cmd_forensics)

    wb = sub.add_parser("wayback", help="fetch dated Esri Wayback historical satellite timeline & change map")
    wb.add_argument("--lat", type=float, required=True)
    wb.add_argument("--lon", type=float, required=True)
    wb.add_argument("--out-dir", required=True)
    wb.add_argument("--zoom", type=int, default=17)
    wb.add_argument("--count", type=int, default=4)
    wb.add_argument("--target-date", default=None)
    wb.set_defaults(func=cmd_wayback)

    rr = sub.add_parser("rerank", help="distance-aware multi-source candidate reranker & geodesic DBSCAN")
    rr.add_argument("candidates_json")
    rr.add_argument("--sigma-km", type=float, default=25.0)
    rr.add_argument("--eps-m", type=float, default=500.0)
    rr.set_defaults(func=cmd_rerank)

    tr = sub.add_parser("trajectory", help="Viterbi kinematic trajectory solver for multi-frame sequences")
    tr.add_argument("frames_json")
    tr.add_argument("--max-speed", type=float, default=25.0)
    tr.add_argument("--max-jump-km", type=float, default=5.0)
    tr.set_defaults(func=cmd_trajectory)


def add_v3_parsers(sub: argparse._SubParsersAction) -> None:
    _add_physics_v3_parsers(sub)
    _add_intel_v3_parsers(sub)
