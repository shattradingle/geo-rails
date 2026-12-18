"""Pure-stdlib JSON-RPC 2.0 MCP server exposing geo-rails deterministic OSINT rails."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from . import (
    camera_calib,
    celestial,
    doctor,
    export,
    forensics,
    geo_ranker,
    indoor_clues,
    osm_corridor,
    photogrammetry,
    ray_intersect,
    shadow_finder,
    skyline,
    trajectory,
)
from ._mcp_schemas import TOOL_SPECS

__all__ = ["TOOL_SPECS", "call_tool", "handle_request", "serve_stdio"]

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "geo-rails", "version": "0.16.0"}


def _tool_photogrammetry(args: dict[str, Any]) -> dict[str, Any]:
    mode = str(args.get("mode") or "")
    if mode == "distance_from_size":
        return photogrammetry.distance_from_size(
            float(args["real_size_m"]),
            float(args["span_px"]),
            float(args["width_px"]),
            float(args["hfov_deg"]),
        )
    if mode == "convert_datum":
        lat, lon = photogrammetry.convert_datum(
            float(args["lat"]), float(args["lon"]), str(args["src"]), str(args["dst"])
        )
        return {"lat": round(lat, 7), "lon": round(lon, 7), "dst": str(args["dst"])}
    raise ValueError(f"unknown photogrammetry mode: {mode!r}")


def _tool_decode_codes(args: dict[str, Any]) -> dict[str, Any]:
    if args.get("payload"):
        return {"codes": [indoor_clues.interpret_code_payload(str(args["payload"]))]}
    if args.get("image_path"):
        return {"codes": indoor_clues.decode_codes_from_image(str(args["image_path"]))}
    raise ValueError("provide payload or image_path")


def _tool_export(args: dict[str, Any]) -> dict[str, Any]:
    fmt = str(args.get("format") or "geojson").lower()
    data = args["case_data"]
    if fmt == "geojson":
        return {"format": "geojson", "geojson": export.export_geojson(data)}
    if fmt == "kml":
        return {"format": "kml", "kml": export.export_kml(data)}
    raise ValueError(f"unsupported export format: {fmt!r}")


def _tool_celestial(args: dict[str, Any]) -> dict[str, Any]:
    d = str(args["date_iso"])
    if args.get("day_length_hours") is not None:
        return celestial.solve_lat_from_day_length(d, float(args["day_length_hours"]))
    lat, lon = float(args["lat"]), float(args["lon"])
    out: dict[str, Any] = {"twilight": celestial.solar_twilight_times(lat, lon, d)}
    if args.get("time_utc"):
        t = str(args["time_utc"])
        dt = datetime.fromisoformat(f"{d}T{t if len(t) > 5 else t + ':00'}").replace(tzinfo=UTC)
        out["moon_position"] = celestial.moon_position(lat, lon, dt)
        out["moon_illumination"] = celestial.moon_illumination(dt)
    return out


def _tool_osm_corridor(args: dict[str, Any]) -> dict[str, Any]:
    mode = str(args.get("mode") or "")
    if mode == "sample":
        pts = osm_corridor.sample_corridor_points(args["ways"], step_m=float(args.get("step_m", 400.0)))
        return {"count": len(pts), "points": pts[:200]}
    if mode == "intersect_lines":
        hits = osm_corridor.find_line_intersections(args["ways_a"], args["ways_b"])
        return {"count": len(hits), "hits": hits}
    if mode == "scan_road":
        hits = osm_corridor.scan_road_geometry(
            args["ways"], target_bearing_deg=float(args["target_bearing_deg"])
        )
        return {"count": len(hits), "hits": hits}
    raise ValueError(f"unknown osm_corridor mode: {mode!r}")


def _tool_camera_calib(args: dict[str, Any]) -> dict[str, Any]:
    if args.get("image_path"):
        return camera_calib.calibrate_from_image(str(args["image_path"]))
    return camera_calib.calibrate_from_vps(
        (float(args["vp1"][0]), float(args["vp1"][1])),
        (float(args["vp2"][0]), float(args["vp2"][1])),
        int(args["width_px"]),
        int(args["height_px"]),
    )


_DISPATCH: dict[str, Callable[[dict[str, Any]], Any]] = {
    "geo_doctor": lambda a: doctor.run_doctor(check_network=bool(a.get("check_network", False))),
    "geo_shadow_finder": lambda a: shadow_finder.find_shadow_bands(**a),
    "geo_ray_intersect": lambda a: ray_intersect.intersect_alignment_rays(**a),
    "geo_photogrammetry": _tool_photogrammetry,
    "geo_standards_filter": lambda a: {"matches": indoor_clues.filter_countries_by_standards(**a)},
    "geo_decode_codes": _tool_decode_codes,
    "geo_classify_pair": lambda a: indoor_clues.classify_image_pair(a["query_path"], a["candidate_path"]),
    "geo_skyline_roll": lambda a: skyline.match_skyline_roll(
        a["photo_ridge"], a["horizon_360"], roll_max_deg=float(a.get("roll_max_deg", 2.0))
    ),
    "geo_export_case": _tool_export,
    "geo_forensics": lambda a: forensics.analyze_image_forensics(a["image_path"]),
    "geo_celestial": _tool_celestial,
    "geo_rerank": lambda a: {
        "reranked": geo_ranker.distance_aware_rerank(a["candidates"], sigma_km=float(a.get("sigma_km", 25.0))),
        "clusters": geo_ranker.geodesic_dbscan(a["candidates"], eps_m=float(a.get("eps_m", 500.0))),
    },
    "geo_osm_corridor": _tool_osm_corridor,
    "geo_camera_calib": _tool_camera_calib,
    "geo_trajectory": lambda a: trajectory.solve_trajectory(
        a["frames"],
        max_speed_mps=float(a.get("max_speed_mps", 25.0)),
        max_jump_km=float(a.get("max_jump_km", 5.0)),
    ),
}


def call_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    handler = _DISPATCH.get(name)
    if handler is None:
        raise ValueError(f"unknown MCP tool: {name!r}")
    if arguments is not None and not isinstance(arguments, dict):
        raise TypeError("tool arguments must be a JSON object")
    return handler(arguments or {})


def handle_request(req: Any) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message; returns None for notifications."""
    if not isinstance(req, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    method = str(req.get("method") or "")
    req_id = req.get("id")
    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SPECS}}
    if method == "tools/call":
        params = req.get("params")
        if not isinstance(params, dict):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params"}}
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        try:
            payload = call_tool(name, args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": False,
                },
            }
        except (ValueError, TypeError, KeyError, OSError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    """Run line-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue
        reply = handle_request(req)
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
