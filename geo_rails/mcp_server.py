"""Pure-stdlib JSON-RPC 2.0 MCP server exposing geo-rails deterministic OSINT rails.

Run with ``python -m geo_rails.mcp_server`` (or ``geo-rails mcp``) over stdio so
Claude Code, Cursor, Codex, Gemini CLI and Antigravity can invoke geo-rails
tools directly with zero extra MCP dependencies.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any

from . import (
    doctor,
    export,
    indoor_clues,
    photogrammetry,
    ray_intersect,
    shadow_finder,
    skyline,
)

__all__ = ["TOOL_SPECS", "call_tool", "handle_request", "serve_stdio"]

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "geo-rails", "version": "0.15.0"}

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "geo_doctor",
        "description": "Check local geo-rails dependencies, bundled datasets and optional network readiness.",
        "inputSchema": {
            "type": "object",
            "properties": {"check_network": {"type": "boolean", "default": False}},
        },
    },
    {
        "name": "geo_shadow_finder",
        "description": "Compute global or regional Earth coordinate bands matching a shadow ratio + date/time (+ optional shadow bearing).",
        "inputSchema": {
            "type": "object",
            "required": ["date_iso", "time_hhmm"],
            "properties": {
                "date_iso": {"type": "string"},
                "time_hhmm": {"type": "string"},
                "object_height": {"type": "number"},
                "shadow_length": {"type": "number"},
                "sun_altitude_deg": {"type": "number"},
                "shadow_bearing_deg": {"type": "number"},
                "time_mode": {"type": "string", "enum": ["utc", "local_solar"]},
                "step_deg": {"type": "number"},
            },
        },
    },
    {
        "name": "geo_ray_intersect",
        "description": "Solve camera position and 80%/95% error ellipse from 2..12 alignment or sighting rays.",
        "inputSchema": {
            "type": "object",
            "required": ["rays"],
            "properties": {
                "rays": {"type": "array", "items": {"type": "object"}},
                "sigma_bearing_deg": {"type": "number"},
            },
        },
    },
    {
        "name": "geo_photogrammetry",
        "description": "Compute camera distance from known object size, or convert China WGS84/GCJ-02/BD-09 datums.",
        "inputSchema": {
            "type": "object",
            "required": ["mode"],
            "properties": {
                "mode": {"type": "string", "enum": ["distance_from_size", "convert_datum"]},
                "real_size_m": {"type": "number"},
                "span_px": {"type": "number"},
                "width_px": {"type": "number"},
                "hfov_deg": {"type": "number"},
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "src": {"type": "string"},
                "dst": {"type": "string"},
            },
        },
    },
    {
        "name": "geo_standards_filter",
        "description": "Intersect offline country infrastructure standards (plugs, voltage, frequency, drive_side, currency, emergency, dial_code).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "plug": {"type": "string"},
                "voltage": {"type": "integer"},
                "frequency_hz": {"type": "integer"},
                "drive_side": {"type": "string"},
                "currency": {"type": "string"},
                "emergency": {"type": "string"},
                "dial_code": {"type": "string"},
            },
        },
    },
    {
        "name": "geo_decode_codes",
        "description": "Decode QR/barcode payloads from an image or interpret a raw code string (EMVCo, SEPA, Swiss QR, UPI, GS1, Wi-Fi).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "payload": {"type": "string"},
            },
        },
    },
    {
        "name": "geo_classify_pair",
        "description": "Classify two images as COPY (provenance only), SAME_SCENE (independent match), PARTIAL or DIFFERENT.",
        "inputSchema": {
            "type": "object",
            "required": ["query_path", "candidate_path"],
            "properties": {
                "query_path": {"type": "string"},
                "candidate_path": {"type": "string"},
            },
        },
    },
    {
        "name": "geo_skyline_roll",
        "description": "Match a 1D photo skyline ridge against a 360-deg DEM horizon while jointly solving camera roll.",
        "inputSchema": {
            "type": "object",
            "required": ["photo_ridge", "horizon_360"],
            "properties": {
                "photo_ridge": {"type": "array", "items": {"type": "number"}},
                "horizon_360": {"type": "array", "items": {"type": "number"}},
                "roll_max_deg": {"type": "number"},
            },
        },
    },
    {
        "name": "geo_export_case",
        "description": "Export a geo-rails case dictionary to GeoJSON or KML.",
        "inputSchema": {
            "type": "object",
            "required": ["case_data", "format"],
            "properties": {
                "case_data": {"type": "object"},
                "format": {"type": "string", "enum": ["geojson", "kml"]},
            },
        },
    },
]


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
            float(args["lat"]),
            float(args["lon"]),
            str(args["src"]),
            str(args["dst"]),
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
}


def call_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    handler = _DISPATCH.get(name)
    if handler is None:
        raise ValueError(f"unknown MCP tool: {name!r}")
    return handler(arguments or {})


def handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message; returns None for notifications."""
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
        params = req.get("params") or {}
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
