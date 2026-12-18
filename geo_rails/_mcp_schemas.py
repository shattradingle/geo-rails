"""Declarative JSON schemas for geo-rails MCP server tools."""

from __future__ import annotations

from typing import Any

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
    {
        "name": "geo_forensics",
        "description": "Extract EXIF GPS, 35mm FOV, UTC offset longitude band, embedded-thumbnail crop mismatch, filename timestamp and C2PA/AI markers.",
        "inputSchema": {
            "type": "object",
            "required": ["image_path"],
            "properties": {"image_path": {"type": "string"}},
        },
    },
    {
        "name": "geo_celestial",
        "description": "Compute lunar azimuth/altitude/illumination, solar twilight times, or latitude band from day length.",
        "inputSchema": {
            "type": "object",
            "required": ["date_iso"],
            "properties": {
                "date_iso": {"type": "string"},
                "time_utc": {"type": "string"},
                "lat": {"type": "number"},
                "lon": {"type": "number"},
                "day_length_hours": {"type": "number"},
            },
        },
    },
    {
        "name": "geo_rerank",
        "description": "Distance-aware cross-source candidate reranking (GeoRanker) plus geodesic DBSCAN clustering.",
        "inputSchema": {
            "type": "object",
            "required": ["candidates"],
            "properties": {
                "candidates": {"type": "array", "items": {"type": "object"}},
                "sigma_km": {"type": "number"},
                "eps_m": {"type": "number"},
            },
        },
    },
    {
        "name": "geo_osm_corridor",
        "description": "Scan OSM polylines by compass bearing, road bend angle and side-of-road features, or intersect two linear classes.",
        "inputSchema": {
            "type": "object",
            "required": ["mode"],
            "properties": {
                "mode": {"type": "string", "enum": ["scan_road", "intersect_lines", "sample"]},
                "ways": {"type": "array", "items": {"type": "object"}},
                "ways_a": {"type": "array", "items": {"type": "object"}},
                "ways_b": {"type": "array", "items": {"type": "object"}},
                "target_bearing_deg": {"type": "number"},
                "step_m": {"type": "number"},
            },
        },
    },
    {
        "name": "geo_camera_calib",
        "description": "Estimate focal length, HFOV, roll and pitch from orthogonal vanishing points or automatically from an image.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "vp1": {"type": "array", "items": {"type": "number"}},
                "vp2": {"type": "array", "items": {"type": "number"}},
                "width_px": {"type": "integer"},
                "height_px": {"type": "integer"},
            },
        },
    },
    {
        "name": "geo_trajectory",
        "description": "Solve maximum-likelihood kinematically feasible trajectory across ordered/timestamped multi-frame candidates.",
        "inputSchema": {
            "type": "object",
            "required": ["frames"],
            "properties": {
                "frames": {"type": "array", "items": {"type": "object"}},
                "max_speed_mps": {"type": "number"},
                "max_jump_km": {"type": "number"},
            },
        },
    },
]
