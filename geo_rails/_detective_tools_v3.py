"""Detective tool handlers for ShadowFinder, alignment ray-ellipse, standards, codes & pier spacing."""

from __future__ import annotations

from typing import Any

from . import indoor_clues, photogrammetry, ray_intersect, shadow_finder
from ._detective_tools_base import (
    ToolContext,
    ToolResult,
    _number,
    _text,
    resolve_image,
    upsert_candidate,
)

ACTIONS = frozenset(
    {"shadow_finder", "ray_intersect", "standards_filter", "decode_codes", "pier_spacing"}
)


def _run_shadow_finder(raw: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    res = shadow_finder.find_shadow_bands(
        _text(raw, "date_iso"),
        _text(raw, "time_hhmm"),
        object_height=None if raw.get("object_height") is None else _number(raw, "object_height", lo=0.01),
        shadow_length=None if raw.get("shadow_length") is None else _number(raw, "shadow_length", lo=0.01),
        sun_altitude_deg=None if raw.get("sun_altitude_deg") is None else _number(raw, "sun_altitude_deg", lo=0.1, hi=89.9),
        shadow_bearing_deg=None if raw.get("shadow_bearing_deg") is None else _number(raw, "shadow_bearing_deg", lo=0.0, hi=360.0),
        time_mode=str(raw.get("time_mode") or "utc"),
        step_deg=_number(raw, "step_deg", lo=0.5, hi=10.0, default=2.0),
        alt_tol_deg=_number(raw, "alt_tol_deg", lo=0.2, hi=20.0, default=3.0),
    )
    slim = {**res, "top_cells": res["top_cells"][:12]}
    return ToolResult("shadow_finder", res["match_count"] > 0, slim)


def _run_ray_intersect(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    rays = raw.get("rays")
    if not isinstance(rays, list):
        raise TypeError("rays must be a list of ray objects")
    solved = ray_intersect.intersect_alignment_rays(
        rays, sigma_bearing_deg=_number(raw, "sigma_bearing_deg", lo=0.05, hi=10.0, default=0.5)
    )
    cid = upsert_candidate(
        ctx.board,
        f"ray_intersect ({solved['ray_count']} rays)",
        float(solved["lat"]),
        float(solved["lon"]),
        f"ray_intersect rms={solved['rms_residual_m']}m r80={solved['error_radius_80_m']}m",
        str(raw.get("candidate_id") or ""),
    )
    return ToolResult("ray_intersect", True, {"candidate_id": cid, **solved})


def _run_standards_filter(raw: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    matches = indoor_clues.filter_countries_by_standards(
        plug=raw.get("plug"),
        voltage=None if raw.get("voltage") is None else int(raw["voltage"]),
        frequency_hz=None if raw.get("frequency_hz") is None else int(raw["frequency_hz"]),
        drive_side=raw.get("drive_side"),
        currency=raw.get("currency"),
        emergency=raw.get("emergency"),
        dial_code=raw.get("dial_code"),
    )
    return ToolResult(
        "standards_filter",
        bool(matches),
        {"count": len(matches), "iso2": [m["iso2"] for m in matches], "matches": matches[:20]},
    )


def _run_decode_codes(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if raw.get("payload"):
        codes = [indoor_clues.interpret_code_payload(str(raw["payload"]))]
    else:
        img = resolve_image(str(raw.get("image") or "query"), ctx)
        codes = indoor_clues.decode_codes_from_image(img)
    return ToolResult("decode_codes", bool(codes), {"count": len(codes), "codes": codes})


def _run_pier_spacing(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    line = raw.get("line_latlon")
    cols = raw.get("pier_cols_px")
    if not isinstance(line, list) or not isinstance(cols, list):
        raise TypeError("line_latlon and pier_cols_px must be lists")
    width = int(raw.get("img_width_px") or ctx.image_size[0])
    anchor = raw.get("anchor_latlon")
    solved = photogrammetry.solve_camera_from_spacing(
        [(float(p[0]), float(p[1])) for p in line],
        [float(c) for c in cols],
        width,
        hfov_candidates=tuple(float(f) for f in (raw.get("hfov_candidates") or (60.0,))),
        spacing_m=None if raw.get("spacing_m") is None else float(raw["spacing_m"]),
        anchor_latlon=None if anchor is None else (float(anchor[0]), float(anchor[1])),
        anchor_index=int(raw.get("anchor_index") or 0),
    )
    cid = upsert_candidate(
        ctx.board,
        f"pier_spacing ({solved['pier_count']} piers)",
        float(solved["lat"]),
        float(solved["lon"]),
        f"pier_spacing spacing={solved['estimated_spacing_m']}m cv={solved['spacing_cv']}",
        str(raw.get("candidate_id") or ""),
    )
    return ToolResult("pier_spacing", True, {"candidate_id": cid, **solved})


_HANDLERS = {
    "shadow_finder": _run_shadow_finder,
    "ray_intersect": _run_ray_intersect,
    "standards_filter": _run_standards_filter,
    "decode_codes": _run_decode_codes,
    "pier_spacing": _run_pier_spacing,
}


def run(action: str, raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    return _HANDLERS[action](raw, ctx)
