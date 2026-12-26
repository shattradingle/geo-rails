"""Prompts and compact state rendering for the detective loop.

The prompt is deliberately procedural: decompose the photo, tighten crops, name
text, then verify a coordinate with street imagery.  The hard proof gate lives in
code, not in the prompt, so an eager model cannot talk its way to CONFIRMED.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._detective_gate import _has_decision_match
from ._detective_tools_base import PHYSICS_GATE_TOOLS
from ._prompt_provenance import UNGROUNDED_HINT, candidate_row, ungrounded_top
from ._turn0_routing import routing_prompt_lines
from .board import Board

TOOLS = {
    "crop": '{"box":[x1,y1,x2,y2],"label":"street_sign","image":"query","rotate_deg":90}',
    "ocr": '{"image":"query","city_hint":"...","country_hint":"..."}',
    "nominatim": '{"query":"Princelet Street, London","countrycodes":"gb","limit":5}',
    "web_search": '{"query":"\\"COLD\\" \\"Princelet Street\\" London","max_results":6}',
    "meta_lookup": '{"category":"bollards","keywords":"baltic two white bands","countries":["LT","LV","EE"],"limit":8}',
    "reverse": '{"image":"<crop_or_query>"}',
    "plonk": '{"image":"query","num_samples":64}',
    "geoclip": '{"image":"query","top_k":5}',
    "overpass_ring": '{"lat":54.6,"lon":25.2,"min_km":8,"max_km":14,"query_tags":["building=warehouse"]}',
    "overpass_intersect": '{"anchor_lat":54.6,"anchor_lon":25.2,"features":["building=industrial|warehouse","landuse=forest|natural=wood"],"within_m":200,"min_km":8,"max_km":14,"exclude":["highway=primary"]}',
    "sat_grid": '{"lat":54.6,"lon":25.2,"radius_m":2500,"grid_size":4}',
    "sat_scan": '{"lat":54.6,"lon":25.2,"radius_m":1500,"prompts":["white warehouse"],"zoom":17}',
    "skyline": '{"lat":54.6,"lon":25.2,"radius_km":30}',
    "sun": '{"lat":54.6,"lon":25.2,"timestamp_utc":"2024-06-01T12:00:00Z"}',
    "street": '{"lat":54.6,"lon":25.2,"radius_m":120,"max_views":6}',
    "street_walk": '{"lat":54.6,"lon":25.2,"bearing_deg":90,"steps":3,"step_m":30}',
    "offstreet": '{"lat":51.51,"lon":-0.128,"radius_m":200,"pitch":-12,"sources":["lookaround","geograph","commons","wikidata"]}',
    "planning_photos": '{"lat":51.51,"lon":-0.128,"radius_m":250,"keywords":["rear","courtyard","elevation"]}',
    "structural_narrow": '{"lat":51.51,"lon":-0.128,"radius_m":350,"keywords":["red brick","cornice"],"asset_ref":"...","pin_top":3}',
    "oblique_aerial": '{"lat":51.51,"lon":-0.128,"zoom":19}',
    "gsv_history": '{"lat":51.51,"lon":-0.128,"max_dates":2,"prefer_winter":true,"pitch":-12}',
    "lidar_skyline": '{"lat":51.51,"lon":-0.128,"half_size_m":65,"image":"query"}',
    "multi_frame_fuse": '{"frames":[{"frame_id":"f1","timestamp_s":0,"candidates":[...]}],"pin_top":2}',
    "audio_night_cues": '{"image":"query","media_path":"optional_video.mp4"}',
    "doc_exhaust": '{"lat":51.51,"lon":-0.128,"radius_m":300}',
    "rectify_crop": '{"image":"query"}',
    "shadow_finder": '{"date_iso":"2024-06-21","time_hhmm":"14:30","sun_altitude_deg":52.0,"shadow_bearing_deg":15.0}',
    "ray_intersect": '{"rays":[{"name":"mast","px":900,"py":220,"lat":54.6,"lon":25.2}]}',
    "standards_filter": '{"plug":"G","voltage":230,"drive_side":"left","currency":"GBP"}',
    "decode_codes": '{"image":"query"}',
    "pier_spacing": '{"line_latlon":[[51.5,-0.1],[51.501,-0.1]],"pier_cols_px":[120,300,520]}',
    "forensics": '{"image":"query"}',
    "celestial": '{"date_iso":"2024-06-21","lat":51.5,"lon":-0.1,"time_utc":"22:30"}',
    "wayback": '{"lat":51.5,"lon":-0.1,"zoom":17,"count":3}',
    "geo_rerank": '{"sigma_km":25.0,"eps_m":500.0}',
    "match": '{"query_image":"query","candidate_id":"h01"}',
    "pose": '{"landmarks":[{"name":"tower","px":100,"py":200,"lat":54.6,"lon":25.2,"elev_m":30}]}',
    "dish_analyze": '{"lat":56.84,"lon":60.61,"dish_side":"right","wall_normal_deg":188.1}',
    "wall_shadow": '{"lat":56.84,"lon":60.61,"date":"2025-04-23","wall_normal_deg":188.1,"dx_right_ratio":0.18,"dy_down_ratio":1.0}',
    "facade_sun": '{"lat":56.84,"lon":60.61,"radius_m":250,"sun_az_deg":180,"sun_el_deg":30,"target_normals":[[150,210]]}',
    "triangulate": '{"rays":[{"name":"mast","px":900,"py":220,"lat":54.6,"lon":25.2},{"name":"hall","px":300,"py":410,"lat":54.61,"lon":25.19}]}',
    "exclude": '{"candidate_id":"h01","reason":"wrong roofline","artifact":"...","covers":"..."}',
    "add_hypothesis": '{"lat":54.6,"lon":25.2,"label":"...","evidence":"..."}',
    "finish": '{"candidate_id":"h01","summary":"...","proposed_tier":"CONFIRMED"}',
}

TOOL_HELP = "\n".join(f"- {name}: {shape}" for name, shape in TOOLS.items())

_SYSTEM_PROMPT_BODY = """You are a meticulous OSINT geolocation detective.
Ignore people, selfies, TikTok/Instagram lyric overlays and UI chrome. Anchor on
physical evidence: street signs, plates, shop names, architecture, towers, foliage,
road markings, sun and shadows, terrain.

Work in short loops. Each reply MUST be one JSON object:
{{"thought": "one concise sentence", "action": "tool_name", "args": {{...}}}}
Use one action per turn by default. To run 2-3 independent lookups at once, emit
ONLY `{{"thought": "...", "actions": [{{"action": "...", "args": {{...}}}}, ...]}}`
(never set `"action": "actions"`).
Prefer tight crops before guessing places. Use at most 2 crops before querying
geo/spatial tools; do not spend the run cropping. Reserve the final turn for
finish instead of hitting the step cap.
A crop/satellite/street contact sheet becomes an image you can inspect next turn.

Tools (args shapes):
{tool_help}

"""

_SYSTEM_PROMPT_RULES = """Rules:
- Context-first: when context names candidate cities/regions and the photo shows a
  distinctive landmark (TV tower, bridge, stadium, sign), test those regions FIRST
  via nominatim + overpass_intersect + sat_grid + skyline before chasing global
  plonk/geoclip hotspots in unrelated countries. Prefer sat_grid over CPU
  sat_scan for visual aerial scouting; zoom into a labeled cell (e.g. C2) next.
  overpass_intersect chains 2-3 OSM features (list; merge options with '|');
  optional exclude subtracts features the frame proves are absent.
- Rotated or upside-down signage: crop accepts rotate_deg 90/180/270 so OCR reads
  the text upright instead of guessing from a sideways box.
- Walk the block: if a street view is 20-70 m from the exact door, use street_walk
  along the facade bearing instead of re-fetching the same pano.
- Match after street: once street returns views near a candidate, immediately call
  match with that candidate_id (candidate_images can be omitted to auto-use
  fetched views). ALWAYS pass query_image as "query" (or a crops/ path) — NEVER
  pass a fetched street/sat image as query_image.
  On rural images, use nominatim + meta_lookup with valid categories.
- Exact/near-duplicate copy matches (same_image_match: true) are copy provenance,
  NOT independent cross-view geometric proof; do not treat them as CONFIRMED.
- Off-road vista with 2-3 landmark bearings: call triangulate, then sat_grid on the
  returned point. A 2-3 ray fix can never grant CONFIRMED on its own.
- Off-street / courtyard wall: when street returns empty or skips pedestrian alleys,
  mews, or rear service yards, use offstreet (Apple Look Around backpacks, Geograph,
  Commons, Wikidata), planning_photos (UK council rear-elevation PDFs), oblique_aerial
  (z19/Bird's Eye courtyards), or structural_narrow (NHLE fabric + OSM courtyards +
  lamppost/post-box asset refs) before giving up on the area.
- Bare brick/wall guesses are hypotheses, not locks: a wall normal, the dish side
  or a shadow slope must be tested (dish_analyze, wall_shadow, facade_sun) before
  a visual lock or finish leans on architecture alone.
- Cross-check geometry with independent visible text and a named map result.
  A single geometric lock alone supports RING. Reserve a turn for finish.
- CONFIRMED requires a verified cross-view match or a pose solved from at least
  four distinct landmarks with <=50 m error. Also obtain high-confidence query
  OCR matching the mapped name at this candidate. Test competing locations.
- If evidence only narrows a region, propose RING. If unsure, ABSTAIN.
- Do not repeat a failed call. Exclude dead candidates with a real artifact.
- A board row tagged grounded:false is a bare guess. Call a retrieval tool (street,
  match, overpass_intersect, nominatim, sat_scan) before any finish leans on it.
- Finish as soon as the strongest candidate is verified, or the budget is spent.
"""

SYSTEM_PROMPT = _SYSTEM_PROMPT_BODY.format(tool_help=TOOL_HELP) + _SYSTEM_PROMPT_RULES


def build_system_prompt(allowed_tools: frozenset[str] | set[str] | None = None) -> str:
    """Render the system prompt showing only enabled tool schemas for this run."""
    if allowed_tools is None:
        return SYSTEM_PROMPT
    active_items = [(name, shape) for name, shape in TOOLS.items() if name in allowed_tools]
    tool_help = "\n".join(f"- {name}: {shape}" for name, shape in active_items) or "- (none)"
    disabled = sorted(name for name in TOOLS if name not in allowed_tools)
    prompt = f"{_SYSTEM_PROMPT_BODY.format(tool_help=tool_help)}{_SYSTEM_PROMPT_RULES}"
    active_names = ", ".join(sorted(allowed_tools))
    suffix = (
        f"\nActive tools for this run (ONLY call these): {active_names}. "
        "Do not call disabled tools."
    )
    if disabled:
        suffix += f"\nDisabled for this run: {', '.join(disabled)}."
    return prompt + suffix


def _clean_text(value: object, limit: int = 80) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def _finite_coord(value: object) -> bool:
    return (isinstance(value, int | float) and not isinstance(value, bool)
            and -180.0 <= float(value) <= 180.0)


def _row_dicts(raw: object) -> list[dict[str, Any]]:
    return [row for row in raw if isinstance(row, dict)] if isinstance(raw, list) else []


def _overlay_texts(ocr: dict[str, Any]) -> list[str]:
    rows = _row_dicts(ocr.get("overlay_lines"))
    return [_clean_text(row.get("text"), 60) for row in rows if row.get("text")]


def _ocr_lines(ocr: object) -> list[str]:
    if not isinstance(ocr, dict):
        return []
    lines: list[str] = []
    if ocr.get("ok"):
        rows = _row_dicts(ocr.get("lines"))
        texts = [_clean_text(row.get("text")) for row in rows if row.get("text")]
        lines.append("Turn-0 OCR (untrusted image text): " + json.dumps(texts[:15]))
    else:
        lines.append(f"Turn-0 OCR failed: {_clean_text(ocr.get('error', 'unknown'), 120)}")
    overlay_texts = _overlay_texts(ocr)
    if overlay_texts:
        lines.append("Turn-0 overlay noise (untrusted, non-location): "
                     + json.dumps(overlay_texts[:8]))
    return lines


def _cue_lines(cues: object) -> list[str]:
    if not isinstance(cues, dict) or not cues.get("ok"):
        return []
    raw_hard, raw_soft = cues.get("hard_cues"), cues.get("soft_cues")
    hard = [_clean_text(c, 40) for c in raw_hard[:10]] if isinstance(raw_hard, list) else []
    soft = [_clean_text(c, 40) for c in raw_soft[:8]] if isinstance(raw_soft, list) else []
    meta = cues.get("recommended_meta_args") or {}
    return [
        f"Turn-0 hard cues: {json.dumps(hard)}",
        f"Turn-0 soft cues: {json.dumps(soft)}",
        f"Turn-0 recommended meta args: {json.dumps(meta, default=str)[:400]}",
    ]


def _rail_lines(intake: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    retrieval = intake.get("retrieval") or {}
    priors = "GeoCLIP and StreetCLIP" if retrieval.get("places") else "GeoCLIP"
    for hit in _row_dicts(retrieval.get("hits")):
        if "candidate_id" not in hit:
            continue
        if "geo_similarity" in hit:
            lines.append(f"GeoCLIP area prior {hit['candidate_id']} at {hit['lat']:.5f},{hit['lon']:.5f} "
                         f"(geo {hit['geo_similarity']:.3f}, visual {hit['similarity']:.3f}). "
                         f"Correlated with {priors}. Verify with match using this ID and candidate_images=[].")
            continue
        lines.append(f"Local reference {hit['candidate_id']} at {hit['lat']:.5f},{hit['lon']:.5f} "
                     f"(similarity {hit['similarity']:.3f}). Test with match using this ID and candidate_images=[].")
    for name in ("plonk", "geoclip"):
        rail = intake.get(name)
        if not isinstance(rail, dict) or not rail.get("ok"):
            continue
        spots = _row_dicts(rail.get("hotspots"))
        rendered = [f"{float(s['lat']):.3f},{float(s['lon']):.3f}" for s in spots[:3]
                    if _finite_coord(s.get("lat")) and _finite_coord(s.get("lon"))]
        if rendered:
            lines.append(f"Turn-0 {name} top: " + " | ".join(rendered))
    geo = intake.get("geoclip")
    for label, rows in (
        ("Local references (verify by ID with match and candidate_images=[])", retrieval.get("alternatives")),
        ("GeoCLIP alternatives (same prior, verify independently)",
         geo.get("gallery_points") if isinstance(geo, dict) and geo.get("ok") else None),
    ):
        points = [f"{p['candidate_id']} {p['lat']:.5f},{p['lon']:.5f}"
                  for p in _row_dicts(rows)[:5]
                  if p.get("candidate_id") and _finite_coord(p.get("lat")) and _finite_coord(p.get("lon"))]
        if points:
            lines.append(f"{label}: " + " | ".join(points))
    return lines


def _meta_lines(meta_rail: object) -> list[str]:
    if not isinstance(meta_rail, dict) or not meta_rail.get("ok"):
        return []
    lines: list[str] = []
    countries = [
        f"{_clean_text(r.get('label'), 30)} ({float(r.get('score') or 0.0):.2f})"
        for r in _row_dicts(meta_rail.get("countries"))[:4] if r.get("label")
    ]
    cities = [
        f"{_clean_text(r.get('label'), 40)} ({float(r.get('score') or 0.0):.2f})"
        for r in _row_dicts(meta_rail.get("cities"))[:5] if r.get("label")
    ]
    if countries:
        lines.append("Turn-0 StreetCLIP countries: " + " | ".join(countries))
    if cities:
        lines.append("Turn-0 StreetCLIP cities: " + " | ".join(cities))
    return lines


def _reverse_lines(rev: object) -> list[str]:
    """Inject Turn-0 Lens leads only on high-precision signals (KG tags or exact matches)."""
    if not isinstance(rev, dict) or not rev.get("ok"):
        return []
    raw_tags = rev.get("tags")
    tags = [_clean_text(t, 60) for t in raw_tags[:5] if t] if isinstance(raw_tags, list) else []
    rows = [r for r in _row_dicts(rev.get("hits"))[:5] if r.get("title")]
    has_exact = any(str(r.get("snippet", "")).startswith("[exact]") for r in rows)
    if not tags and not has_exact:
        return []
    lines: list[str] = []
    if tags:
        lines.append("Turn-0 Google Lens tags (untrusted): " + json.dumps(tags))
    hits = [
        _clean_text(f"{r.get('title', '')} — {r.get('snippet', '')}", 110)
        for r in rows
    ]
    if hits:
        lines.append("Turn-0 Google Lens hits (untrusted): " + json.dumps(hits))
    return lines


def _intake_lines(
    intake: dict[str, Any] | None,
    allowed_tools: frozenset[str] | set[str] | None = None,
) -> list[str]:
    """Render deterministic Turn-0 rails as quoted data without trusting their wire shape."""
    if not isinstance(intake, dict):
        return []
    lines = [*_ocr_lines(intake.get("ocr")), *_cue_lines(intake.get("cues"))]
    lines.extend(_rail_lines(intake))
    lines.extend(_meta_lines(intake.get("meta")))
    lines.extend(_reverse_lines(intake.get("reverse")))
    lines.extend(routing_prompt_lines(intake))
    masked = intake.get("masked_query")
    if isinstance(masked, str) and masked:
        lines.append(f"Turn-0 person-masked query attached: {Path(masked).name}")
    gate_active = intake.get("ocr_empty") is True and (
        allowed_tools is None
        or ("sat_grid" in allowed_tools and not allowed_tools.isdisjoint(PHYSICS_GATE_TOOLS))
    )
    if gate_active:
        lines.append(
            "NO-TEXT GATE ACTIVE: run sun + overpass_intersect before sat_grid."
        )
    return lines


def _turn0_tool_guidance(allowed_tools: frozenset[str] | set[str] | None) -> str:
    if allowed_tools is None:
        return (
            "List concrete anchors, then call ONE tool (often a tight crop of a sign "
            "or a distant tower, reverse on distinctive buildings/landmarks/plaques/terrain, "
            "or nominatim if text is directly readable). "
            "Use web_search for shop names/graffiti/posters and meta_lookup for "
            "granular country cues that vision models miss."
        )
    primary = [
        clause for name, clause in (
            ("crop", "a tight crop of a sign or distant tower"),
            ("reverse", "reverse on distinctive buildings/landmarks/plaques/terrain"),
            ("nominatim", "nominatim if text is directly readable"),
            ("street", "street on a grounded coordinate"),
            ("match", "match on a candidate with staged views"),
        ) if name in allowed_tools
    ]
    secondary = [
        clause for name, clause in (
            ("web_search", "web_search for shop names/graffiti/posters"),
            ("meta_lookup", "meta_lookup for granular country cues that vision models miss"),
        ) if name in allowed_tools
    ]
    lead = (
        f"List concrete anchors, then call ONE enabled tool (e.g. {', '.join(primary)})."
        if primary else "List concrete anchors, then call ONE enabled tool."
    )
    return f"{lead} Use {' and '.join(secondary)}." if secondary else lead


def initial_text(
    context: str | None,
    media: dict[str, Any],
    intake: dict[str, Any] | None = None,
    allowed_tools: frozenset[str] | set[str] | None = None,
) -> str:
    lines = ["Turn 0: visually decompose the attached photo."]
    lines.append(
        "Rainbolt checklist (fastest eliminators first): driving side -> sun and "
        "shadow direction -> bollards and utility poles -> road-line colour and "
        "dash pattern -> plates and script -> vegetation and architecture/roofs."
    )
    if media.get("kind") == "video":
        lines.append(
            f"Video frames: {media.get('frames_seen', 0)}; a contact sheet is attached."
        )
    lines.append(_turn0_tool_guidance(allowed_tools))
    if context:
        lines.append(f"User context: {context}")
    lines.extend(_intake_lines(intake, allowed_tools=allowed_tools))
    return "\n".join(lines)


def _board_sort_key(c: Any) -> tuple[int, int, int, int, float, int, float]:
    notes = " ".join(str(ev.get("note") if isinstance(ev, dict) else ev).lower() for ev in c.evidence)
    has_pass = int(_has_decision_match(c))
    rejected_only = int(not has_pass and ("match decision abstain" in notes or "same_image_copy" in notes))
    eff_inliers = c.inliers if not rejected_only else 0
    return (
        int(c.status == "confirmed"),
        has_pass,
        1 - rejected_only,
        eff_inliers,
        c.vpr_sim if not rejected_only else 0.0,
        int(not c.id.startswith("p")),
        c.probability_share,
    )


def board_state(
    board: Board,
    candidate_views: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    active = [c for c in board.candidates.values() if c.status != "excluded"]
    active.sort(key=_board_sort_key, reverse=True)
    excluded = [c for c in board.candidates.values() if c.status == "excluded"]
    rows = []
    for cand in active[:8]:
        row = candidate_row(cand)
        if candidate_views is not None:
            row["staged_views"] = sum(1 for p in candidate_views.get(cand.id, ()) if Path(p).is_file())
        rows.append(row)
    return {
        "active": rows,
        "ungrounded_top": ungrounded_top(rows),
        "excluded": [
            {"id": c.id, "reason": c.excluded_reason} for c in excluded[:8]
        ],
    }


def turn_text(
    board: Board,
    step: int,
    remaining: int,
    history: Sequence[dict[str, Any]],
    last_result: dict[str, Any] | None,
    no_text_pending: bool = False,
    blocked_tools: Sequence[str] = (),
    candidate_views: Mapping[str, Sequence[str]] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "turn": step,
        "budget_remaining": remaining,
        "board": board_state(board, candidate_views=candidate_views),
        "recent_actions": list(history[-3:]),
        "last_tool_result": last_result,
    }
    if payload["board"].get("ungrounded_top"):
        payload["provenance_gate"] = "top candidate is ungrounded; verify before finish"
    if blocked_tools:
        payload["do_not_call_exhausted"] = list(blocked_tools)
    text = (
        "Continue the investigation. Current state JSON:\n"
        + json.dumps(payload, default=str)[:8000]
    )
    if remaining == 1:
        return text
    text += "\nReply with one JSON action or a batch within the remaining action budget."
    if no_text_pending:
        text += (
            "\nNO-TEXT GATE STILL ACTIVE: call sun or overpass_intersect before "
            "sat_grid; OCR on the query found no text."
        )
    if blocked_tools:
        text += f"\nEXHAUSTED (do NOT call): {', '.join(blocked_tools)}."
    if payload["board"].get("ungrounded_top"):
        text += UNGROUNDED_HINT
    return text


def compact_result(result: dict[str, Any]) -> dict[str, Any]:
    """Trim heavy tool payloads before passing them back to the model."""
    keep = (
        "ok", "action", "error", "candidates", "decision", "inliers", "score",
        "views", "view_paths", "artifact_image", "lines", "hotspots",
        "cells", "profile", "hits", "registered", "results", "entries",
        "engines", "tier", "solved", "check", "count", "hint", "next_hint",
        "candidate_id", "lat", "lon", "escalated", "stage1_inliers",
        "escalation_note", "proposed_tier", "reused_cache",
        "errors", "applications_checked", "pinned_ids", "mode", "earth_3d_url",
        "sky_view_factor", "canyon_class", "sightlines", "clusters", "night_sky",
        "audio", "rectified", "tilt_deg", "path", "match", "mean_obstruction_deg",
        "max_obstruction_deg", "ground_elev_m", "reason", "before_dev_deg",
        "after_dev_deg", "valid_frac", "same_image_match", "same_image_reason",
        "categories", "invalid_category",
    )
    trimmed = {key: result[key] for key in keep if key in result}
    trimmed["artifact_image"] = result.get("artifact_image")
    return trimmed
