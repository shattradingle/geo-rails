"""Turn-0 routing: rare morphology and scene context turned into concrete moves.
The mapping (OSM tag, starter query, first tool) lives here, with the OCR noise
flood demoted beside it, so the intake, prompt and solver rails stay thin.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._ocr_noise import filter_ocr_lines, split_movable_livery

SCENE_CONTEXTS = frozenset({"road_street", "bare_facade", "open_water", "nature_trail", "indoor"})
BARE_FACADE = "bare_facade"
UNKNOWN_SCENE = "unknown"
BARE_FACADE_DIRECTIVE = (
    "bare facade gate ACTIVE (no road in frame): test the wall with dish_analyze, "
    "wall_shadow and facade_sun before any visual lock.")
OCR_EMPTY_DIRECTIVE = (
    "no OCR text on the query: start with sun + overpass_intersect before sat_grid.")
MAX_OVERPAST_TAGS = 6
MAX_SEARCH_QUERIES = 4
MAX_DIRECTIVES = 4
# Two lines per rare label plus a must-do would flood the Turn-0 prompt.
MAX_PROMPT_LINES = 6


@dataclass(frozen=True)
class TypologyRoute:
    """What a rare morphology buys the detective once the probe detects it."""

    overpass_tags: tuple[tuple[str, str], ...]
    seed_queries: tuple[str, ...]
    actions: tuple[str, ...]


TYPOLOGY_ROUTES: Mapping[str, TypologyRoute] = {
    "uk_guided_busway": TypologyRoute(
        (("highway", "bus_guideway"), ("busway", "yes")),
        ("guided busway UK", "Luton Dunstable Cambridgeshire Leigh guided busway"),
        ("overpass_intersect", "web_search", "crop")),
    "volcanic_caldera_lake": TypologyRoute(
        (("natural", "volcano"), ("natural", "water")),
        ("volcanic caldera lake",), ("skyline", "overpass_intersect")),
    "offshore_stilt_house": TypologyRoute(
        (("building", "stilt_house"), ("natural", "coastline")),
        ("offshore stilt houses shallow water Florida Port Richey Stiltsville",),
        ("reverse", "web_search", "overpass_intersect")),
    "seawall_resort_bay": TypologyRoute(
        (("man_made", "breakwater"), ("natural", "beach")),
        ("coastal bay concrete promenade headland resort",),
        ("crop", "reverse", "overpass_intersect")),
    "soviet_panel_apartment": TypologyRoute(
        (("building", "apartments"),),
        ("precast large panel apartment block residential",),
        ("crop", "wall_shadow", "facade_sun")),
    "rocket_launch_gantry": TypologyRoute(
        (("man_made", "gantry"), ("aerospace", "launch_pad")),
        ("historic rocket launch gantry missile range museum",),
        ("crop", "reverse", "web_search")),
    "brick_masonry_facade": TypologyRoute(
        (("building:material", "brick"), ("building", "yes")),
        ("exposed red brick masonry terrace facade",),
        ("crop", "wall_shadow", "facade_sun")),
}


@dataclass(frozen=True)
class Turn0Cues:
    """Cue evidence read at the boundary; junk wire shapes collapse to defaults."""

    scene_context: str = UNKNOWN_SCENE
    typology_labels: tuple[str, ...] = ()


def _strings(raw: object) -> list[str]:
    """Collect the non-empty strings from an untrusted list-ish payload."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    return [item for item in raw if isinstance(item, str) and item]


def parse_turn0_cues(cues_res: Mapping[str, Any] | None) -> Turn0Cues:
    """Read the scene context and typology labels off the cue rail."""
    if not isinstance(cues_res, Mapping):
        return Turn0Cues()
    scene = cues_res.get("scene_context")
    context = scene.get("context") if isinstance(scene, Mapping) else None
    # A label the probe cannot emit is a wire bug, not a scene: treat it as unknown.
    name = context if isinstance(context, str) and context in SCENE_CONTEXTS else UNKNOWN_SCENE
    labels: list[str] = []
    for row in cues_res.get("typology") or ():
        label = row.get("label") if isinstance(row, Mapping) else None
        if isinstance(label, str) and label and label not in labels:
            labels.append(label)
    return Turn0Cues(name, tuple(labels))


def _dedupe(values: Sequence[str], cap: int | None = None) -> list[str]:
    """Order-preserving dedupe; ``cap=None`` keeps every value."""
    return list(dict.fromkeys(values))[:cap]


def build_turn0_routing(
    cues_res: Mapping[str, Any] | None, *, ocr_empty: bool = False,
) -> dict[str, Any]:
    """Turn cue evidence into the OSM tags, starter queries and first moves."""
    cues = parse_turn0_cues(cues_res)
    tags: list[str] = []
    queries: list[str] = []
    actions: list[str] = []
    directives: list[str] = []
    bare = cues.scene_context == BARE_FACADE
    if bare:
        actions.extend(("dish_analyze", "wall_shadow", "facade_sun", "reverse"))
        directives.append(BARE_FACADE_DIRECTIVE)
    for label in cues.typology_labels:
        route = TYPOLOGY_ROUTES.get(label)
        if route is None:
            continue
        tags.extend(f"{key}={value}" for key, value in route.overpass_tags)
        queries.extend(route.seed_queries)
        actions.extend(route.actions)
        tag_text = ", ".join(f"{key}={value}" for key, value in route.overpass_tags)
        directives.append(f"rare morphology {label}: intersect {tag_text} near "
                          f"candidates, then search \"{route.seed_queries[0]}\".")
    if ocr_empty:
        directives.append(OCR_EMPTY_DIRECTIVE)
    return {
        "scene_context": cues.scene_context,
        "bare_facade_gate": bare,
        "typology_labels": list(cues.typology_labels),
        "overpass_tags": _dedupe(tags, MAX_OVERPAST_TAGS),
        "search_queries": _dedupe(queries, MAX_SEARCH_QUERIES),
        "recommended_actions": _dedupe(actions),
        "directives": _dedupe(directives, MAX_DIRECTIVES),
    }


def routing_prompt_lines(intake: Mapping[str, Any] | None) -> list[str]:
    """Render Turn-0 routing as short prompt lines; silent on ordinary street scenes."""
    routing = intake.get("routing") if isinstance(intake, Mapping) else None
    if not isinstance(routing, Mapping):
        return []
    bare = routing.get("bare_facade_gate") is True
    labels = _strings(routing.get("typology_labels"))
    tags = _strings(routing.get("overpass_tags"))
    queries = _strings(routing.get("search_queries"))
    if not (bare or labels or queries):
        return []
    lines = ["Turn-0 ROUTING: bare facade gate ACTIVE (no road in frame)."] if bare else []
    lines.extend(f"Turn-0 ROUTING {name}: {json.dumps(items)}" for name, items in (
        ("rare typology", labels), ("overpass tags", tags), ("search starters", queries),
    ) if items)
    lines.extend("Turn-0 ROUTING must-do: " + text
                 for text in _strings(routing.get("directives"))[:2])
    return lines[:MAX_PROMPT_LINES]


def _queues(texts: Sequence[str]) -> dict[str, list[int]]:
    """Index every occurrence of each text so split output maps back to rows."""
    queues: dict[str, list[int]] = {}
    for index, text in enumerate(texts):
        queues.setdefault(text, []).append(index)
    return queues


def filter_turn0_ocr_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Split OCR rows into usable rows, movable livery rows, and noise dropped.

    Glare and foliage make the decoder emit hundreds of shards that look like
    text, and a foreign lorry's livery reads like a place name; both must leave
    the usable set or the no-text gate never fires.
    """
    candidates = [dict(row) for row in rows if isinstance(row, Mapping)]
    texts = [str(row.get("text") or "") for row in candidates]
    clean, noise = filter_ocr_lines(texts)
    queues = _queues(texts)
    # Popping per text keeps duplicate rows attributed to the right index.
    clean_rows = [candidates[queues[text].pop(0)] for text in clean]
    clean_texts = [str(row.get("text") or "") for row in clean_rows]
    _fixed_texts, movable_texts = split_movable_livery(clean_texts)
    clean_queues = _queues(clean_texts)
    movable_idx = {clean_queues[text].pop(0) for text in movable_texts}
    kept = [row for index, row in enumerate(clean_rows) if index not in movable_idx]
    moved = [row for index, row in enumerate(clean_rows) if index in movable_idx]
    return kept, moved, len(noise)
