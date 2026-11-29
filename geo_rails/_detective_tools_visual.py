"""Street-view and visual-match tools, including contact sheets for the LLM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from . import geo_math, match, street_api
from ._detective_tools_base import (
    ToolContext,
    ToolResult,
    _integer,
    _number,
    _str_list,
    _text,
    resolve_image,
    upsert_candidate,
)

ACTIONS = frozenset({"street", "match"})
STREET_REUSE_M = 25.0
STREET_NEXT_HINT = (
    "Call match with these candidate_images to verify geometrically before "
    "fetching more street views."
)
STREET_REUSE_HINT = (
    "Street views already fetched here — call match with these candidate_images "
    "(or crop the building/sign background as query_image) instead of "
    "re-fetching street views."
)


@dataclass(frozen=True)
class StreetArgs:
    lat: float
    lon: float
    radius_m: float
    max_views: int
    candidate_id: str


@dataclass(frozen=True)
class MatchArgs:
    query_image: str
    candidate_images: tuple[str, ...]
    candidate_id: str
    timeout: float


def parse_street(raw: dict[str, Any]) -> StreetArgs:
    cand = raw.get("candidate_id")
    if cand is not None and not isinstance(cand, str):
        raise ValueError("candidate_id must be text")
    return StreetArgs(_number(raw, "lat", lo=-90, hi=90),
                      _number(raw, "lon", lo=-180, hi=180),
                      _number(raw, "radius_m", lo=5.0, hi=500.0, default=120.0),
                      _integer(raw, "max_views", lo=1, hi=12, default=6),
                      cand.strip() if isinstance(cand, str) else "")


def parse_match(raw: dict[str, Any]) -> MatchArgs:
    images = tuple(_str_list(raw, "candidate_images"))
    if not images:
        raise ValueError("candidate_images must not be empty")
    timeout = _number(raw, "timeout", lo=1.0, hi=900.0, default=120.0)
    return MatchArgs(_text(raw, "query_image", "query"), images,
                     _text(raw, "candidate_id"), timeout)


def _candidate_near(ctx: ToolContext, lat: float, lon: float) -> str:
    best = None
    for cand in ctx.board.candidates.values():
        if cand.status == "excluded":
            continue
        distance = abs(cand.lat - lat) + abs(cand.lon - lon)
        if distance < 0.002 and (best is None or distance < best[0]):
            best = (distance, cand.id)
    return best[1] if best else ""


def contact_sheet(paths: list[Path], dest: Path, cols: int = 2,
                  rows: int = 3) -> Path:
    if not paths:
        raise ValueError("contact sheet needs at least one image")
    tile_w, tile_h = 480, 320
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths[: cols * rows]):
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((tile_w - 8, tile_h - 24), Image.Resampling.LANCZOS)
        col, row = index % cols, index // cols
        sheet.paste(image, (col * tile_w + 4, row * tile_h + 4))
        draw.text((col * tile_w + 6, row * tile_h + tile_h - 18),
                  f"{index + 1}: {path.name}", fill=(230, 230, 235))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, format="PNG")
    return dest


def _cached_street(ctx: ToolContext, lat: float, lon: float) -> list[str] | None:
    # A repeat fetch within 25m burned five turns on P9 without ever matching.
    for old_lat, old_lon, paths in ctx.street_history:
        if paths and geo_math.distance_m(lat, lon, old_lat, old_lon) <= STREET_REUSE_M:
            return paths
    return None


def run_street(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_street(raw)
    cid = args.candidate_id or _candidate_near(ctx, args.lat, args.lon)
    cached = _cached_street(ctx, args.lat, args.lon)
    if cached:
        return ToolResult("street", True, {
            "candidate_id": cid, "view_paths": cached, "count": len(cached),
            "reused_cache": True, "hint": STREET_REUSE_HINT,
            "next_hint": STREET_REUSE_HINT}, (cached[0],))
    out_dir = ctx.out_dir / "street"
    views = street_api.fetch_street_views(
        args.lat, args.lon, out_dir,
        headings=(0, 60, 120, 180, 240, 300), radius_m=args.radius_m)
    usable = [Path(v["path"]) for v in views
              if v["status"] == "ok" and Path(v["path"]).is_file()]
    artifact: Path | None = None
    if usable:
        artifact = contact_sheet(usable[: args.max_views],
                                 ctx.out_dir / "street_contact_sheet.png")
        ctx.street_history.append(
            (args.lat, args.lon, [str(path) for path in usable]))
    if not cid:
        cid = upsert_candidate(ctx.board, f"street {args.lat:.5f},{args.lon:.5f}",
                               args.lat, args.lon, "street views fetched")
    if artifact and cid in ctx.board.candidates:
        ctx.board.record_evidence(cid, "street_views", float(len(usable)),
                                  str(artifact), f"{len(usable)} views inspected")
    slim = [{k: v[k] for k in ("source", "path", "lat", "lon", "heading", "status")}
            for v in views[: args.max_views]]
    payload: dict[str, Any] = {
        "candidate_id": cid, "views": slim, "count": len(views),
        "view_paths": [str(path) for path in usable[: args.max_views]]}
    if usable:
        payload["next_hint"] = STREET_NEXT_HINT
    return ToolResult("street", bool(views), payload,
                      (str(artifact),) if artifact else ())


def _trim_ranking(ranking: list[dict[str, object]]) -> list[dict[str, object]]:
    keep = ("path", "dinov2_sim", "inliers", "combined_score", "decision",
            "error", "geometry_error")
    trimmed = []
    for row in ranking[:6]:
        trimmed.append({key: row.get(key) for key in keep if key in row})
    return trimmed


SELF_MATCH_ERROR = (
    "query_image must be the original query photo or a crop from crops/, "
    "not a fetched street/sat image"
)


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _query_rejection(query: Path, candidates: list[Path],
                     ctx: ToolContext) -> str | None:
    """Reject a query that is a candidate or a fetched view, which self-matches."""
    query = query.resolve()
    crops = (ctx.out_dir / "crops").resolve()
    fetched = ((ctx.out_dir / "street").resolve(), (ctx.out_dir / "sat").resolve())
    if any(_under(query, root) for root in fetched):
        return SELF_MATCH_ERROR
    if query in candidates:
        return SELF_MATCH_ERROR
    # The original photo is allowed wherever prepare_media stored it.
    if query != ctx.query_image.resolve() and not _under(query, crops):
        return SELF_MATCH_ERROR
    return None


def run_match(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_match(raw)
    query = resolve_image(args.query_image, ctx).resolve()
    images = [str(resolve_image(path, ctx).resolve())
              for path in args.candidate_images]
    rejection = _query_rejection(query, [Path(image) for image in images], ctx)
    if rejection:
        return ToolResult("match", False, {"error": rejection}, ())
    ranking = match.rank_candidates(query, images, timeout=args.timeout)
    top = ranking[0]
    inliers = int(top.get("inliers") or 0)
    decision = str(top.get("decision") or "ABSTAIN")
    artifact = str(top.get("path") or images[0])
    if args.candidate_id in ctx.board.candidates:
        ctx.board.record_evidence(args.candidate_id, "match_inliers", float(inliers),
                                  artifact, f"match decision {decision}")
        similarity = float(top.get("dinov2_sim") or 0.0)
        ctx.board.record_evidence(args.candidate_id, "match_vpr_similarity",
                                  similarity, artifact,
                                  "semantic similarity")
    return ToolResult("match", decision != "ABSTAIN", {
        "candidate_id": args.candidate_id, "decision": decision,
        "inliers": inliers, "score": top.get("combined_score"),
        "ranking": _trim_ranking(ranking)}, (artifact,))


def run(action: str, raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if action == "street":
        return run_street(raw, ctx)
    if action == "match":
        return run_match(raw, ctx)
    raise ValueError(f"unknown visual action: {action!r}")
