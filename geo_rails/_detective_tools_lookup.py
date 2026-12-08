"""Lookup and image tools: crop, OCR, Nominatim, reverse search, global priors."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import requests
from PIL import Image, ImageOps

from . import ocr_anchor
from ._detective_tools_base import (
    ToolContext,
    ToolError,
    ToolResult,
    _integer,
    _text,
    next_id,
    normalize_crop_box,
    resolve_image,
    upsert_candidate,
)


@dataclass(frozen=True)
class CropArgs:
    box: tuple[float, float, float, float]
    label: str
    image: str


@dataclass(frozen=True)
class OcrArgs:
    image: str
    city_hint: str
    country_hint: str


@dataclass(frozen=True)
class NominatimArgs:
    query: str
    countrycodes: str
    limit: int


@dataclass(frozen=True)
class ImageArgs:
    image: str


@dataclass(frozen=True)
class PriorArgs:
    image: str
    top_k: int
    num_samples: int


@dataclass(frozen=True)
class WebSearchArgs:
    query: str
    max_results: int


@dataclass(frozen=True)
class MetaLookupArgs:
    category: str | None
    keywords: str
    countries: tuple[str, ...]
    limit: int


@dataclass(frozen=True)
class NominatimHit:
    lat: float
    lon: float
    display_name: str
    country_code: str


def parse_crop(raw: dict[str, Any]) -> CropArgs:
    box = raw.get("box")
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError("box must be [x1,y1,x2,y2] normalized")
    values = tuple(float(v) for v in box)
    x1, y1, x2, y2 = values
    # Pixel and 0-1000 boxes are normalized in run_crop once image dims exist.
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"crop box must be ordered: {values}")
    return CropArgs((x1, y1, x2, y2), _text(raw, "label", "crop"),
                    _text(raw, "image", "query"))


def parse_ocr(raw: dict[str, Any]) -> OcrArgs:
    return OcrArgs(_text(raw, "image", "query"), str(raw.get("city_hint") or ""),
                   str(raw.get("country_hint") or ""))


def parse_nominatim(raw: dict[str, Any]) -> NominatimArgs:
    codes = str(raw.get("countrycodes") or "").lower()
    if codes and not re.fullmatch(r"[a-z]{2}(,[a-z]{2})*", codes):
        raise ValueError(f"countrycodes must be comma-separated 2-letter codes: {codes!r}")
    return NominatimArgs(_text(raw, "query"), codes,
                         _integer(raw, "limit", lo=1, hi=20, default=5))


def parse_image(raw: dict[str, Any]) -> ImageArgs:
    return ImageArgs(_text(raw, "image", "query"))


def parse_prior(raw: dict[str, Any]) -> PriorArgs:
    top_k = _integer(raw, "top_k", lo=1, hi=20, default=5)
    samples = _integer(raw, "num_samples", lo=1, hi=256, default=64)
    return PriorArgs(_text(raw, "image", "query"), top_k, samples)


def parse_web_search(raw: dict[str, Any]) -> WebSearchArgs:
    query = _text(raw, "query")
    return WebSearchArgs(query, _integer(raw, "max_results", lo=1, hi=20, default=8))


def parse_meta_lookup(raw: dict[str, Any]) -> MetaLookupArgs:
    category = raw.get("category")
    if category is not None and not isinstance(category, str):
        raise TypeError("category must be text or null")
    keywords = raw.get("keywords", "")
    if not isinstance(keywords, str):
        raise TypeError("keywords must be text")
    raw_countries = raw.get("countries", [])
    if not isinstance(raw_countries, list) or not all(
        isinstance(item, str) for item in raw_countries
    ):
        raise ValueError("countries must be a list of strings")
    cat = category.strip() if category and category.strip() else None
    return MetaLookupArgs(cat, keywords.strip(), tuple(raw_countries),
                          _integer(raw, "limit", lo=1, hi=50, default=12))


def run_crop(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_crop(raw)
    source = resolve_image(args.image, ctx)
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    width, height = image.size
    box = normalize_crop_box(args.box, width, height)
    x1, y1, x2, y2 = box
    pixel_box = (int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height))
    crop = image.crop(pixel_box)
    scale = min(4.0, max(1.0, 900.0 / max(crop.width, crop.height)))
    crop = crop.resize((int(crop.width * scale), int(crop.height * scale)),
                       Image.Resampling.LANCZOS)
    safe = re.sub(r"[^a-z0-9]+", "_", args.label.lower()).strip("_") or "crop"
    src_r = source.resolve()
    is_query_src = (src_r == ctx.query_image.resolve()
                    or src_r.parent == (ctx.out_dir / "crops").resolve())
    folder = "crops" if is_query_src else "ref_crops"
    dest = ctx.out_dir / folder / f"{safe}_{next_id(ctx.board, 'c')}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dest, format="PNG")
    return ToolResult("crop", True, {"image": str(dest), "box": list(box),
                                     "size": [crop.width, crop.height]}, (str(dest),))


def nominatim_search(query: str, codes: str, limit: int, timeout: float) -> list[NominatimHit]:
    params: dict[str, Any] = {"format": "jsonv2", "addressdetails": 1, "q": query, "limit": limit}
    if codes:
        params["countrycodes"] = codes
    try:
        response = requests.get(ocr_anchor.NOMINATIM_URL, params=params,
                                headers={"User-Agent": ocr_anchor.USER_AGENT},
                                timeout=timeout)
    except requests.RequestException as exc:
        raise ToolError(f"nominatim request failed: {exc}") from exc
    if response.status_code != 200:
        raise ToolError(f"nominatim HTTP {response.status_code}")
    try:
        rows = response.json()
    except ValueError as exc:
        raise ToolError(f"nominatim returned non-JSON: {exc}") from exc
    if not isinstance(rows, list):
        raise ToolError("nominatim returned a non-list")
    hits: list[NominatimHit] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        lat, lon = row.get("lat"), row.get("lon")
        name = row.get("display_name")
        addr = row.get("address") if isinstance(row.get("address"), dict) else {}
        country = row.get("country_code") or addr.get("country_code")
        if isinstance(lat, str) and isinstance(lon, str) and isinstance(name, str):
            hits.append(NominatimHit(float(lat), float(lon), name,
                                     country.lower() if isinstance(country, str) else ""))
    return hits


def run_nominatim(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    from . import _wiki_leads

    args = parse_nominatim(raw)
    if re.fullmatch(r"\s*-?\d+(?:\.\d+)?\s*[, ]\s*-?\d+(?:\.\d+)?\s*", args.query):
        return ToolResult("nominatim", False, {"query": args.query, "candidates": [], "count": 0},
                          error="nominatim requires a named place or address, not raw lat,lon coordinates.")
    hits = nominatim_search(args.query, args.countrycodes, args.limit, ctx.timeout)
    candidates = []
    for hit in hits[:3]:
        conflict = _wiki_leads.nominatim_hit_conflicts(hit.lat, hit.lon, hit.country_code, ctx)
        pref_id = next_id(ctx.board, "p" if conflict else "h")
        cid = upsert_candidate(ctx.board, hit.display_name, hit.lat, hit.lon, f"nominatim:{args.query}", pref_id)
        candidates.append({"candidate_id": cid, "lat": hit.lat, "lon": hit.lon,
                           "display_name": hit.display_name, "country": hit.country_code})
    payload: dict[str, Any] = {"query": args.query, "candidates": candidates, "count": len(candidates)}
    if warn := _wiki_leads.annotate_nominatim_conflicts(candidates, ctx):
        payload["hint"] = warn
    return ToolResult("nominatim", bool(hits), payload)


def run_ocr(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_ocr(raw)
    source = resolve_image(args.image, ctx)
    lines = ocr_anchor.ocr_image(source)
    payload: dict[str, Any] = {"image": str(source), "lines": [
        {"text": line.text, "confidence": round(line.confidence, 3),
         "box": list(line.box)} for line in lines[:40]]}
    readable = [line.text for line in lines if line.text.strip()][:3]
    if readable and (args.city_hint or args.country_hint):
        query = ", ".join([*readable, args.city_hint or args.country_hint])
        payload["resolved_query"] = query
        payload["candidates"] = [
            {"lat": hit.lat, "lon": hit.lon, "display_name": hit.display_name}
            for hit in nominatim_search(query, args.country_hint.lower(), 5, ctx.timeout)
        ]
    return ToolResult("ocr", bool(lines), payload)


def run_reverse(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_image(raw)
    source = resolve_image(args.image, ctx)
    cache_key = str(source.resolve())
    cached = ctx.reverse_cache.get(cache_key)
    if cached is not None:
        return ToolResult("reverse", bool(cached.get("ok")), {
            "image": str(source),
            "results": cached.get("results", []),
            "tags": cached.get("tags", []),
            "engines": cached.get("engines", []),
            "reused_cache": True,
            "hint": "Reverse search already ran on this image; crop a specific sign, building, or landmark first.",
        })
    from . import _reverse_engines, _reverse_serpapi, reverse
    collected: list[dict[str, Any]] = []
    engines: list[dict[str, Any]] = []
    serp = _reverse_serpapi.serpapi_lens_reverse(source, timeout=ctx.timeout)
    if serp is not None:
        engines.append({"engine": serp.engine, "status": serp.status, "count": len(serp.hits), "detail": serp.detail})
        for hit in serp.hits:
            collected.append({"title": hit.title, "url": hit.url, "snippet": hit.snippet, "engine": serp.engine})
        if collected:
            hits = reverse.aggregate_hits(collected)
            payload = {"image": str(source), "results": hits, "tags": list(serp.tags), "engines": engines}
            ctx.reverse_cache[cache_key] = {"ok": True, **payload}
            return ToolResult("reverse", True, payload)
    for result in _reverse_engines.reverse_engines(source, timeout=ctx.timeout):
        engines.append({"engine": result.engine, "status": result.status, "count": len(result.hits), "detail": result.detail})
        for hit in result.hits:
            collected.append({"title": hit.title, "url": hit.url, "snippet": hit.snippet, "engine": result.engine})
    # Bing is the legacy Playwright rail; its failure must not discard direct hits.
    try:
        bing = reverse.search("bing", source, ctx.out_dir / "reverse", timeout=ctx.timeout)
    except (ImportError, reverse.ReverseError, OSError, RuntimeError) as exc:
        engines.append({"engine": "bing", "status": "error", "count": 0, "detail": str(exc)})
    else:
        engines.append({"engine": "bing", "status": bing.status, "count": len(bing.results), "detail": bing.detail})
        for hit in bing.results:
            collected.append({"title": hit.title, "url": hit.url, "snippet": "", "engine": "bing"})
    hits = reverse.aggregate_hits(collected)
    return ToolResult("reverse", bool(hits), {"image": str(source), "results": hits, "engines": engines})


def run_web_search(raw: dict[str, Any], ctx: ToolContext) -> ToolResult:
    args = parse_web_search(raw)
    from . import _wiki_leads, web_search
    payload = web_search.search_web_text(
        args.query, max_results=args.max_results, timeout=min(ctx.timeout, 20.0),
    )
    hits = payload.get("results")
    leads = _wiki_leads.extract_wiki_place_leads(hits)
    coords = _wiki_leads.extract_wiki_coords(hits)
    if leads or coords:
        if leads:
            payload["place_leads"] = leads
        resolved = _wiki_leads.auto_nominatim_leads(
            leads, ctx, nominatim_search, hits=hits, source_query=args.query,
        )
        if resolved:
            payload["auto_nominatim"] = resolved
            payload["hint"] = f"Auto-geocoded Wikimedia/Wikipedia place lead ({resolved[0]['candidate_id']}); run street + match on it now."
    return ToolResult("web_search", bool(payload.get("ok")), payload, error=payload.get("error"))


def run_meta_lookup(raw: dict[str, Any], _ctx: ToolContext) -> ToolResult:
    args = parse_meta_lookup(raw)
    from . import meta_lookup
    try:
        payload = meta_lookup.lookup_meta(
            category=args.category, keywords=args.keywords, countries=list(args.countries), limit=args.limit)
    except ValueError:
        payload = meta_lookup.lookup_meta(
            category=None, keywords=args.keywords or (args.category or ""), countries=list(args.countries), limit=args.limit)
    return ToolResult("meta_lookup", bool(payload.get("ok")), payload)


MIN_PRIOR_SIDE, MAX_PRIOR_ASPECT = 160, 2.5


def run_prior(raw: dict[str, Any], ctx: ToolContext, action: str) -> ToolResult:
    args = parse_prior(raw)
    source = resolve_image(args.image, ctx)
    with Image.open(source) as probe:
        width, height = probe.size
    aspect = max(width / max(height, 1), height / max(width, 1))
    if min(width, height) < MIN_PRIOR_SIDE or aspect > MAX_PRIOR_ASPECT:
        msg = f"{action} skipped narrow/tiny crop ({width}x{height}); use full 'query' or a >=160px near-square crop"
        return ToolResult(action, False, {"error": msg})
    if ctx.intake_prior_on_query and source.resolve() == ctx.query_image.resolve():
        cached_rows = [
            {"lat": c.lat, "lon": c.lon, "probability": c.probability_share, "candidate_id": c.id}
            for c in ctx.board.candidates.values()
            if c.id.startswith("p") and any(f"turn0 {action}" in str(e).lower() for e in c.evidence)
        ]
        if cached_rows:
            return ToolResult(action, True, {
                "image": str(source), "hotspots": cached_rows, "reused_turn0": True,
                "hint": "Turn-0 priors already on board; verify candidates with street + match instead."})
    if action == "plonk":
        from . import plonk
        result = plonk.predict_plonk(source, num_samples=args.num_samples, top_k=args.top_k, timeout=ctx.timeout)
    else:
        from . import geoclip
        result = geoclip.predict_geoclip(source, args.top_k, timeout=ctx.timeout)
    hotspots = result.to_dict().get("hotspots", [])
    for spot in hotspots[:3]:
        cid = upsert_candidate(
            ctx.board, f"{action} hotspot {spot['lat']:.4f},{spot['lon']:.4f}",
            float(spot["lat"]), float(spot["lon"]), f"{action} prior", next_id(ctx.board, "p"))
        if cid in ctx.board.candidates:
            prob = min(0.25, max(0.01, float(spot.get("probability") or 0.1)))
            ctx.board.candidates[cid].probability_share = min(ctx.board.candidates[cid].probability_share, prob)
    return ToolResult(action, bool(hotspots), {"image": str(source), "hotspots": hotspots})
