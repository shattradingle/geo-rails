"""Local MegaLoc search over an independently sourced, geotagged image catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
from contextlib import closing
from itertools import batched, chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import _reference_cache, _reference_places, geoclip
from ._detective_tools_base import ToolContext, next_id, upsert_candidate
from ._img_dup import ReferenceGuard
from .embed_vpr import embed_vpr
from .geo_math import EARTH_RADIUS_M, distance_m

# Calibrated from zero-leak (same-uploader/sequence excluded) catalog LOO (n=4,516):
# at 0.25, <=1 km recall was 30.7% (65/212) and fresh_v1 was 75/80 empty (93.8%);
# at 0.10, <=1 km recall is 97.6% (207/212), <=25 km is 96.9% (254/262), and
# fresh_v1 empty rate drops to 13/80 (16.2%). Strong visual hits (>=0.25) keep
# priority=0 in hybrid mode and probability_share=1.0; weaker hits are priors only.
DEFAULT_MIN_SIMILARITY = 0.10
DEFAULT_STRONG_SIMILARITY = 0.25
VISUAL_PRIOR_WEIGHT = 0.65
PLONK_PRIOR_WEIGHT = 0.25
PLONK_PRIOR_SCALE_KM = 250.0
STAGE_RADIUS_M = 1500


def _min_similarity(raw: float | str | None = None) -> float:
    source = "min_similarity"
    if raw is None:
        env = os.environ.get("GEO_RAILS_REFERENCE_MIN_SIM")
        if env is None or not env.strip():
            return DEFAULT_MIN_SIMILARITY
        raw = env.strip()
        source = "GEO_RAILS_REFERENCE_MIN_SIM"
    if isinstance(raw, bool):
        raise TypeError(f"{source} must be a finite number in [-1, 1]")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} must be a finite number in [-1, 1]") from exc
    if not math.isfinite(value) or not -1.0 <= value <= 1.0:
        raise ValueError(f"{source} must be a finite number in [-1, 1]")
    return value


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _rows(manifest: Path):
    with manifest.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) and row[k].strip() for k in ("image", "source")
            ):
                raise ValueError(f"line {number}: image and source are required")
            lat, lon = row.get("lat"), row.get("lon")
            if not all(type(v) in (float, int) for v in (lat, lon)) or not (
                -90 <= lat <= 90 and -180 <= lon <= 180
            ):
                raise ValueError(f"line {number}: invalid coordinates")
            path = (manifest.parent / row["image"]).resolve(strict=True)
            yield str(path), lat, lon, row["source"], _digest(path)


def _encode(paths: list[str]) -> np.ndarray:
    result = embed_vpr(paths, backend="megaloc")
    matrix = np.asarray(result.vectors, dtype="<f4")
    if result.backend_used != "megaloc" or matrix.ndim != 2 or len(matrix) != len(paths):
        raise ValueError("unexpected MegaLoc result")
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("invalid descriptor")
    return matrix / norm


def build(manifest: Path, dest: Path) -> int:
    """Publish only complete indexes. Refuse to overwrite existing files."""
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=dest.parent) as folder:
        temp = Path(folder) / "index.db"
        with closing(sqlite3.connect(temp)) as db, db:
            db.execute("CREATE TABLE megaloc_v1(path,lat,lon,source,digest TEXT UNIQUE,vector BLOB)")
            for batch in batched(_rows(manifest), 32):
                vectors = _encode([row[0] for row in batch])
                db.executemany("INSERT INTO megaloc_v1 VALUES (?,?,?,?,?,?)", (
                    (*row, vec.tobytes()) for row, vec in zip(batch, vectors, strict=True)
                ))
                count += len(batch)
            if not count:
                raise ValueError("empty reference catalog")
        os.link(temp, dest)
    return count


def _visual_scores(index: Path, vector: np.ndarray):
    return _reference_cache.visual_scores(index, vector)


def _visual_scores_sqlite(index: Path, vector: np.ndarray):
    """Exact SQLite reference scan retained for fallback and parity testing."""
    rows = []
    scores = []
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        cursor = db.execute("SELECT path,lat,lon,source,digest,vector FROM megaloc_v1 ORDER BY rowid")
        for batch in batched(cursor, 256):
            matrix = np.stack([np.frombuffer(row[-1], dtype="<f4") for row in batch])
            scores.extend((matrix @ vector).tolist())
            rows.extend(row[:-1] for row in batch)
    if not np.isfinite(scores).all():
        raise ValueError("invalid reference descriptor")
    return rows, scores


def _valid_plonk_hotspots(plonk_hotspots: list[dict] | None) -> list[tuple[float, float, float]]:
    if not plonk_hotspots:
        return []
    valid = []
    for spot in plonk_hotspots[:5]:
        if not isinstance(spot, dict):
            continue
        lat, lon = spot.get("lat"), spot.get("lon")
        prob = spot.get("probability", 0.0)
        if not all(type(v) in (float, int) and math.isfinite(v) for v in (lat, lon, prob)):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or prob <= 0:
            continue
        valid.append((float(lat), float(lon), float(prob)))
    return valid


def _plonk_boosts(coords, plonk_hotspots: list[dict] | None) -> list[float] | None:
    valid = _valid_plonk_hotspots(plonk_hotspots)
    if not valid:
        return None
    if len(coords) == 0:
        return []
    # Work in radians and keep only one catalog-sized vector per intermediate.
    lat, lon = np.radians(coords).T
    cos_lat = np.cos(lat)
    best = np.zeros(len(coords))
    scale = 2 * EARTH_RADIUS_M / (1000 * PLONK_PRIOR_SCALE_KM)
    for hlat, hlon, prob in valid:
        phi, lam = math.radians(hlat), math.radians(hlon)
        h = np.sin((lat - phi) / 2) ** 2
        h += cos_lat * math.cos(phi) * np.sin((lon - lam) / 2) ** 2
        decay = np.exp(-scale * np.arcsin(np.sqrt(np.clip(h, 0, 1))))
        np.maximum(best, prob * decay, out=best)
    return best.tolist()


def _rank(
    index: Path, vector: np.ndarray, query: Path, threshold: float, hybrid: bool,
    plonk_hotspots: list[dict] | None = None,
):
    rows, scores = _visual_scores(index, vector)
    coords = [(r[1], r[2]) for r in rows] if hybrid else None
    geo = _geo_scores(query, coords) if hybrid else None
    plonk = _plonk_boosts(coords, plonk_hotspots) if hybrid and coords is not None else None
    ranked = _order(rows, scores, geo, threshold, plonk=plonk)
    # A city rerank must add to the same fused score, while the reported
    # GeoCLIP similarity remains the original cosine.
    bonuses = {}
    if plonk is not None and os.getenv("GEO_RAILS_REFERENCE_PLACES"):
        bonuses = {row[4]: PLONK_PRIOR_WEIGHT * value
                   for row, value in zip(rows, plonk, strict=True)}
    return ranked, bonuses


class GeoScoringUnavailable(RuntimeError):
    """The optional coordinate scorer could not be reached."""


def _geo_scores(query: Path, coords):
    geo = geoclip.score_coords(query, coords, timeout=15)
    if geo is None:
        raise GeoScoringUnavailable("GeoCLIP reference scoring unavailable")
    return geo


def _strong_threshold(threshold: float) -> float:
    return max(threshold, DEFAULT_STRONG_SIMILARITY)


def _order(rows, scores, geo, threshold, *, plonk: list[float] | None = None):
    """Preserve strong visual matches, then fuse GeoCLIP, MegaLoc, and PLONK for recall."""
    if geo is not None:
        if len(geo) != len(rows) or any(not -1 <= g <= 1 for g in geo):
            raise ValueError("invalid reference location scores")
        strong = _strong_threshold(threshold)
        # For weak visual hits, favor geography over appearance. Neither is proof.
        def key(i):
            if scores[i] >= strong:
                return (0, -scores[i])
            bonus = PLONK_PRIOR_WEIGHT * plonk[i] if plonk is not None else 0.0
            return (1, -geo[i] - VISUAL_PRIOR_WEIGHT * scores[i] - bonus)
        return [(scores[i], geo[i], rows[i]) for i in sorted(range(len(rows)), key=key)]
    return [(scores[i], None, rows[i]) for i in sorted(range(len(rows)), key=lambda i: -scores[i])
            if scores[i] >= threshold]


def search(
    index: Path | str,
    query: Path | str,
    limit: int = 5,
    *,
    min_similarity: float | None = None,
) -> list[dict]:
    threshold = _min_similarity(min_similarity)
    vector = _encode([str(query)])[0]
    return [hit for _, hit in _filtered_hits(Path(index), Path(query), vector, limit, threshold)]


def _filtered_hits(
    index_path: Path, query_path: Path, vector: np.ndarray, limit: int, threshold: float,
    *, hybrid: bool = False, plonk_hotspots: list[dict] | None = None,
) -> list[tuple[float, dict]]:
    """Reserve the first five hybrid slots for distinct areas, then fill locally."""
    if limit < 1:
        raise ValueError("limit must be positive")
    try:
        ranked, bonuses = _rank(index_path, vector, query_path, threshold, hybrid, plonk_hotspots=plonk_hotspots)
    except sqlite3.Error as exc:
        raise ValueError("unreadable MegaLoc index") from exc
    return _select_hits(ranked, query_path, limit, threshold, hybrid=hybrid, bonuses=bonuses)


def _select_hits(ranked, query_path: Path, limit: int, threshold: float, *, hybrid: bool, bonuses=None):
    """Use the same reranking and exclusions in live and batched retrieval."""
    guard = ReferenceGuard(query_path)
    places = os.getenv("GEO_RAILS_REFERENCE_PLACES")
    if hybrid and places:
        ranked = _reference_places.rerank(
            query_path, ranked, _strong_threshold(threshold), Path(places).expanduser(),
            eligible=guard.accepts, bonuses=bonuses,
        )
    hits = []
    candidates = _diversify(ranked, hits) if hybrid else ranked
    for score, geo, row in candidates:
        if hit := _checked_hit(guard, score, geo, row, hits):
            hits.append((score, hit))
            if len(hits) == limit:
                break
    return hits


def _diversify(ranked, hits):
    """Only accepted references suppress their neighbors, never duplicates."""
    deferred = []
    remaining = iter(ranked)
    for item in remaining:
        if _nearby(item[2], hits, 25_000):
            deferred.append(item)
            continue
        yield item
        if len(hits) == 5:
            break
    yield from chain(deferred, remaining)


def _nearby(row, hits, radius):
    return any(distance_m(row[1], row[2], h["lat"], h["lon"]) < radius for _, h in hits)


def _checked_hit(guard, score, geo, row, hits):
    path, lat, lon, source, sha = row
    if _nearby(row, hits, 30) or not guard.accepts(path, sha):
        return None
    hit = dict(path=path, lat=lat, lon=lon, source=source, similarity=score)
    if geo is not None:
        hit["geo_similarity"] = geo
    return hit


def split_views(seeds: list[dict], extra: list[dict]) -> tuple[list[dict], list[dict]]:
    """Give high-ranked outlying views a separate pin, never a distant match binding."""
    alternatives, nearby = [], []
    for view in extra:
        if any(distance_m(view["lat"], view["lon"], pin["lat"], pin["lon"]) <= STAGE_RADIUS_M
               for pin in chain(seeds, alternatives)):
            nearby.append(view)
        elif len(alternatives) < 5:
            alternatives.append(view)
    return alternatives, nearby


def retrieve(
    ctx: ToolContext, *, plonk_hotspots: list[dict] | None = None,
    allow_visual_fallback: bool = False,
) -> dict:
    index = Path(os.environ["GEO_RAILS_REFERENCE_INDEX"]).expanduser()
    threshold = _min_similarity()
    hybrid = os.getenv("GEO_RAILS_REFERENCE_HYBRID") == "1"
    vector = _encode([str(ctx.query_image)])[0]
    fallback = False
    try:
        ranked = _filtered_hits(
            index, Path(ctx.query_image), vector, 20 if hybrid else 5, threshold,
            hybrid=hybrid, plonk_hotspots=plonk_hotspots,
        )
    except GeoScoringUnavailable:
        if not allow_visual_fallback:
            raise
        # Only a missing scorer permits fallback. Malformed scores still fail.
        hybrid, fallback = False, True
        ranked = _filtered_hits(index, Path(ctx.query_image), vector, 5, threshold)
    result = {"ok": True, "min_similarity": threshold, "hybrid": hybrid, "hits": [h for _, h in ranked[:5]]}
    if fallback:
        result["fallback"] = "geoclip_unavailable"
    if hybrid:
        result["alternatives"], result["additional_views"] = split_views(
            result["hits"], [h for _, h in ranked[5:]],
        )
        result["places"] = bool(os.getenv("GEO_RAILS_REFERENCE_PLACES"))
        result["plonk_fused"] = bool(_valid_plonk_hotspots(plonk_hotspots))
    return result


def _stage_nearby(ctx: ToolContext, ids: list[str], views: list[dict]) -> None:
    """Supply extra filtered views to match without adding board evidence."""
    if not ids:
        return
    for view in views:
        lat, lon, path = view["lat"], view["lon"], view["path"]
        distance, cid = min((distance_m(lat, lon, cand.lat, cand.lon), cand.id)
                            for cand in (ctx.board.candidates[key] for key in ids))
        # Match can refine a seed to a verified view at most 1.5 km away.
        if distance <= STAGE_RADIUS_M and path not in ctx.candidate_views[cid]:
            ctx.candidate_views[cid].append(path)
            ctx.view_coords[path] = lat, lon


def register(ctx: ToolContext, result: dict) -> None:
    threshold = _min_similarity(result.get("min_similarity"))
    strong = _strong_threshold(threshold)
    ids = []
    primary = result.get("hits", [])
    alternatives = result.get("alternatives", []) if result.get("hybrid") is True else []
    for rank, hit in enumerate(chain(primary, alternatives)):
        path = hit.pop("path", None)
        if not path:
            continue
        sim = float(hit.get("similarity", 0.0))
        geo = hit.get("geo_similarity")
        if not math.isfinite(sim):
            continue
        below_floor = sim < threshold
        if below_floor and not (result.get("hybrid") is True and type(geo) in (int, float) and -1 <= geo <= 1):
            continue
        prior_only = rank >= len(primary) or sim < strong
        has_geo = type(geo) in (int, float) and math.isfinite(geo) and -1 <= geo <= 1
        lat, lon = hit["lat"], hit["lon"]
        label = (
            f"GeoCLIP area prior (geo={geo:.3f}, sim={sim:.2f})"
            if (below_floor or (result.get("hybrid") is True and prior_only)) and has_geo
            else f"Local visual prior (sim={sim:.2f})"
        )
        cid = upsert_candidate(
            ctx.board, label, lat, lon, f"turn0 {label}", next_id(ctx.board, "p"),
            probability_share=0.05 if prior_only else 1.0,
        )
        hit["candidate_id"] = cid
        ids.append(cid)
        ctx.candidate_views.setdefault(cid, []).append(path)
        ctx.view_coords[path] = lat, lon
    extra = result.pop("additional_views", [])
    if result.get("hybrid") is True:
        _stage_nearby(ctx, ids, extra)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    print(json.dumps({"indexed": build(args.manifest, args.index)}))


if __name__ == "__main__":
    main()
