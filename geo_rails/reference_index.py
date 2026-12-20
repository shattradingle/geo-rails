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

from . import _reference_places, geoclip
from ._detective_tools_base import ToolContext, next_id, upsert_candidate
from ._img_dup import detect_same_image
from .embed_vpr import embed_vpr
from .geo_math import distance_m

DEFAULT_MIN_SIMILARITY = 0.25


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


def _rank(index: Path, vector: np.ndarray, query: Path, threshold: float, hybrid: bool):
    rows, scores = _visual_scores(index, vector)
    geo = _geo_scores(query, [(r[1], r[2]) for r in rows]) if hybrid else None
    return _order(rows, scores, geo, threshold)


def _geo_scores(query: Path, coords):
    geo = geoclip.score_coords(query, coords, timeout=15)
    if geo is None:
        raise RuntimeError("GeoCLIP reference scoring unavailable")
    return geo


def _order(rows, scores, geo, threshold):
    """Preserve strong visual matches, then use location compatibility for recall."""
    if geo is not None:
        if len(geo) != len(rows) or any(not -1 <= g <= 1 for g in geo):
            raise ValueError("invalid reference location scores")
        # For weak visual hits, favor geography over appearance. Neither is proof.
        def key(i):
            return (0, -scores[i]) if scores[i] >= threshold else (1, -geo[i] - 0.25 * scores[i])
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
    *, hybrid: bool = False,
) -> list[tuple[float, dict]]:
    """Reserve the first five hybrid slots for distinct areas, then fill locally."""
    if limit < 1:
        raise ValueError("limit must be positive")
    try:
        ranked = _rank(index_path, vector, query_path, threshold, hybrid)
    except sqlite3.Error as exc:
        raise ValueError("unreadable MegaLoc index") from exc
    return _select_hits(ranked, query_path, limit, threshold, hybrid=hybrid)


def _select_hits(ranked, query_path: Path, limit: int, threshold: float, *, hybrid: bool):
    """Use the same reranking and exclusions in live and batched retrieval."""
    digest = _digest(query_path)
    places = os.getenv("GEO_RAILS_REFERENCE_PLACES")
    if hybrid and places:
        ranked = _reference_places.rerank(query_path, [item for item in ranked if item[2][4] != digest],
                                          threshold, Path(places).expanduser())
    hits = []
    candidates = _diversify(ranked, hits) if hybrid else ranked
    for score, geo, row in candidates:
        if hit := _checked_hit(query_path, digest, score, geo, row, hits):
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


def _checked_hit(query, digest, score, geo, row, hits):
    path, lat, lon, source, sha = row
    if sha == digest or _nearby(row, hits, 30):
        return None
    if not Path(path).is_file() or _digest(Path(path)) != sha:
        return None
    if detect_same_image(query, path)["same_image_match"]:
        return None
    hit = dict(path=path, lat=lat, lon=lon, source=source, similarity=score)
    if geo is not None:
        hit["geo_similarity"] = geo
    return hit


def retrieve(ctx: ToolContext) -> dict:
    index = Path(os.environ["GEO_RAILS_REFERENCE_INDEX"]).expanduser()
    threshold = _min_similarity()
    hybrid = os.getenv("GEO_RAILS_REFERENCE_HYBRID") == "1"
    vector = _encode([str(ctx.query_image)])[0]
    ranked = _filtered_hits(index, Path(ctx.query_image), vector, 20 if hybrid else 5, threshold, hybrid=hybrid)
    result = {"ok": True, "min_similarity": threshold, "hybrid": hybrid, "hits": [h for _, h in ranked[:5]]}
    if hybrid:
        result["additional_views"] = [h for _, h in ranked[5:]]
        result["places"] = bool(os.getenv("GEO_RAILS_REFERENCE_PLACES"))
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
        if distance <= 1500 and path not in ctx.candidate_views[cid]:
            ctx.candidate_views[cid].append(path)
            ctx.view_coords[path] = lat, lon


def register(ctx: ToolContext, result: dict) -> None:
    threshold = _min_similarity(result.get("min_similarity"))
    ids = []
    for hit in result.get("hits", []):
        path = hit.pop("path", None)
        if not path:
            continue
        sim = float(hit.get("similarity", 0.0))
        geo = hit.get("geo_similarity")
        if not math.isfinite(sim):
            continue
        weak = sim < threshold
        if weak and not (result.get("hybrid") is True and type(geo) in (int, float) and -1 <= geo <= 1):
            continue
        lat, lon = hit["lat"], hit["lon"]
        label = f"GeoCLIP area prior (geo={geo:.3f}, sim={sim:.2f})" if weak else f"Local visual prior (sim={sim:.2f})"
        cid = upsert_candidate(
            ctx.board, label, lat, lon, f"turn0 {label}", next_id(ctx.board, "p"),
            probability_share=0.05 if weak else 1.0,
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
