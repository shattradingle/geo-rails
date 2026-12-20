"""Local MegaLoc search over an independently sourced, geotagged image catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
from contextlib import closing
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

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


def _rank(index: Path, vector: np.ndarray):
    scores = []
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for rows in batched(db.execute("SELECT rowid,vector FROM megaloc_v1 ORDER BY rowid"), 256):
            matrix = np.stack([np.frombuffer(row[1], dtype="<f4") for row in rows])
            scores.extend((float(score), row[0]) for score, row in zip(matrix @ vector, rows, strict=True))
        for score, key in sorted(scores, key=lambda item: -item[0]):
            yield score, db.execute(
                "SELECT path,lat,lon,source,digest FROM megaloc_v1 WHERE rowid=?", (key,)
            ).fetchone()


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
) -> list[tuple[float, dict]]:
    """Keep raw scores for threshold comparisons before rounding for display."""
    if limit < 1:
        raise ValueError("limit must be positive")
    digest = _digest(query_path)
    hits = []
    try:
        with closing(_rank(index_path, vector)) as ranked:
            for score, (path, lat, lon, source, sha) in ranked:
                if score < threshold:
                    break
                if sha == digest or not Path(path).is_file() or _digest(Path(path)) != sha:
                    continue
                if any(distance_m(lat, lon, h["lat"], h["lon"]) < 30 for _, h in hits):
                    continue
                if detect_same_image(query_path, path)["same_image_match"]:
                    continue
                hit = dict(path=path, lat=lat, lon=lon, source=source, similarity=round(score, 5))
                hits.append((score, hit))
                if len(hits) >= limit:
                    break
    except sqlite3.Error as exc:
        raise ValueError("unreadable MegaLoc index") from exc
    return hits


def retrieve(ctx: ToolContext) -> dict:
    index = Path(os.environ["GEO_RAILS_REFERENCE_INDEX"]).expanduser()
    threshold = _min_similarity()
    return {"ok": True, "min_similarity": threshold, "hits": search(index, ctx.query_image, min_similarity=threshold)}


def register(ctx: ToolContext, result: dict) -> None:
    threshold = _min_similarity(result.get("min_similarity"))
    for hit in result.get("hits", []):
        sim = float(hit.get("similarity", 0.0))
        if not math.isfinite(sim) or sim < threshold:
            continue
        lat, lon = hit["lat"], hit["lon"]
        cid = upsert_candidate(
            ctx.board,
            f"Local visual prior (sim={sim:.2f})",
            lat,
            lon,
            f"turn0 local visual prior sim={sim:.3f}",
            next_id(ctx.board, "p"),
        )
        hit["candidate_id"] = cid
        path = hit.pop("path")
        ctx.candidate_views.setdefault(cid, []).append(path)
        ctx.view_coords[path] = lat, lon


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    print(json.dumps({"indexed": build(args.manifest, args.index)}))


if __name__ == "__main__":
    main()
