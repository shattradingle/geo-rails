"""Local MegaLoc search over an independently sourced, geotagged image catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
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


def search(index: Path, query: Path, limit: int = 5) -> list[dict]:
    digest = _digest(query)
    hits = []
    try:
        with closing(_rank(index, _encode([str(query)])[0])) as ranked:
            for score, (path, lat, lon, source, sha) in ranked:
                if sha == digest or not Path(path).is_file() or _digest(Path(path)) != sha:
                    continue
                if any(distance_m(lat, lon, h["lat"], h["lon"]) < 30 for h in hits):
                    continue
                if detect_same_image(query, path)["same_image_match"]:
                    continue
                hits.append(dict(path=path, lat=lat, lon=lon, source=source, similarity=round(score, 5)))
                if len(hits) >= limit:
                    break
    except sqlite3.Error as exc:
        raise ValueError("unreadable MegaLoc index") from exc
    return hits


def retrieve(ctx: ToolContext) -> dict:
    index = Path(os.environ["GEO_RAILS_REFERENCE_INDEX"]).expanduser()
    return {"ok": True, "hits": search(index, ctx.query_image)}


def register(ctx: ToolContext, result: dict) -> None:
    for hit in result.get("hits", []):
        lat, lon = hit["lat"], hit["lon"]
        cid = upsert_candidate(ctx.board, "Local visual prior", lat, lon,
                               "turn0 local visual prior", next_id(ctx.board, "p"))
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
