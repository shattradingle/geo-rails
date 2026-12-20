"""Development only. Compare live MegaLoc filtering with ungated retrieval and catalog coverage.

Run with python -m scripts.eval_retrieval BLIND_INPUTS INDEX MANIFEST.
The encoder only sees the opaque image paths. Labels are read after retrieval.
"""

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import batched
from pathlib import Path

from PIL import Image

from geo_rails import reference_index
from geo_rails.geo_math import distance_m
from scripts.eval_blind import load_manifest
from scripts.run_ablation import load_blind_inputs, resolve_input_image


def retrieve(inputs: Path, index: Path, threshold: float) -> dict:
    paths = {}
    for row in load_blind_inputs(inputs):
        path = resolve_input_image(row, inputs.parent).resolve()
        with Image.open(path) as image:
            if image.getexif():
                raise ValueError("opaque inputs must be EXIF-stripped")
        paths[row.id] = path
    if len(set(paths.values())) != len(paths):
        raise ValueError("repeated blind image path")
    results = {}
    for batch in batched(paths.items(), 32):
        vectors = reference_index._encode([str(path) for _, path in batch])
        for (key, path), vector in zip(batch, vectors, strict=True):
            # A lower cutoff only adds a suffix to the deterministic search.
            hits = reference_index._filtered_hits(index, path, vector, 20, -1.0)
            results[key] = {
                "image": path,
                "ungated": [hit for _, hit in hits],
                "live": [hit for score, hit in hits if score >= threshold],
            }
    return results


def score(results: dict, index: Path, manifest: Path) -> dict:
    rows = load_manifest(manifest)
    if results.keys() != {row.id for row in rows}:
        raise ValueError("input IDs must match the full manifest")
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        points = db.execute("SELECT lat,lon FROM megaloc_v1").fetchall()
    if not points:
        raise ValueError("empty reference index")
    nearest = []
    distances = {"live": [], "ungated": []}
    for row in rows:
        result = results[row.id]
        if (manifest.parent / row.image).resolve() != result["image"]:
            raise ValueError("input image does not match manifest ID")
        nearest.append(min(distance_m(row.gt_lat, row.gt_lon, *p) for p in points))
        for mode, runs in distances.items():
            runs.append([distance_m(row.gt_lat, row.gt_lon, h["lat"], h["lon"])
                         for h in result[mode]])
    return {
        "status": "UNVERIFIED",
        "cases": len(rows),
        "catalog_rows": len(points),
        # Optimistic upper bound before duplicate and availability checks.
        "catalog_within_m": {str(r): sum(d <= r for d in nearest)
                             for r in (100, 1000, 25000, 200000)},
        **{mode: {
            "empty": sum(not d for d in runs),
            "hits_at_5_25km": sum(any(x <= 25000 for x in d[:5]) for d in runs),
            "hits_at_20_1km": sum(any(x <= 1000 for x in d[:20]) for d in runs),
        } for mode, runs in distances.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    threshold = reference_index._min_similarity()
    results = retrieve(args.inputs, args.index, threshold)
    summary = score(results, args.index, args.manifest)
    print(json.dumps({"live_min_similarity": threshold, **summary}, indent=2))


if __name__ == "__main__":
    main()
