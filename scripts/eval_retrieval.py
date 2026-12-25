"""Development only. Compare live MegaLoc filtering with ungated retrieval and catalog coverage.

Run with python -m scripts.eval_retrieval BLIND_INPUTS INDEX MANIFEST.
The encoder only sees the opaque image paths. Labels are read after retrieval.
"""

import argparse
import json
import os
import sqlite3
from array import array
from contextlib import closing
from itertools import batched
from pathlib import Path

from PIL import Image

from geo_rails import reference_index
from geo_rails._img_dup import ReferenceGuard
from geo_rails._reference_places import GEONAMES_SHA256
from geo_rails.geo_math import distance_m
from scripts.eval_blind import _unique_fields, load_manifest
from scripts.run_ablation import load_blind_inputs, resolve_input_image, sha256_file


def _query_snapshot(inputs: Path) -> tuple[dict[str, Path], dict[str, str]]:
    paths = {}
    for row in load_blind_inputs(inputs):
        path = resolve_input_image(row, inputs.parent).resolve()
        with Image.open(path) as image:
            if image.getexif():
                raise ValueError("opaque inputs must be EXIF-stripped")
        paths[row.id] = path
    if len(set(paths.values())) != len(paths):
        raise ValueError("repeated blind image path")
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    if len(set(hashes.values())) != len(paths):
        raise ValueError("repeated blind image bytes")
    return paths, hashes


def _paths(inputs: Path) -> dict[str, Path]:
    return _query_snapshot(inputs)[0]


def _retrieve_places(paths, index, threshold):
    """Separate the three model passes so a two-model worker only evicts once."""
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        coords = db.execute("SELECT lat,lon FROM megaloc_v1 ORDER BY rowid").fetchall()
    vectors = []
    for batch in batched(paths.values(), 32):
        vectors.extend(reference_index._encode([str(path) for path in batch]))
    locations = [array("d", reference_index._geo_scores(path, coords)) for path in paths.values()]
    results = {}
    for (key, path), vector, geo in zip(paths.items(), vectors, locations, strict=True):
        rows, scores = reference_index._visual_scores(index, vector)
        ranked = reference_index._order(rows, scores, geo, threshold)
        hits = reference_index._select_hits(ranked, path, 20, threshold, hybrid=True)
        results[key] = {"image": path, "hybrid": [hit for _, hit in hits]}
    return results


def retrieve(inputs: Path, index: Path, threshold: float, *, hybrid: bool = False) -> dict:
    return _retrieve_paths(_paths(inputs), index, threshold, hybrid)


def _retrieve_paths(paths, index, threshold, hybrid):
    if hybrid and os.getenv("GEO_RAILS_REFERENCE_PLACES"):
        return _retrieve_places(paths, index, threshold)
    results = {}
    for batch in batched(paths.items(), 32):
        vectors = reference_index._encode([str(path) for _, path in batch])
        for (key, path), vector in zip(batch, vectors, strict=True):
            if hybrid:
                hits = reference_index._filtered_hits(index, path, vector, 20, threshold, hybrid=True)
                results[key] = {"image": path, "hybrid": [hit for _, hit in hits]}
                continue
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
    modes = ("hybrid",) if "hybrid" in next(iter(results.values())) else ("live", "ungated")
    distances = {mode: [] for mode in modes}
    stageable = []
    for row in rows:
        result = results[row.id]
        if (manifest.parent / row.image).resolve() != result["image"]:
            raise ValueError("input image does not match manifest ID")
        nearest.append(min(distance_m(row.gt_lat, row.gt_lon, *p) for p in points))
        if "hybrid" in modes:
            hits = result["hybrid"][:20]
            alternate, nearby = reference_index.split_views(hits[:5], hits[5:])
            stageable.append([distance_m(row.gt_lat, row.gt_lon, h["lat"], h["lon"])
                              for h in hits[:5] + alternate + nearby])
        for mode, runs in distances.items():
            runs.append([distance_m(row.gt_lat, row.gt_lon, h["lat"], h["lon"])
                         for h in result[mode]])
    summary = {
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
    if "hybrid" in modes:
        summary["stageable"] = {
            "views": sum(map(len, stageable)),
            "hits_within_1km": sum(any(x <= 1000 for x in d) for d in stageable),
            "hits_within_250m": sum(any(x <= 250 for x in d) for d in stageable),
        }
    return summary


def _places_settings(hybrid: bool) -> dict:
    if hybrid and (places := os.getenv("GEO_RAILS_REFERENCE_PLACES")):
        if sha256_file(Path(places).expanduser()) != GEONAMES_SHA256:
            raise ValueError("invalid places asset")
        return {"places_sha256": GEONAMES_SHA256}
    return {}


def capture(inputs: Path, index: Path, dest: Path, *, hybrid: bool) -> dict:
    """Write ranked content digests without opening a label file or exporting paths."""
    if dest.exists():
        raise FileExistsError(dest)
    threshold = reference_index._min_similarity()
    settings = _places_settings(hybrid)
    index_hash, inputs_hash = sha256_file(index), sha256_file(inputs)
    paths, hashes = _query_snapshot(inputs)
    results = _retrieve_paths(paths, index, threshold, hybrid)
    return _write_capture(inputs, index, dest, threshold, hybrid, settings, index_hash, inputs_hash,
                          results, query_hashes=hashes)


def _write_capture(inputs, index, dest, threshold, hybrid, settings, index_hash, inputs_hash, results,
                   *, query_hashes=None):
    cases = []
    for key, result in results.items():
        hits = result["hybrid" if hybrid else "ungated"]
        cases.append({
            "id": key, "image_sha256": sha256_file(result["image"]),
            "ranked": [{"sha256": sha256_file(Path(hit["path"])), "visual": hit["similarity"],
                        "geo": hit.get("geo_similarity")} for hit in hits],
        })
    if query_hashes is not None and {c["id"]: c["image_sha256"] for c in cases} != query_hashes:
        raise ValueError("query changed during capture")
    if (index_hash, inputs_hash) != (sha256_file(index), sha256_file(inputs)):
        raise ValueError("retrieval inputs changed during capture")
    doc = {"status": "UNVERIFIED", "hybrid": hybrid, "min_similarity": threshold,
           "index_sha256": index_hash, "inputs_sha256": inputs_hash, "cases": cases}
    if settings != _places_settings(hybrid):
        raise ValueError("places settings changed during capture")
    doc.update(settings)
    encoded = json.dumps(doc, sort_keys=True, allow_nan=False, indent=2)
    with dest.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    return {"status": "UNVERIFIED", "cases": len(cases), "capture_sha256": sha256_file(dest)}


def _validated_digests(ranked, hybrid, query, refs):
    for hit in ranked:
        visual, geo = hit["visual"], hit["geo"]
        if type(visual) not in (int, float) or not -1.00001 <= visual <= 1.00001:
            raise ValueError("invalid visual score")
        if hybrid:
            if type(geo) not in (int, float) or not -1 <= geo <= 1:
                raise ValueError("invalid geographic score")
        elif geo is not None:
            raise ValueError("unexpected geographic score")
    digests = [h["sha256"] for h in ranked]
    if (len(digests) > 20 or len(set(digests)) != len(digests)
            or query in digests or not refs.keys() >= set(digests)):
        raise ValueError("invalid reference list")
    return digests


def replay(inputs: Path, index: Path, saved: Path) -> tuple[float, dict]:
    """Resolve coordinates from the original catalog. Local captures are unauthenticated."""
    doc = json.loads(saved.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    if doc.get("status") != "UNVERIFIED":
        raise ValueError("invalid capture status")
    if doc["index_sha256"] != sha256_file(index) or doc["inputs_sha256"] != sha256_file(inputs):
        raise ValueError("capture index or inputs mismatch")
    paths = _paths(inputs)
    if [case["id"] for case in doc["cases"]] != list(paths):
        raise ValueError("capture must include each input once in order")
    if type(doc["hybrid"]) is not bool or type(doc["min_similarity"]) not in (float, int):
        raise ValueError("invalid retrieval settings")
    if "places_sha256" in doc and (not doc["hybrid"] or doc["places_sha256"] != GEONAMES_SHA256):
        raise ValueError("invalid places settings")
    threshold = reference_index._min_similarity(doc["min_similarity"])
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        refs = {sha: (path, dict(lat=lat, lon=lon)) for sha, path, lat, lon in
                db.execute("SELECT digest,path,lat,lon FROM megaloc_v1")}
    results = {}
    for case in doc["cases"]:
        key, ranked = case["id"], case["ranked"]
        guard = ReferenceGuard(paths[key])
        if guard.digest != case["image_sha256"]:
            raise ValueError("capture query mismatch")
        digests = _validated_digests(ranked, doc["hybrid"], guard.digest, refs)
        if not all(guard.accepts(refs[d][0], d) for d in digests):
            raise ValueError(f"unsafe reference in capture for {key}")
        hits = [refs[d][1] for d in digests]
        if doc["hybrid"]:
            results[key] = {"image": paths[key], "hybrid": hits}
        else:
            live = [refs[h["sha256"]][1] for h in ranked if h["visual"] >= threshold]
            results[key] = {"image": paths[key], "live": live, "ungated": hits}
    return threshold, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--hybrid", action="store_true", help="Use GeoCLIP area priors and geographic diversity")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", type=Path, help="Save rankings only, without labels")
    mode.add_argument("--replay", type=Path, help="Score saved rankings without loading models")
    args = parser.parse_args()
    if args.save:
        if args.manifest:
            parser.error("omit the manifest when capturing blind rankings")
        print(json.dumps(capture(args.inputs, args.index, args.save, hybrid=args.hybrid)))
        return
    if not args.manifest:
        parser.error("scoring requires a manifest")
    if args.replay:
        if args.hybrid:
            parser.error("replay uses the captured ranking mode")
        threshold, results = replay(args.inputs, args.index, args.replay)
    else:
        threshold = reference_index._min_similarity()
        results = retrieve(args.inputs, args.index, threshold, hybrid=args.hybrid)
    summary = score(results, args.index, args.manifest)
    print(json.dumps({"live_min_similarity": threshold, **summary}, indent=2))


if __name__ == "__main__":
    main()
