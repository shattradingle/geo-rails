"""Pull a small stratified public geolocation benchmark to local disk (A6).

Row parsing lives in ``scripts._bench_parse``; this module picks a repo, a
metadata file, stratifies and writes manifest + images.  Images and metadata use
huggingface_hub / timed HTTPS only: no remote code, no paid APIs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from scripts._bench_io import Deps
    from scripts._bench_parse import BenchItem

logger = logging.getLogger(__name__)

DEFAULT_OUT = (
    Path(os.environ.get("GEO_RAILS_DATA_DIR", "./data")).expanduser()
    / "evals/public_bench_25"
)
DEFAULT_LIMIT = 25
DEFAULT_REPOS = ("LibraTree/GeoVistaBench", "GD-ML/MAPBench-V2")
META_SUFFIXES = (".jsonl", ".json", ".parquet")
# Dataset card/config sidecars describe the schema; they are never row data.
META_IGNORED = frozenset({"dataset_info.json", "config.json"})
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def parse_item(raw: Mapping[str, Any], *, source: str, fallback_id: str) -> BenchItem:
    """Row boundary lives in ``scripts._bench_parse``, imported late like ``_bench_io``."""
    from scripts._bench_parse import parse_item as parse_row

    return parse_row(raw, source=source, fallback_id=fallback_id)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_rank(name: str) -> int:
    """Test-split metadata first, then neutral names, then train/val samples."""
    parts = name.lower().split("/")
    if parts[-1].startswith("test") or "test" in parts[:-1]:
        return 0
    return 2 if parts[-1].startswith(("train", "val", "sample")) else 1


def metadata_filename(files: Sequence[str]) -> str:
    """Pick one metadata file: test split first, then jsonl > json > parquet."""
    candidates = [
        name for name in dict.fromkeys(str(item) for item in files
                                       if isinstance(item, str))
        if name and not name.startswith((".", "_"))
        and name.lower().rsplit("/", 1)[-1] not in META_IGNORED
        and name.lower().endswith(META_SUFFIXES)
    ]
    if not candidates:
        raise ValueError(f"no {'/'.join(META_SUFFIXES)} metadata in dataset file list")

    def rank(name: str) -> tuple[int, int, int, str]:
        low = name.lower()
        suffix = next(index for index, tail in enumerate(META_SUFFIXES)
                      if low.endswith(tail))
        return (_split_rank(low), suffix, len(name), name)

    return min(candidates, key=rank)


def stratify(items: Sequence[BenchItem], limit: int) -> list[BenchItem]:
    """Round-robin over strata, each ordered by id hash, so picks are reproducible."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    buckets: dict[str, list[BenchItem]] = {}
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            continue
        seen.add(item.id)
        buckets.setdefault(item.stratum, []).append(item)
    for bucket in buckets.values():
        bucket.sort(key=lambda row: (_digest(row.id), row.id))
    columns = [buckets[name] for name in
               sorted(buckets, key=lambda name: (_digest(name), name))]
    picked: list[BenchItem] = []
    for depth in range(max((len(column) for column in columns), default=0)):
        picked.extend(column[depth] for column in columns if depth < len(column))
        if len(picked) >= limit:
            break
    return picked[:limit]


def _suffix(ref: str, blob: bytes = b"") -> str:
    if blob.startswith(b"\x89PNG"):
        return ".png"
    if blob.startswith(b"\xff\xd8"):
        return ".jpg"
    suffix = Path(ref.split("?")[0]).suffix.lower()
    return suffix if suffix in IMAGE_SUFFIXES else ".jpg"


def _write_items(repo: str, items: Sequence[BenchItem], root: Path,
                 deps: Deps) -> tuple[list[dict[str, Any]], int]:
    from geo_rails._offstreet_safe import safe_stem
    from scripts._bench_io import write_bytes

    written: list[dict[str, Any]] = []
    failures = 0
    for item in items:
        stem = f"{safe_stem(item.id)}_{_digest(item.id)[:8]}"
        dest = root / "images" / f"{stem}{_suffix(item.image_ref, item.image_bytes)}"
        try:
            if item.image_bytes:
                write_bytes(dest, item.image_bytes)
            else:
                deps.fetch_image(repo, item.image_ref, dest)
        except (OSError, RuntimeError, ValueError) as exc:
            failures += 1
            logger.warning("%s: image %s skipped: %s", repo, item.id, exc)
            continue
        written.append({"id": item.id, "image": dest.relative_to(root).as_posix(),
                        "gt_lat": item.lat, "gt_lon": item.lon,
                        "tags": list(item.tags), "source": repo})
    return written, failures


def _write_manifest(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    from scripts._bench_io import write_bytes

    text = "".join(json.dumps(dict(row), sort_keys=True) + "\n" for row in rows)
    write_bytes(path, text.encode("utf-8"))


def _parse_rows(rows: Sequence[Mapping[str, Any]], repo: str
                ) -> tuple[list[BenchItem], int]:
    items: list[BenchItem] = []
    rejected = 0
    slug = repo.rsplit("/", 1)[-1]
    for index, raw in enumerate(rows):
        try:
            items.append(parse_item(raw, source=repo, fallback_id=f"{slug}-{index:05d}"))
        except (TypeError, ValueError):
            rejected += 1
    return items, rejected


def fetch_manifest(out_dir: str | Path = DEFAULT_OUT, *, limit: int = DEFAULT_LIMIT,
                   repos: Sequence[str] = DEFAULT_REPOS,
                   deps: Deps | None = None) -> dict[str, Any]:
    """Stratified pull from the first repo that yields usable rows; all failures loud."""
    if not 1 <= limit <= 500:
        raise ValueError("limit must be in 1..500")
    from scripts._bench_io import real_deps

    client = deps or real_deps()
    root = Path(out_dir).expanduser()
    (root / "images").mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for repo in repos:
        try:
            files = client.list_files(repo)
            rows = client.load_rows(repo, metadata_filename(files))
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            failures.append(f"{repo}: {type(exc).__name__}: {exc}")
            continue
        items, rejected = _parse_rows(rows, repo)
        chosen = stratify(items, limit)
        if not chosen:
            failures.append(f"{repo}: no valid rows with coordinates and images")
            continue
        written, image_failures = _write_items(repo, chosen, root, client)
        if not written:
            failures.append(f"{repo}: every image download failed")
            continue
        manifest = root / "manifest.jsonl"
        _write_manifest(manifest, written)
        return {"ok": True, "repo": repo, "manifest": str(manifest),
                "images_dir": str(root / "images"), "rows": len(written),
                "rejected_rows": rejected, "image_failures": image_failures,
                "prior_failures": failures}
    raise RuntimeError("no public bench rows pulled: "
                       + (" | ".join(failures) or "no repositories given"))


def validate_manifest(path: str | Path) -> dict[str, Any]:
    """Reuse eval_blind's strict ManifestRow boundary to prove the file is usable."""
    from scripts.eval_blind import load_manifest

    rows = load_manifest(path)
    return {"ok": bool(rows), "manifest": str(path), "rows": len(rows),
            "ids": [row.id for row in rows]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--repo", action="append", default=None,
                        help="dataset repo id to try (repeatable)")
    parser.add_argument("--validate", default=None,
                        help="only validate an existing manifest.jsonl")
    args = parser.parse_args(argv)
    if args.validate:
        result = validate_manifest(args.validate)
    else:
        repos = [repo for repo in (args.repo or ()) if repo] or list(DEFAULT_REPOS)
        result = fetch_manifest(args.out, limit=args.limit, repos=repos)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
