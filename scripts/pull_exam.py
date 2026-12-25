"""Pull fresh stripped-EXIF unseen exam pins separated >=5 km from existing benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geo_rails import match, street_api  # noqa: E402
from geo_rails._street_errors import StreetApiError  # noqa: E402
from geo_rails.geo_math import distance_m, step_along_bearing  # noqa: E402
from scripts.eval_blind import DEFAULT_MANIFEST, ManifestRow, load_manifest  # noqa: E402
from scripts.populate_blind_50 import UA, WIKI_API, WIKI_BAD  # noqa: E402

DEFAULT_OUT_MANIFEST = (
    Path(os.environ.get("GEO_RAILS_DATA_DIR", "./data")).expanduser()
    / "evals/unseen_50/manifest.jsonl"
)
MIN_SEPARATION_M = 5_000.0
REGION_SEEDS: tuple[tuple[str, str, float, float], ...] = (
    ("urban_eu", "gb", 53.4808, -2.2426),
    ("urban_eu", "fr", 45.7640, 4.8357),
    ("urban_eu", "de", 53.5511, 9.9937),
    ("urban_eu", "es", 37.3891, -5.9845),
    ("urban_eu", "it", 44.4949, 11.3426),
    ("rural_baltic", "lt", 55.4970, 25.6020),
    ("rural_baltic", "lv", 57.3130, 25.2720),
    ("rural_baltic", "ee", 58.8870, 25.5450),
    ("rural_baltic", "fi", 62.2426, 25.7473),
    ("rural_baltic", "ro", 46.7712, 23.6236),
    ("americas", "us", 47.6062, -122.3321),
    ("americas", "ca", 49.2827, -123.1207),
    ("americas", "br", -25.4284, -49.2733),
    ("americas", "ar", -32.8895, -68.8458),
    ("americas", "cl", -33.0472, -71.6127),
    ("asia_oceania", "jp", 33.5902, 130.4017),
    ("asia_oceania", "kr", 35.1796, 129.0756),
    ("asia_oceania", "au", -27.4698, 153.0251),
    ("asia_oceania", "nz", -43.5321, 172.6362),
    ("asia_oceania", "tw", 22.6273, 120.3014),
    ("night_offroad", "no", 68.2342, 14.5683),
    ("night_offroad", "is", 63.9850, -21.1800),
    ("night_offroad", "au", -23.6980, 133.8807),
    ("night_offroad", "us", 37.2982, -113.0263),
    ("night_offroad", "gb", 57.1526, -3.8295),
)


def strip_exif_jpeg(src: Path, dest: Path) -> None:
    """Re-encode cleanly into RGB JPEG with zero EXIF or comment segments."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        rgb.save(dest, format="JPEG", quality=88)


def too_close(lat: float, lon: float, anchors: list[tuple[float, float]], min_m: float = MIN_SEPARATION_M) -> bool:
    return any(distance_m(lat, lon, a_lat, a_lon) < min_m for a_lat, a_lon in anchors)


def _fetch_pin_image(
    session: requests.Session, row_id: str, lat: float, lon: float, dest: Path,
) -> tuple[float, float, str] | None:
    digest = int(hashlib.sha256(row_id.encode()).hexdigest()[:6], 16)
    heading = (28.0, 72.0, 135.0, 198.0, 255.0, 312.0)[digest % 6]
    with tempfile.TemporaryDirectory() as td:
        for rad, sources in ((400.0, ("panoramax", "kartaview")), (1800.0, ("panoramax", "gsv"))):
            try:
                views = street_api.fetch_street_views(
                    lat, lon, td, headings=(heading,), sources=sources,
                    radius_m=rad, session=session, pitch=5.0, fov=70.0,
                )
            except StreetApiError:
                continue
            usable = [v for v in views if v.get("status") == "ok" and Path(v["path"]).is_file()]
            if usable:
                chosen = usable[0]
                raw = Path(chosen["path"])
                tmp_crop = Path(td) / "cropped.jpg"
                match.make_query_crop(raw, tmp_crop, box=(0.12, 0.12, 0.88, 0.88), gain=1.02)
                strip_exif_jpeg(tmp_crop, dest)
                return float(chosen["lat"]), float(chosen["lon"]), str(chosen["source"])
    return _fetch_wiki_image(session, lat, lon, dest)


def _wiki_query(session: requests.Session, params: dict[str, Any]) -> dict[str, Any]:
    try:
        resp = session.get(WIKI_API, params=params, timeout=12)
        if resp.status_code != 200:
            return {}
        data = resp.json()
        return data.get("query", {}) if isinstance(data, dict) else {}
    except (requests.RequestException, ValueError):
        return {}


def _download_valid_wiki(session: requests.Session, url: str, dest: Path) -> bool:
    try:
        img_resp = session.get(url, timeout=15)
    except requests.RequestException:
        return False
    if img_resp.status_code != 200 or len(img_resp.content) < 8192:
        return False
    try:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "wiki.jpg"
            raw.write_bytes(img_resp.content)
            with Image.open(raw) as im:
                if min(im.size) < 320:
                    return False
            strip_exif_jpeg(raw, dest)
    except OSError:
        return False
    return True


def _fetch_wiki_image(
    session: requests.Session, lat: float, lon: float, dest: Path,
) -> tuple[float, float, str] | None:
    hits = _wiki_query(session, {
        "action": "query", "list": "geosearch", "gscoord": f"{lat}|{lon}",
        "gsradius": 8000, "gslimit": 15, "gsnamespace": 6, "format": "json",
    }).get("geosearch", [])
    for hit in hits:
        if any(bad in hit.get("title", "") for bad in WIKI_BAD):
            continue
        info = _wiki_query(session, {
            "action": "query", "titles": hit["title"], "prop": "imageinfo",
            "iiprop": "url|mime", "iiurlwidth": 1280, "format": "json",
        }).get("pages", {})
        ii = (next(iter(info.values()), {}).get("imageinfo") or [{}])[0]
        url, mime = ii.get("thumburl") or ii.get("url"), str(ii.get("mime") or "")
        if url and mime.startswith("image/") and "tiff" not in mime and _download_valid_wiki(session, url, dest):
            return float(hit["lat"]), float(hit["lon"]), "wikimedia/cc"
    return None


def pull_exam(
    out_manifest: Path, exclude_manifest: Path | None, count: int, seed: int = 42,
) -> dict[str, int]:
    anchors: list[tuple[float, float]] = []
    if exclude_manifest and exclude_manifest.is_file():
        anchors.extend((r.gt_lat, r.gt_lon) for r in load_manifest(exclude_manifest))
    existing: list[ManifestRow] = []
    if out_manifest.is_file():
        existing = load_manifest(out_manifest)
        anchors.extend((r.gt_lat, r.gt_lon) for r in existing)
    rng = random.Random(seed)
    session = requests.Session()
    session.headers["User-Agent"] = UA
    added = 0
    idx = len(existing) + 1
    attempts = 0
    while len(existing) < count and attempts < count * 4:
        attempts += 1
        stratum, cc, base_lat, base_lon = REGION_SEEDS[(idx + attempts) % len(REGION_SEEDS)]
        lat, lon = step_along_bearing(base_lat, base_lon, rng.uniform(0, 360), rng.uniform(800, 15000))
        if too_close(lat, lon, anchors):
            continue
        row_id = f"u{idx:02d}"
        rel_img = f"images/{row_id}.jpg"
        fetched = _fetch_pin_image(session, row_id, lat, lon, out_manifest.parent / rel_img)
        if fetched is None:
            continue
        f_lat, f_lon, src = fetched
        if too_close(f_lat, f_lon, anchors):
            (out_manifest.parent / rel_img).unlink(missing_ok=True)
            continue
        anchors.append((f_lat, f_lon))
        existing.append(ManifestRow(row_id, rel_img, round(f_lat, 6), round(f_lon, 6), (stratum, cc), src))
        idx += 1
        added += 1
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text("".join(json.dumps(asdict(r), sort_keys=True) + "\n" for r in existing), encoding="utf-8")
    return {"added": added, "total": len(existing), "target": count}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    parser.add_argument("--exclude-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = pull_exam(args.out_manifest.expanduser(), args.exclude_manifest.expanduser(), args.count, args.seed)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
