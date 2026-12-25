"""Populate missing query images for the blind_50 manifest.

Prefers Panoramax / GSV off-axis crops around each manifest pin (never duplicating
canonical 0/60/120/180/240/300 detective headings), with Wikimedia Commons
geosearch fallback for remote off-road coordinates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geo_rails import match, street_api  # noqa: E402
from geo_rails._street_errors import StreetApiError  # noqa: E402
from geo_rails.geo_math import distance_m  # noqa: E402

MANIFEST_PATH = (
    Path(os.environ.get("GEO_RAILS_DATA_DIR", "./data")).expanduser()
    / "evals/blind_50/manifest.jsonl"
)
UA = "geo-rails-bench/0.1 (local eval)"
WIKI_API = "https://commons.wikimedia.org/w/api.php"
WIKI_BAD = ("ISS", "Unsplash", "Koala", "portrait", ".svg", "Meroles",
            "Batchuluun", "Батчулуун", "Kinglet", "Zonotrichia", "152326801",
            "Luftaufnahme")
FALLBACK_ANCHORS: dict[str, tuple[float, float]] = {
    "b46": (-25.3444, 131.0369),
    "b47": (36.4250, -114.5130),
    "b48": (-24.1583, -70.1566),
}


def _off_axis_heading(row_id: str) -> float:
    digest = int(hashlib.md5(row_id.encode(), usedforsecurity=False).hexdigest()[:6], 16)
    base = [25.0, 42.0, 82.0, 142.0, 205.0, 265.0, 322.0][digest % 7]
    return base


def _wiki_fetch(session: requests.Session, lat: float, lon: float,
                dest: Path) -> tuple[float, float, str] | None:
    resp = session.get(WIKI_API, params={
        "action": "query", "list": "geosearch",
        "gscoord": f"{lat}|{lon}", "gsradius": 10000,
        "gslimit": 25, "gsnamespace": 6, "format": "json",
    }, timeout=12)
    resp.raise_for_status()
    raw = resp.json()
    q_obj = raw.get("query") if isinstance(raw, dict) else None
    hits = q_obj.get("geosearch") if isinstance(q_obj, dict) and isinstance(q_obj.get("geosearch"), list) else []
    titles = [g for g in hits if isinstance(g, dict) and not any(bad in str(g.get("title") or "") for bad in WIKI_BAD)]
    for hit in titles[:6]:
        title = str(hit.get("title") or "")
        if not title:
            continue
        info_resp = session.get(WIKI_API, params={
            "action": "query", "titles": title, "prop": "imageinfo",
            "iiprop": "url|mime", "iiurlwidth": 1280, "format": "json",
        }, timeout=12).json()
        info_q = info_resp.get("query") if isinstance(info_resp, dict) else None
        info = info_q.get("pages") if isinstance(info_q, dict) and isinstance(info_q.get("pages"), dict) else {}
        page = next(iter(info.values()), {})
        ii = (page.get("imageinfo") or [{}])[0]
        url = ii.get("thumburl") or ii.get("url")
        mime = str(ii.get("mime") or "")
        if not url or not mime.startswith("image/") or "tiff" in mime:
            continue
        img_resp = session.get(url, timeout=15)
        if img_resp.status_code != 200 or len(img_resp.content) < 8192:
            continue
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            tf.write(img_resp.content)
            raw_path = Path(tf.name)
        try:
            with Image.open(raw_path) as im:
                if min(im.size) < 300:
                    continue
            match.make_query_crop(raw_path, dest, box=(0.10, 0.14, 0.86, 0.88), gain=1.05)
        finally:
            raw_path.unlink(missing_ok=True)
        return float(hit["lat"]), float(hit["lon"]), "wikimedia/cc"
    return None


def _street_fetch(session: requests.Session, row_id: str,
                  lat: float, lon: float, dest: Path) -> tuple[float, float, str] | None:
    heading = _off_axis_heading(row_id)
    with tempfile.TemporaryDirectory() as td:
        for rad, sources in (
            (150.0, ("panoramax", "gsv")),
            (1200.0, ("panoramax", "gsv", "kartaview")),
            (3000.0, ("panoramax",)),
        ):
            try:
                views = street_api.fetch_street_views(
                    lat, lon, td, headings=(heading,), sources=sources,
                    radius_m=rad, session=session, pitch=6.0, fov=68.0,
                )
            except StreetApiError:
                continue
            usable = [v for v in views if v.get("status") == "ok" and Path(v["path"]).is_file()]
            if usable:
                v = usable[0]
                match.make_query_crop(v["path"], dest, box=(0.12, 0.12, 0.88, 0.88), gain=1.05)
                src = "gsv/crop" if v["source"] == "gsv" else f"{v['source']}/cc0"
                return float(v["lat"]), float(v["lon"]), src
    return None


def populate(manifest_path: Path, force: bool = False) -> dict[str, int]:
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    session = requests.Session()
    session.headers["User-Agent"] = UA
    populated = skipped = failed = updated = 0
    for row in rows:
        dest = manifest_path.parent / row["image"]
        if dest.is_file() and not force:
            skipped += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        anchor_lat, anchor_lon = FALLBACK_ANCHORS.get(row["id"], (row["gt_lat"], row["gt_lon"]))
        res = _street_fetch(session, row["id"], anchor_lat, anchor_lon, dest)
        if res is None:
            res = _wiki_fetch(session, anchor_lat, anchor_lon, dest)
        if res is None:
            print(f"FAIL {row['id']} at {anchor_lat},{anchor_lon}", file=sys.stderr)
            failed += 1
            continue
        lat, lon, src = res
        if distance_m(row["gt_lat"], row["gt_lon"], lat, lon) > 75.0:
            row["gt_lat"], row["gt_lon"] = round(lat, 6), round(lon, 6)
            updated += 1
        row["source"] = src
        populated += 1
        print(f"OK {row['id']} -> {dest.name} ({src} @ {lat:.5f},{lon:.5f})")
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    manifest_path.write_text(text, encoding="utf-8")
    return {"populated": populated, "skipped": skipped, "failed": failed, "updated_coords": updated}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    summary = populate(args.manifest, force=args.force)
    print(json.dumps(summary))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
