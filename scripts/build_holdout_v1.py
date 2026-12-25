"""Build and verify the frozen untouched holdout set (holdout_v1).

Sources:
  - Wikimedia Commons (independent_capture): public geotagged outdoor street /
    landmark photos with verified open CC/PD license, capture/upload date,
    pageid, uploader, and coordinates.
  - Panoramax STAC API (same_provider): public street-level photos with verified
    open license (CC0 / etalab-2.0 / CC-BY-SA), capture datetime, collection
    (sequence) ID, producer, and coordinates.

All outputs enforce:
  - >= 5 km spatial separation from blind_50, unseen_50, public_bench_25, and
    pairwise within holdout_v1.
  - Sequence/uploader caps (1 per Panoramax collection, 1 per Wikimedia pageid,
    <= 2 per uploader/producer).
  - Exact SHA-256 and 64-bit dHash (Hamming > 8) deduplication against all prior
    eval images and pairwise within holdout_v1.
  - Full EXIF/XMP/IPTC/comment stripping and opaque filenames (h001.jpg..).
  - Strict separation of model-facing inputs (blind_inputs.jsonl) from
    scorer-only ground truth (manifest.jsonl) and audit provenance
    (provenance.jsonl).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from geo_rails.geo_math import distance_m, step_along_bearing  # noqa: E402
from scripts.eval_blind import ManifestRow, load_manifest  # noqa: E402

MIN_SEPARATION_M = 5_000.0


def too_close(
    lat: float,
    lon: float,
    anchors: list[tuple[float, float]],
    min_m: float = MIN_SEPARATION_M,
) -> bool:
    return any(distance_m(lat, lon, a_lat, a_lon) < min_m for a_lat, a_lon in anchors)

DATA_DIR = Path(os.environ.get("GEO_RAILS_DATA_DIR", "./data")).expanduser()
DEFAULT_OUT_DIR = DATA_DIR / "evals/holdout_v1"
PRIOR_MANIFESTS: tuple[Path, ...] = (
    DATA_DIR / "evals/blind_50/manifest.jsonl",
    DATA_DIR / "evals/unseen_50/manifest.jsonl",
    DATA_DIR / "evals/public_bench_25/manifest.jsonl",
)
PANORAMAX_SEARCH_URL = "https://api.panoramax.xyz/api/search"
WIKI_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "geo-rails-holdout-builder/1.0 (https://github.com/local/geo-rails; local-research@example.org)"
DHASH_MIN_HAMMING = 9
MAX_LONG_SIDE = 1280
MIN_SHORT_SIDE = 400
JPEG_FORBIDDEN_MARKERS = frozenset({0xE1, 0xE2, 0xED, 0xFE})  # APP1/EXIF/XMP, APP2/ICC, APP13/IPTC, COM

ALLOWED_LICENSE_PREFIXES = (
    "cc0",
    "cc-0",
    "cc by",
    "cc-by",
    "etalab-2.0",
    "public domain",
    "pd-",
    "pd ",
    "pd",
)
DISALLOWED_LICENSE_TOKENS = ("nc", "nd", "non-commercial", "noderivs", "fair use", "copyrighted")

WIKI_BAD_TITLE_TOKENS = (
    "map", "logo", "flag", "coat_of_arms", "coat of arms", "diagram", "plan",
    "portrait", "selfie", "plaque", "sign_of", "interior", "inside", "museum",
    "painting", "drawing", "sketch", "stamp", "coin", "medal", "book", "page",
    "poster", "ticket", "grave", "tombstone", "headstone", "flower", "bird",
    "insect", "mushroom", "butterfly", "cat", "dog", "food", "menu", "document",
    "scan", "manuscript", "sculpture", "statue_detail", "icon", "emblem", "seal",
    "chart", "graph", "blueprint", "floorplan", "aerial", "satellite", "unsplash",
)
WIKI_BAD_CATEGORY_TOKENS = (
    "personality rights", "portraits", "people of", "interiors of", "interior",
    "maps of", "logos", "coats of arms", "diagrams", "paintings", "documents",
    "insects", "birds", "mammals", "flora", "fungi", "food", "museum", "indoor",
    "black and white", "historical photographs", "19th-century", "1900s", "1910s",
    "1920s", "1930s", "1940s", "1950s", "1960s", "1970s", "aerial photographs",
    "plaques", "gravestones", "self-portraits", "athletes", "musicians", "politicians",
)
WIKI_OUTDOOR_HINT_TOKENS = (
    "street", "road", "avenue", "boulevard", "square", "plaza", "bridge",
    "station", "building", "house", "church", "cathedral", "tower", "castle",
    "palace", "hall", "facade", "view", "harbour", "harbor", "port", "pier",
    "canal", "river", "park", "gate", "arch", "monument", "library", "hotel",
    "school", "university", "market", "theatre", "theater", "cinema", "mosque",
    "temple", "synagogue", "lighthouse", "highway", "alley", "lane", "place",
    "rue", "strasse", "straße", "piazza", "calle", "vía", "via", "bahnhof",
    "gare", "rathaus", "mairie", "château", "dorf", "stadt", "city", "town",
)

# Fresh global seed anchors separated from blind_50 / unseen_50 / public_bench_25
# Format: (stratum, country_code, lat, lon)
HOLDOUT_SEEDS: tuple[tuple[str, str, float, float], ...] = (
    # urban_eu (fresh cities not in blind_50 / unseen_50)
    ("urban_eu", "gb", 55.9533, -3.1883),   # Edinburgh
    ("urban_eu", "gb", 51.4545, -2.5879),   # Bristol
    ("urban_eu", "gb", 52.4862, -1.8904),   # Birmingham
    ("urban_eu", "fr", 43.6047, 1.4442),    # Toulouse
    ("urban_eu", "fr", 47.2184, -1.5536),   # Nantes
    ("urban_eu", "fr", 48.5734, 7.7521),    # Strasbourg
    ("urban_eu", "de", 50.9375, 6.9603),    # Cologne
    ("urban_eu", "de", 48.1351, 11.5820),   # Munich
    ("urban_eu", "de", 51.0504, 13.7373),   # Dresden
    ("urban_eu", "nl", 51.9244, 4.4777),    # Rotterdam
    ("urban_eu", "be", 51.2194, 4.4025),    # Antwerp
    ("urban_eu", "es", 39.4699, -0.3763),   # Valencia
    ("urban_eu", "es", 43.2630, -2.9350),   # Bilbao
    ("urban_eu", "pt", 41.1579, -8.6291),   # Porto
    ("urban_eu", "it", 45.0703, 7.6869),    # Turin
    ("urban_eu", "it", 40.8518, 14.2681),   # Naples
    ("urban_eu", "at", 47.0707, 15.4395),   # Graz
    ("urban_eu", "ch", 46.9480, 7.4474),    # Bern
    ("urban_eu", "cz", 49.1951, 16.6068),   # Brno
    ("urban_eu", "pl", 50.0647, 19.9450),   # Krakow
    # rural_baltic / north-east EU
    ("rural_baltic", "lt", 54.8985, 23.9036),  # Kaunas area
    ("rural_baltic", "lt", 55.7033, 21.1443),  # Klaipeda area
    ("rural_baltic", "lv", 56.5047, 21.0108),  # Liepaja area
    ("rural_baltic", "lv", 56.6511, 23.7213),  # Jelgava area
    ("rural_baltic", "ee", 58.3780, 26.7290),  # Tartu area
    ("rural_baltic", "ee", 58.3859, 24.4971),  # Parnu area
    ("rural_baltic", "fi", 61.4978, 23.7610),  # Tampere area
    ("rural_baltic", "fi", 60.4518, 22.2666),  # Turku area
    ("rural_baltic", "fi", 65.0121, 25.4651),  # Oulu area
    ("rural_baltic", "se", 57.7089, 11.9746),  # Gothenburg
    ("rural_baltic", "se", 59.8586, 17.6389),  # Uppsala
    ("rural_baltic", "dk", 56.1629, 10.2039),  # Aarhus
    ("rural_baltic", "pl", 54.3520, 18.6466),  # Gdansk
    ("rural_baltic", "ro", 45.7489, 21.2087),  # Timisoara
    ("rural_baltic", "ro", 47.1585, 27.6014),  # Iasi
    ("rural_baltic", "sk", 48.7164, 21.2611),  # Kosice
    ("rural_baltic", "hu", 46.2530, 20.1414),  # Szeged
    ("rural_baltic", "bg", 42.1354, 24.7453),  # Plovdiv
    # americas
    ("americas", "us", 42.3601, -71.0589),   # Boston
    ("americas", "us", 39.7392, -104.9903),  # Denver
    ("americas", "us", 30.2672, -97.7431),   # Austin
    ("americas", "us", 45.5152, -122.6784),  # Portland
    ("americas", "us", 44.9778, -93.2650),   # Minneapolis
    ("americas", "us", 39.9526, -75.1652),   # Philadelphia
    ("americas", "ca", 45.5017, -73.5673),   # Montreal
    ("americas", "ca", 45.4215, -75.6972),   # Ottawa
    ("americas", "ca", 51.0447, -114.0719),  # Calgary
    ("americas", "ca", 44.6488, -63.5752),   # Halifax
    ("americas", "mx", 20.6597, -103.3496),  # Guadalajara
    ("americas", "mx", 19.0414, -98.2063),   # Puebla
    ("americas", "co", 6.2442, -75.5812),    # Medellin
    ("americas", "br", -19.9167, -43.9345),  # Belo Horizonte
    ("americas", "br", -30.0346, -51.2177),  # Porto Alegre
    ("americas", "ar", -31.4201, -64.1888),  # Cordoba
    ("americas", "uy", -34.9011, -56.1645),  # Montevideo
    ("americas", "pe", -16.4090, -71.5375),  # Arequipa
    # asia_oceania
    ("asia_oceania", "jp", 43.0618, 141.3545),  # Sapporo
    ("asia_oceania", "jp", 35.0116, 135.7681),  # Kyoto
    ("asia_oceania", "jp", 34.3853, 132.4553),  # Hiroshima
    ("asia_oceania", "jp", 38.2682, 140.8694),  # Sendai
    ("asia_oceania", "kr", 35.8714, 128.6014),  # Daegu
    ("asia_oceania", "tw", 24.1477, 120.6736),  # Taichung
    ("asia_oceania", "tw", 22.9997, 120.2270),  # Tainan
    ("asia_oceania", "au", -34.9285, 138.6007), # Adelaide
    ("asia_oceania", "au", -31.9505, 115.8605), # Perth
    ("asia_oceania", "au", -42.8821, 147.3272), # Hobart
    ("asia_oceania", "au", -35.2809, 149.1300), # Canberra
    ("asia_oceania", "nz", -41.2865, 174.7762), # Wellington
    ("asia_oceania", "nz", -45.8788, 170.5028), # Dunedin
    ("asia_oceania", "sg", 1.3521, 103.8198),   # Singapore
    ("asia_oceania", "my", 5.4141, 100.3288),   # Penang
    ("asia_oceania", "id", -7.7956, 110.3695),  # Yogyakarta
    # night_offroad / rural / scenic / remote
    ("night_offroad", "no", 60.3913, 5.3221),   # Bergen / fjords
    ("night_offroad", "no", 69.6492, 18.9553),  # Tromso
    ("night_offroad", "no", 63.4305, 10.3951),  # Trondheim
    ("night_offroad", "is", 65.6885, -18.1262), # Akureyri
    ("night_offroad", "gb", 57.4778, -4.2247),  # Inverness
    ("night_offroad", "ie", 53.2707, -9.0568),  # Galway
    ("night_offroad", "fr", 45.1885, 5.7245),   # Grenoble / Alps
    ("night_offroad", "ch", 46.6863, 7.8632),   # Interlaken
    ("night_offroad", "it", 46.4983, 11.3548),  # Bolzano / Dolomites
    ("night_offroad", "es", 28.4636, -16.2518), # Tenerife
    ("night_offroad", "us", 40.7608, -111.8910),# Salt Lake City / Wasatch
    ("night_offroad", "us", 35.1983, -111.6513),# Flagstaff
    ("night_offroad", "us", 61.2181, -149.9003),# Anchorage
    ("night_offroad", "ca", 51.1784, -115.5708),# Banff
    ("night_offroad", "nz", -45.0312, 168.6626),# Queenstown
    ("night_offroad", "za", -33.9249, 18.4241), # Cape Town
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _flat_pixels(image: Image.Image) -> list[Any]:
    fn = getattr(image, "get_flattened_data", None)
    return list(fn()) if callable(fn) else list(image.getdata())


def compute_dhash(image: Image.Image) -> int:
    """Compute a 64-bit horizontal difference hash (dHash)."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = _flat_pixels(gray)
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def license_is_open(license_text: str) -> bool:
    low = (license_text or "").strip().lower()
    if not low:
        return False
    if any(tok in low for tok in DISALLOWED_LICENSE_TOKENS):
        return False
    return any(low.startswith(prefix) or prefix in low for prefix in ALLOWED_LICENSE_PREFIXES)


def wiki_is_outdoor_candidate(title: str, categories: str) -> bool:
    t_low = (title or "").lower()
    c_low = (categories or "").lower()
    if any(tok in t_low for tok in WIKI_BAD_TITLE_TOKENS):
        return False
    if any(tok in c_low for tok in WIKI_BAD_CATEGORY_TOKENS):
        return False
    combined = f"{t_low} {c_low}"
    return any(tok in combined for tok in WIKI_OUTDOOR_HINT_TOKENS)


def scan_jpeg_forbidden_markers(data: bytes) -> list[int]:
    """Return any APP1/APP2/APP13/COM markers present before SOS in JPEG bytes."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("not a JPEG stream")
    found: list[int] = []
    pos = 2
    n = len(data)
    while pos + 1 < n:
        if data[pos] != 0xFF:
            break
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            continue
        if marker == 0xDA:  # Start of Scan (image data begins)
            break
        if pos + 2 > n:
            break
        seg_len = int.from_bytes(data[pos:pos + 2], "big")
        if marker in JPEG_FORBIDDEN_MARKERS:
            found.append(marker)
        pos += max(seg_len, 2)
    return found


def strip_and_encode_jpeg(raw_bytes: bytes, dest: Path, *, center_crop: float = 1.0) -> tuple[int, int, str, int]:
    """Decode, exif-transpose, optional crop/resize, re-encode cleanly with zero metadata."""
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        rgb = ImageOps.exif_transpose(opened).convert("RGB")
        w, h = rgb.size
        if min(w, h) < MIN_SHORT_SIDE:
            raise ValueError(f"image too small: {w}x{h}")
        aspect = w / h
        if not (0.55 <= aspect <= 1.85):
            raise ValueError(f"unsuitable aspect ratio: {aspect:.2f}")
        if 0.0 < center_crop < 1.0:
            margin_x = int(w * (1.0 - center_crop) / 2.0)
            margin_y = int(h * (1.0 - center_crop) / 2.0)
            rgb = rgb.crop((margin_x, margin_y, w - margin_x, h - margin_y))
            w, h = rgb.size
        if max(w, h) > MAX_LONG_SIDE:
            rgb.thumbnail((MAX_LONG_SIDE, MAX_LONG_SIDE), Image.Resampling.LANCZOS)
            w, h = rgb.size
        # Fresh pixel copy so no PIL info/exif/icc carries over
        clean = Image.new("RGB", rgb.size)
        clean.putdata(_flat_pixels(rgb))
        buf = io.BytesIO()
        clean.save(buf, format="JPEG", quality=88, optimize=True)
        out_bytes = buf.getvalue()
        markers = scan_jpeg_forbidden_markers(out_bytes)
        if markers:
            raise ValueError(f"forbidden JPEG markers survived strip: {markers}")
        dhash = compute_dhash(clean)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}.", delete=False) as tf:
        tf.write(out_bytes)
        tmp_path = Path(tf.name)
    os.replace(tmp_path, dest)
    return w, h, hashlib.sha256(out_bytes).hexdigest(), dhash


def load_prior_index(prior_manifests: tuple[Path, ...] = PRIOR_MANIFESTS) -> dict[str, Any]:
    anchors: list[tuple[float, float]] = []
    ids: set[str] = set()
    sha256s: set[str] = set()
    dhashes: list[tuple[str, int]] = []
    manifest_counts: dict[str, int] = {}
    for mpath in prior_manifests:
        if not mpath.is_file():
            continue
        rows = load_manifest(mpath)
        manifest_counts[str(mpath)] = len(rows)
        for row in rows:
            anchors.append((row.gt_lat, row.gt_lon))
            ids.add(row.id)
            img_path = mpath.parent / row.image
            if img_path.is_file():
                sha256s.add(sha256_file(img_path))
                try:
                    with Image.open(img_path) as im:
                        dhashes.append((f"{mpath.parent.name}:{row.id}", compute_dhash(im)))
                except OSError:
                    pass
    return {
        "anchors": anchors,
        "ids": ids,
        "sha256s": sha256s,
        "dhashes": dhashes,
        "manifest_counts": manifest_counts,
    }


def _min_distance_m(lat: float, lon: float, anchors: list[tuple[float, float]]) -> float:
    if not anchors:
        return float("inf")
    return min(distance_m(lat, lon, a_lat, a_lon) for a_lat, a_lon in anchors)


def _min_dhash_dist(dhash: int, existing: list[tuple[str, int]]) -> int:
    if not existing:
        return 64
    return min(hamming_distance(dhash, h) for _, h in existing)


def _panoramax_bbox(lat: float, lon: float, radius_m: float) -> str:
    n_lat, _ = step_along_bearing(lat, lon, 0.0, radius_m)
    s_lat, _ = step_along_bearing(lat, lon, 180.0, radius_m)
    _, e_lon = step_along_bearing(lat, lon, 90.0, radius_m)
    _, w_lon = step_along_bearing(lat, lon, 270.0, radius_m)
    return f"{w_lon:.6f},{s_lat:.6f},{e_lon:.6f},{n_lat:.6f}"


def _fetch_panoramax_candidate(  # noqa: C901
    session: requests.Session,
    lat: float,
    lon: float,
    used_collections: set[str],
    used_features: set[str],
    producer_counts: dict[str, int],
    anchors: list[tuple[float, float]],
) -> dict[str, Any] | None:
    for radius_m in (1200.0, 4500.0):
        try:
            resp = session.get(
                PANORAMAX_SEARCH_URL,
                params={"bbox": _panoramax_bbox(lat, lon, radius_m), "limit": 25},
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            features = resp.json().get("features") or []
        except (requests.RequestException, ValueError):
            continue
        for feat in features:
            if not isinstance(feat, dict):
                continue
            fid = str(feat.get("id") or "").strip()
            col = str(feat.get("collection") or "").strip()
            if not fid or not col or fid in used_features or col in used_collections:
                continue
            props = feat.get("properties") or {}
            if props.get("geovisio:status") not in (None, "ready"):
                continue
            if props.get("geovisio:visibility") not in (None, "anyone"):
                continue
            lic = str(props.get("license") or "").strip()
            if not license_is_open(lic):
                continue
            dt = str(props.get("datetime") or "").strip()
            if not dt or len(dt) < 10:
                continue
            acc = props.get("quality:horizontal_accuracy")
            if isinstance(acc, (int, float)) and acc > 30.0:
                continue
            orient = props.get("pers:interior_orientation") or {}
            if orient.get("field_of_view") == 360:
                continue
            dims = orient.get("sensor_array_dimensions")
            if isinstance(dims, list) and len(dims) == 2 and all(isinstance(x, (int, float)) and x > 0 for x in dims):
                if dims[0] / dims[1] >= 1.9:
                    continue
            producer = str(props.get("geovisio:producer") or "").strip()
            if not producer:
                provs = feat.get("providers") or []
                if provs and isinstance(provs[0], dict):
                    producer = str(provs[0].get("name") or "").strip()
            if producer and producer_counts.get(producer, 0) >= 2:
                continue
            coords = (feat.get("geometry") or {}).get("coordinates")
            if not isinstance(coords, list) or len(coords) < 2:
                continue
            f_lon, f_lat = float(coords[0]), float(coords[1])
            if too_close(f_lat, f_lon, anchors, MIN_SEPARATION_M):
                continue
            assets = feat.get("assets") or {}
            img_url = (assets.get("sd") or {}).get("href") or (assets.get("hd") or {}).get("href") or props.get("geovisio:image")
            if not isinstance(img_url, str) or not img_url.startswith("https://"):
                continue
            try:
                img_resp = session.get(img_url, timeout=20)
                if img_resp.status_code != 200 or len(img_resp.content) < 12_000:
                    continue
            except requests.RequestException:
                continue
            return {
                "raw_bytes": img_resp.content,
                "lat": round(f_lat, 6),
                "lon": round(f_lon, 6),
                "source": "panoramax",
                "capture_relation": "same_provider",
                "source_id": fid,
                "sequence_id": col,
                "uploader": producer or "unknown",
                "license": lic,
                "capture_date": dt,
                "raw_url": img_url,
                "center_crop": 0.88,
            }
    return None


def _normalize_wiki_date(dt_orig: str, upload_ts: str) -> str:
    clean = re.sub(r"<[^>]+>", "", dt_orig or "").strip()
    m_iso = re.search(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b", clean)
    if m_iso:
        return m_iso.group(1)
    m_colon = re.search(r"\b((?:19|20)\d{2}):(\d{2}):(\d{2})\b", clean)
    if m_colon:
        return f"{m_colon.group(1)}-{m_colon.group(2)}-{m_colon.group(3)}"
    m_ts = re.search(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b", upload_ts or "")
    return m_ts.group(1) if m_ts else ""


def _wiki_get(session: requests.Session, params: dict[str, Any]) -> requests.Response | None:
    for attempt in range(2):
        try:
            resp = session.get(WIKI_API_URL, params=params, timeout=15)
        except requests.RequestException:
            return None
        if resp.status_code == 429 and attempt == 0:
            time.sleep(2.5)
            continue
        return resp
    return None


def _fetch_wikimedia_candidate(  # noqa: C901
    session: requests.Session,
    lat: float,
    lon: float,
    used_pageids: set[str],
    uploader_counts: dict[str, int],
    anchors: list[tuple[float, float]],
) -> dict[str, Any] | None:
    r = _wiki_get(
        session,
        {
            "action": "query",
            "list": "geosearch",
            "gscoord": f"{lat:.6f}|{lon:.6f}",
            "gsradius": 8000,
            "gslimit": 25,
            "gsnamespace": 6,
            "format": "json",
        },
    )
    if r is None or r.status_code != 200:
        return None
    try:
        hits = r.json().get("query", {}).get("geosearch", [])
    except ValueError:
        return None

    filtered_hits: list[dict[str, Any]] = []
    for hit in hits:
        pageid = str(hit.get("pageid") or "")
        title = str(hit.get("title") or "")
        if not pageid or pageid in used_pageids:
            continue
        h_lat, h_lon = float(hit["lat"]), float(hit["lon"])
        if too_close(h_lat, h_lon, anchors, MIN_SEPARATION_M):
            continue
        if any(tok in title.lower() for tok in WIKI_BAD_TITLE_TOKENS):
            continue
        filtered_hits.append(hit)
    if not filtered_hits:
        return None

    # Batch imageinfo lookup (1 API call for up to 25 candidates)
    hit_by_pid = {str(h["pageid"]): h for h in filtered_hits[:25]}
    r2 = _wiki_get(
        session,
        {
            "action": "query",
            "pageids": "|".join(hit_by_pid.keys()),
            "prop": "imageinfo",
            "iiprop": "url|mime|size|timestamp|user|extmetadata",
            "iiurlwidth": 1280,
            "format": "json",
        },
    )
    if r2 is None or r2.status_code != 200:
        return None
    try:
        pages = r2.json().get("query", {}).get("pages", {})
    except ValueError:
        return None

    for pid, hit in hit_by_pid.items():
        page = pages.get(pid) or {}
        ii_list = page.get("imageinfo") or []
        if not ii_list:
            continue
        ii = ii_list[0]
        title = str(hit.get("title") or "")
        mime = str(ii.get("mime") or "").lower()
        if mime not in ("image/jpeg", "image/png"):
            continue
        w, h = int(ii.get("width") or 0), int(ii.get("height") or 0)
        if min(w, h) < MIN_SHORT_SIDE or not (0.55 <= (w / max(h, 1)) <= 1.85):
            continue
        uploader = str(ii.get("user") or "").strip()
        if uploader and uploader_counts.get(uploader, 0) >= 2:
            continue
        em = ii.get("extmetadata") or {}
        lic = str((em.get("LicenseShortName") or {}).get("value") or "").strip()
        if not license_is_open(lic):
            continue
        cats = str((em.get("Categories") or {}).get("value") or "")
        if not wiki_is_outdoor_candidate(title, cats):
            continue
        dt_orig = str((em.get("DateTimeOriginal") or {}).get("value") or "").strip()
        dt = _normalize_wiki_date(dt_orig, str(ii.get("timestamp") or ""))
        if not dt:
            continue
        if int(dt[:4]) < 2005:
            continue
        url = ii.get("thumburl") or ii.get("url")
        if not isinstance(url, str) or not url.startswith("https://"):
            continue
        try:
            img_resp = session.get(url, timeout=20)
            if img_resp.status_code == 429:
                time.sleep(2.5)
                img_resp = session.get(url, timeout=20)
            if img_resp.status_code != 200 or len(img_resp.content) < 12_000:
                continue
        except requests.RequestException:
            continue
        return {
            "raw_bytes": img_resp.content,
            "lat": round(float(hit["lat"]), 6),
            "lon": round(float(hit["lon"]), 6),
            "source": "wikimedia/cc",
            "capture_relation": "independent_capture",
            "source_id": f"pageid:{pid}",
            "sequence_id": f"pageid:{pid}",
            "uploader": uploader or "unknown",
            "license": lic,
            "capture_date": dt,
            "raw_url": url,
            "wiki_title": title,
            "center_crop": 1.0,
        }
    return None


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_holdout(  # noqa: C901
    out_dir: Path,
    *,
    target_independent: int = 40,
    target_same_provider: int = 40,
    seed: int = 20261214,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    prior = load_prior_index()
    prior_anchors: list[tuple[float, float]] = list(prior["anchors"])
    all_anchors: list[tuple[float, float]] = list(prior["anchors"])
    seen_sha256: set[str] = set(prior["sha256s"])
    all_dhashes: list[tuple[str, int]] = list(prior["dhashes"])

    used_collections: set[str] = set()
    used_features: set[str] = set()
    used_pageids: set[str] = set()
    pano_producers: dict[str, int] = {}
    wiki_uploaders: dict[str, int] = {}

    rng = random.Random(seed)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    seeds_list = list(HOLDOUT_SEEDS)
    rng.shuffle(seeds_list)

    collected: list[dict[str, Any]] = []
    counts = {"independent_capture": 0, "same_provider": 0}
    stratum_counts: dict[str, int] = {}
    stratum_target = (target_independent + target_same_provider) // 5 + 4

    def try_accept(cand: dict[str, Any], stratum: str, cc: str) -> bool:
        idx = len(collected) + 1
        row_id = f"h{idx:03d}"
        rel_img = f"images/{row_id}.jpg"
        dest = out_dir / rel_img
        try:
            w, h, img_sha, dhash = strip_and_encode_jpeg(
                cand["raw_bytes"], dest, center_crop=cand["center_crop"],
            )
        except (OSError, ValueError):
            dest.unlink(missing_ok=True)
            return False
        if img_sha in seen_sha256 or _min_dhash_dist(dhash, all_dhashes) < DHASH_MIN_HAMMING:
            dest.unlink(missing_ok=True)
            return False
        min_prior_m = _min_distance_m(cand["lat"], cand["lon"], prior_anchors)
        min_all_m = _min_distance_m(cand["lat"], cand["lon"], all_anchors)
        if min_all_m < MIN_SEPARATION_M:
            dest.unlink(missing_ok=True)
            return False

        seen_sha256.add(img_sha)
        all_anchors.append((cand["lat"], cand["lon"]))
        all_dhashes.append((row_id, dhash))
        if cand["capture_relation"] == "same_provider":
            used_features.add(cand["source_id"])
            used_collections.add(cand["sequence_id"])
            pano_producers[cand["uploader"]] = pano_producers.get(cand["uploader"], 0) + 1
        else:
            used_pageids.add(cand["source_id"].removeprefix("pageid:"))
            wiki_uploaders[cand["uploader"]] = wiki_uploaders.get(cand["uploader"], 0) + 1

        counts[cand["capture_relation"]] += 1
        stratum_counts[stratum] = stratum_counts.get(stratum, 0) + 1
        collected.append({
            "manifest": ManifestRow(
                id=row_id,
                image=rel_img,
                gt_lat=cand["lat"],
                gt_lon=cand["lon"],
                tags=(stratum, cc, cand["capture_relation"]),
                source=cand["source"],
            ),
            "provenance": {
                "id": row_id,
                "image": rel_img,
                "gt_lat": cand["lat"],
                "gt_lon": cand["lon"],
                "stratum": stratum,
                "country_code": cc,
                "source": cand["source"],
                "capture_relation": cand["capture_relation"],
                "source_id": cand["source_id"],
                "sequence_id": cand["sequence_id"],
                "uploader": cand["uploader"],
                "license": cand["license"],
                "capture_date": cand["capture_date"],
                "raw_url": cand["raw_url"],
                "width": w,
                "height": h,
                "image_sha256": img_sha,
                "dhash_hex": f"{dhash:016x}",
                "min_dist_prior_m": round(min_prior_m, 1),
            },
        })
        print(
            f"[{len(collected):02d}/{target_independent + target_same_provider}] "
            f"{row_id} {cand['capture_relation']} {cand['source']} {stratum}/{cc} "
            f"lic={cand['license']} date={cand['capture_date'][:10]} "
            f"prior_dist={min_prior_m / 1000:.1f}km",
            flush=True,
        )
        return True

    # Pass 1: round-robin across seeds for balanced strata & both arms
    for round_idx in range(6):
        if (counts["independent_capture"] >= target_independent
                and counts["same_provider"] >= target_same_provider):
            break
        for stratum, cc, base_lat, base_lon in seeds_list:
            if (counts["independent_capture"] >= target_independent
                    and counts["same_provider"] >= target_same_provider):
                break
            if round_idx < 3 and stratum_counts.get(stratum, 0) >= stratum_target:
                continue
            lat, lon = step_along_bearing(
                base_lat, base_lon, rng.uniform(0.0, 360.0), rng.uniform(300.0, 12_000.0),
            )
            if too_close(lat, lon, all_anchors, MIN_SEPARATION_M):
                continue
            need_same = counts["same_provider"] < target_same_provider
            need_indep = counts["independent_capture"] < target_independent
            if need_same and (not need_indep or counts["same_provider"] <= counts["independent_capture"]):
                cand = _fetch_panoramax_candidate(
                    session, lat, lon, used_collections, used_features, pano_producers, all_anchors,
                )
                if cand and try_accept(cand, stratum, cc):
                    time.sleep(0.15)
                    continue
            if need_indep:
                cand = _fetch_wikimedia_candidate(
                    session, lat, lon, used_pageids, wiki_uploaders, all_anchors,
                )
                if cand and try_accept(cand, stratum, cc):
                    time.sleep(0.15)
                    continue
            if need_same:
                cand = _fetch_panoramax_candidate(
                    session, lat, lon, used_collections, used_features, pano_producers, all_anchors,
                )
                if cand and try_accept(cand, stratum, cc):
                    time.sleep(0.15)

    manifest_path = out_dir / "manifest.jsonl"
    blind_path = out_dir / "blind_inputs.jsonl"
    prov_path = out_dir / "provenance.jsonl"

    manifest_lines = [json.dumps(asdict(item["manifest"]), sort_keys=True) for item in collected]
    blind_lines = [
        json.dumps({"id": item["manifest"].id, "image": item["manifest"].image}, sort_keys=True)
        for item in collected
    ]
    prov_lines = [json.dumps(item["provenance"], sort_keys=True) for item in collected]

    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    blind_path.write_text("\n".join(blind_lines) + "\n", encoding="utf-8")
    prov_path.write_text("\n".join(prov_lines) + "\n", encoding="utf-8")
    os.chmod(manifest_path, 0o600)
    os.chmod(prov_path, 0o600)

    verification = verify_holdout(out_dir)

    freeze_doc = {
        "schema_version": 1,
        "dataset": "holdout_v1",
        "frozen_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_commit": _git_head(),
        "collector": "scripts/build_holdout_v1.py",
        "collector_command": (
            f"python3 scripts/build_holdout_v1.py --out {out_dir} "
            f"--independent {target_independent} --same-provider {target_same_provider} --seed {seed}"
        ),
        "seed": seed,
        "target_counts": {
            "total": target_independent + target_same_provider,
            "independent_capture": target_independent,
            "same_provider": target_same_provider,
        },
        "actual_counts": verification["counts"],
        "sources": {
            "wikimedia_commons": {
                "api": WIKI_API_URL,
                "capture_relation": "independent_capture",
                "license_policy": "CC0 / CC-BY / CC-BY-SA / Public Domain only (verified per item)",
                "date_policy": "DateTimeOriginal or upload timestamp >= 2005",
            },
            "panoramax": {
                "api": PANORAMAX_SEARCH_URL,
                "capture_relation": "same_provider",
                "license_policy": "CC0 / etalab-2.0 / CC-BY-SA only (verified per item)",
                "date_policy": "STAC properties.datetime required",
            },
        },
        "eligibility_and_dedup": {
            "min_spatial_separation_m": MIN_SEPARATION_M,
            "excluded_prior_manifests": prior["manifest_counts"],
            "dhash_min_hamming": DHASH_MIN_HAMMING,
            "max_per_panoramax_collection": 1,
            "max_per_wikimedia_pageid": 1,
            "max_per_uploader": 2,
            "exif_stripped": True,
            "opaque_filenames": "images/h001.jpg..hNNN.jpg",
        },
        "answer_isolation": {
            "model_facing_index": "blind_inputs.jsonl (id + opaque image path only)",
            "scorer_only_files": ["manifest.jsonl (chmod 0600)", "provenance.jsonl (chmod 0600)"],
            "rules": [
                "Never pass manifest.jsonl, provenance.jsonl, tags, source, or coordinates to any solver/agent/model prompt.",
                "Feed only blind_inputs.jsonl + images/h*.jpg to inference runners.",
                f"Score predictions offline via scripts/eval_blind.py --manifest {out_dir / 'manifest.jsonl'} --rescore <pred.json>.",
            ],
        },
        "hashes": {
            "manifest_sha256": sha256_file(manifest_path),
            "blind_inputs_sha256": sha256_file(blind_path),
            "provenance_sha256": sha256_file(prov_path),
        },
        "verification": verification,
    }
    (out_dir / "FREEZE.json").write_text(
        json.dumps(freeze_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    _write_local_readme(out_dir, freeze_doc)
    return freeze_doc


def _write_local_readme(out_dir: Path, freeze_doc: dict[str, Any]) -> None:
    c = freeze_doc["actual_counts"]
    h = freeze_doc["hashes"]
    v = freeze_doc["verification"]
    lines = [
        "# Geo Rails `holdout_v1` (Frozen Local Holdout)",
        "",
        f"- **Frozen at (UTC):** `{freeze_doc['frozen_at_utc']}`",
        f"- **Repo commit:** `{freeze_doc['repo_commit']}`",
        f"- **Total images:** `{c['total']}` (`independent_capture`: `{c['by_capture_relation'].get('independent_capture', 0)}`, `same_provider`: `{c['by_capture_relation'].get('same_provider', 0)}`)",
        f"- **Manifest SHA-256:** `{h['manifest_sha256']}`",
        f"- **Blind inputs SHA-256:** `{h['blind_inputs_sha256']}`",
        f"- **Provenance SHA-256:** `{h['provenance_sha256']}`",
        "",
        "## Counts",
        f"- **By source:** `{json.dumps(c['by_source'], sort_keys=True)}`",
        f"- **By stratum:** `{json.dumps(c['by_stratum'], sort_keys=True)}`",
        f"- **By license:** `{json.dumps(c['by_license'], sort_keys=True)}`",
        "",
        "## Verification Summary",
        f"- **All checks passed:** `{v['ok']}`",
        f"- **Min spatial distance to prior eval sets:** `{v['min_dist_to_prior_m']} m` (threshold `{MIN_SEPARATION_M} m`)",
        f"- **Min pairwise spatial distance within holdout:** `{v['min_pairwise_dist_m']} m`",
        f"- **Min dHash Hamming distance to prior sets:** `{v['min_dhash_to_prior']}` (threshold `>= {DHASH_MIN_HAMMING}`)",
        f"- **Min pairwise dHash Hamming distance:** `{v['min_pairwise_dhash']}`",
        f"- **EXIF / forbidden JPEG markers found:** `{v['exif_or_marker_violations']}`",
        f"- **Prior ID collisions:** `{v['prior_id_collisions']}`",
        f"- **Exact SHA-256 collisions:** `{v['sha256_collisions']}`",
        "",
        "## Answer-Isolation Protocol",
        "- Model/solver input MUST read only `blind_inputs.jsonl` + `images/h*.jpg`.",
        "- `manifest.jsonl` and `provenance.jsonl` are `chmod 0600` scorer/audit-only files and must never enter any model prompt or tool workspace.",
        "- Offline scoring command:",
        "  ```bash",
        f"  python3 scripts/eval_blind.py --manifest {out_dir / 'manifest.jsonl'} --rescore <predictions.json>",
        "  ```",
        "",
        "## Re-verify Command",
        "```bash",
        f"python3 scripts/build_holdout_v1.py --verify {out_dir}",
        "```",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def verify_holdout(  # noqa: C901
    out_dir: Path,
    *,
    prior_manifests: tuple[Path, ...] = PRIOR_MANIFESTS,
) -> dict[str, Any]:
    manifest_path = out_dir / "manifest.jsonl"
    blind_path = out_dir / "blind_inputs.jsonl"
    prov_path = out_dir / "provenance.jsonl"

    rows = load_manifest(manifest_path)
    blind_rows = [json.loads(line) for line in blind_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prov_rows = [json.loads(line) for line in prov_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    prior = load_prior_index(prior_manifests)
    errors: list[str] = []

    if len(blind_rows) != len(rows):
        errors.append(f"blind_inputs count {len(blind_rows)} != manifest count {len(rows)}")
    if len(prov_rows) != len(rows):
        errors.append(f"provenance count {len(prov_rows)} != manifest count {len(rows)}")

    for b in blind_rows:
        if set(b.keys()) != {"id", "image"}:
            errors.append(f"blind_inputs leak keys in {b.get('id')}: {sorted(b.keys())}")

    prior_id_collisions = sum(1 for r in rows if r.id in prior["ids"])
    if prior_id_collisions:
        errors.append(f"prior ID collisions: {prior_id_collisions}")

    holdout_shas: list[str] = []
    holdout_dhashes: list[tuple[str, int]] = []
    exif_violations = 0
    missing_files = 0
    sha_collisions = 0
    min_dist_prior = float("inf")
    min_dhash_prior = 64

    for r in rows:
        img_path = out_dir / r.image
        if not img_path.is_file():
            missing_files += 1
            errors.append(f"missing image: {img_path}")
            continue
        raw = img_path.read_bytes()
        if scan_jpeg_forbidden_markers(raw):
            exif_violations += 1
            errors.append(f"forbidden JPEG marker in {r.id}")
        with Image.open(io.BytesIO(raw)) as im:
            if len(im.getexif()) > 0:
                exif_violations += 1
                errors.append(f"EXIF present in {r.id}")
            dh = compute_dhash(im)
        sha = hashlib.sha256(raw).hexdigest()
        if sha in prior["sha256s"] or sha in holdout_shas:
            sha_collisions += 1
            errors.append(f"SHA-256 collision on {r.id}")
        holdout_shas.append(sha)
        holdout_dhashes.append((r.id, dh))
        d_prior = _min_distance_m(r.gt_lat, r.gt_lon, prior["anchors"])
        min_dist_prior = min(min_dist_prior, d_prior)
        if d_prior < MIN_SEPARATION_M:
            errors.append(f"{r.id} too close to prior anchor: {d_prior:.1f}m")
        dh_prior = _min_dhash_dist(dh, prior["dhashes"])
        min_dhash_prior = min(min_dhash_prior, dh_prior)
        if dh_prior < DHASH_MIN_HAMMING:
            errors.append(f"{r.id} near-duplicate dHash vs prior: hamming={dh_prior}")

    min_pairwise_dist = float("inf")
    min_pairwise_dhash = 64
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            d = distance_m(rows[i].gt_lat, rows[i].gt_lon, rows[j].gt_lat, rows[j].gt_lon)
            min_pairwise_dist = min(min_pairwise_dist, d)
            if d < MIN_SEPARATION_M:
                errors.append(f"pairwise too close: {rows[i].id}-{rows[j].id} ({d:.1f}m)")
            hd = hamming_distance(holdout_dhashes[i][1], holdout_dhashes[j][1])
            min_pairwise_dhash = min(min_pairwise_dhash, hd)
            if hd < DHASH_MIN_HAMMING:
                errors.append(f"pairwise near-duplicate dHash: {rows[i].id}-{rows[j].id} (hamming={hd})")

    by_source: dict[str, int] = {}
    by_stratum: dict[str, int] = {}
    by_rel: dict[str, int] = {}
    by_lic: dict[str, int] = {}
    seq_ids: list[str] = []
    for p in prov_rows:
        by_source[p["source"]] = by_source.get(p["source"], 0) + 1
        by_stratum[p["stratum"]] = by_stratum.get(p["stratum"], 0) + 1
        by_rel[p["capture_relation"]] = by_rel.get(p["capture_relation"], 0) + 1
        by_lic[p["license"]] = by_lic.get(p["license"], 0) + 1
        seq_ids.append(f"{p['source']}:{p['sequence_id']}")
        if not license_is_open(p.get("license", "")):
            errors.append(f"non-open license in {p['id']}: {p.get('license')}")
        if not p.get("capture_date"):
            errors.append(f"missing capture_date in {p['id']}")
    if len(seq_ids) != len(set(seq_ids)):
        errors.append("duplicate sequence_id / pageid detected")

    return {
        "ok": not errors,
        "errors": errors,
        "counts": {
            "total": len(rows),
            "by_source": by_source,
            "by_stratum": by_stratum,
            "by_capture_relation": by_rel,
            "by_license": by_lic,
        },
        "missing_files": missing_files,
        "exif_or_marker_violations": exif_violations,
        "prior_id_collisions": prior_id_collisions,
        "sha256_collisions": sha_collisions,
        "min_dist_to_prior_m": round(min_dist_prior, 1) if min_dist_prior != float("inf") else None,
        "min_pairwise_dist_m": round(min_pairwise_dist, 1) if min_pairwise_dist != float("inf") else None,
        "min_dhash_to_prior": min_dhash_prior,
        "min_pairwise_dhash": min_pairwise_dhash,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--independent", type=int, default=40)
    parser.add_argument("--same-provider", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--verify", type=Path, default=None, help="Verify an existing holdout directory")
    args = parser.parse_args(argv)
    if args.verify is not None:
        res = verify_holdout(args.verify.expanduser())
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["ok"] else 1
    freeze_doc = build_holdout(
        args.out.expanduser(),
        target_independent=args.independent,
        target_same_provider=args.same_provider,
        seed=args.seed,
    )
    print(json.dumps(freeze_doc["verification"], indent=2, sort_keys=True))
    return 0 if freeze_doc["verification"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
