"""Global heritage narrowing (Wikidata P1435) and UK LBC/appeal PDF sightline exhaust."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

from . import planning_photos
from ._offstreet_safe import GEO_HEADERS, safe_float, safe_get, validate_geo

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
TIMEOUT = 18.0
_NHLE_RE = re.compile(r"\b(?:list\s*entry(?:\s*(?:no\.?|number))?\s*[:#]?\s*|nhle\s*[:#]?\s*)(1\d{6})\b", re.IGNORECASE)
_POSTCODE_RE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2})\b")
_SIGHTLINE_RE = re.compile(
    r"\b(?:(?:north|south|east|west|north-?east|north-?west|south-?east|south-?west)"
    r"\s+(?:elevation|facade|aspect|wall|boundary|view)|"
    r"looking\s+(?:north|south|east|west|north-?east|north-?west|south-?east|south-?west)|"
    r"rear\s+(?:courtyard|elevation|yard|mews|alley|lightwell))\b",
    re.IGNORECASE,
)


def parse_sightline_text(text: str) -> dict[str, list[str]]:
    """Extract NHLE list-entry IDs, UK postcodes, and cardinal/courtyard sightlines."""
    nhle = list(dict.fromkeys(_NHLE_RE.findall(text)))
    postcodes = list(dict.fromkeys(" ".join(m.split()) for m in _POSTCODE_RE.findall(text)))
    sightlines = list(dict.fromkeys(" ".join(m.split()) for m in _SIGHTLINE_RE.findall(text)))
    return {
        "nhle_entries": nhle[:12],
        "postcodes": postcodes[:12],
        "sightlines": sightlines[:16],
    }


def extract_pdf_sightlines(pdf_path: str | Path) -> dict[str, list[str]]:
    """Run poppler pdftotext on a planning/appeal PDF and parse location/sightline cues."""
    pdf = Path(pdf_path)
    pdftotext = shutil.which("pdftotext")
    if not pdftotext or not pdf.is_file() or pdf.stat().st_size == 0 or pdf.stat().st_size > planning_photos.MAX_PDF_BYTES:
        return {"nhle_entries": [], "postcodes": [], "sightlines": []}
    try:
        proc = subprocess.run(
            [pdftotext, "-f", "1", "-l", "15", str(pdf), "-"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return {"nhle_entries": [], "postcodes": [], "sightlines": []}
    if proc.returncode != 0 or not proc.stdout:
        return {"nhle_entries": [], "postcodes": [], "sightlines": []}
    return parse_sightline_text(proc.stdout[:40000])


def _entity_text(ent: dict[str, Any], qid: str) -> tuple[str, str]:
    labels = ent.get("labels") if isinstance(ent.get("labels"), dict) else {}
    descs = ent.get("descriptions") if isinstance(ent.get("descriptions"), dict) else {}
    en_lbl = labels.get("en") if isinstance(labels.get("en"), dict) else (labels.get("mul") if isinstance(labels.get("mul"), dict) else {})
    en_desc = descs.get("en") if isinstance(descs.get("en"), dict) else {}
    return str(en_lbl.get("value") or qid), str(en_desc.get("value") or "")


def query_global_heritage(
    lat: float,
    lon: float,
    radius_m: float = 400.0,
    *,
    keywords: Sequence[str] = (),
    max_results: int = 15,
    session: Any = None,
) -> list[dict[str, Any]]:
    """Query Wikidata geosearch + P1435 heritage claims for worldwide architectural narrowing."""
    validate_geo(lat, lon, radius_m)
    if max_results <= 0:
        return []
    http = session or requests.Session()
    g_url = f"{WIKIDATA_API}?{urlencode({'action': 'query', 'list': 'geosearch', 'gscoord': f'{lat:.6f}|{lon:.6f}', 'gsradius': max(10, min(10000, int(radius_m))), 'gslimit': 35, 'format': 'json'})}"
    g_resp, _ = safe_get(http, g_url, headers=GEO_HEADERS, timeout=TIMEOUT, allowed_hosts=("wikidata.org",), max_bytes=5 * 1024 * 1024)
    g_json = g_resp.json()
    q_obj = g_json.get("query") if isinstance(g_json, dict) else None
    rows = q_obj.get("geosearch") if isinstance(q_obj, dict) else None
    if not isinstance(rows, list):
        return []
    qids = [str(r["title"]) for r in rows if isinstance(r, dict) and str(r.get("title", "")).startswith("Q")]
    if not qids:
        return []
    e_url = f"{WIKIDATA_API}?{urlencode({'action': 'wbgetentities', 'ids': '|'.join(qids[:35]), 'props': 'labels|descriptions|claims', 'languages': 'en', 'format': 'json'})}"
    e_resp, _ = safe_get(http, e_url, headers=GEO_HEADERS, timeout=TIMEOUT, allowed_hosts=("wikidata.org",), max_bytes=5 * 1024 * 1024)
    e_json = e_resp.json()
    entities = e_json.get("entities") if isinstance(e_json, dict) else None
    if not isinstance(entities, dict):
        return []
    low_kw = [k.strip().lower() for k in keywords if k.strip()]
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        qid = str(row.get("title") or "")
        rlat, rlon = safe_float(row.get("lat")), safe_float(row.get("lon"))
        ent = entities.get(qid)
        if rlat is None or rlon is None or not isinstance(ent, dict):
            continue
        label, desc = _entity_text(ent, qid)
        claims = ent.get("claims") if isinstance(ent.get("claims"), dict) else {}
        is_heritage = bool(claims.get("P1435") or claims.get("P149"))
        hay = f"{label} {desc}".lower()
        matched = [k for k in low_kw if k in hay]
        if not is_heritage and not matched:
            continue
        out.append({
            "qid": qid, "label": label, "description": desc[:200],
            "lat": round(rlat, 6), "lon": round(rlon, 6),
            "distance_m": round(safe_float(row.get("dist")) or 0.0, 2),
            "is_heritage": is_heritage, "keyword_hits": len(matched), "matched_keywords": matched,
        })
    out.sort(key=lambda r: (-int(r["keyword_hits"]), -int(r["is_heritage"]), float(r["distance_m"])))
    return out[:max_results]


def _harvest_pdf(
    http: Any,
    app: dict[str, Any],
    doc: dict[str, Any],
    root: Path,
    *,
    prefix: str,
    remaining: int,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    try:
        _, raw = safe_get(http, doc["url"], headers=planning_photos.HTTP_HEADERS, timeout=TIMEOUT, max_bytes=planning_photos.MAX_PDF_BYTES)
    except (requests.RequestException, RuntimeError, OSError, ValueError):
        return [], None
    if not raw:
        return [], None
    with tempfile.TemporaryDirectory() as tmp:
        pdf_file = Path(tmp) / "doc.pdf"
        pdf_file.write_bytes(raw)
        cues = extract_pdf_sightlines(pdf_file)
        sight = (
            {"address": app["address"], "app_uid": app["uid"], "doc_title": doc["title"], **cues}
            if cues["nhle_entries"] or cues["sightlines"]
            else None
        )
        paths = planning_photos.extract_pdf_photos(pdf_file, root, max_images=remaining, prefix=prefix)
    views = [
        {
            "source": "doc_exhaust", "path": str(p), "lat": app["lat"], "lon": app["lon"],
            "heading": 0.0, "panoid": app["uid"], "distance_m": app["distance_m"],
            "address": app["address"], "doc_title": doc["title"], "status": "ok",
        }
        for p in paths
    ]
    return views, sight


def fetch_lbc_and_appeal_docs(
    lat: float,
    lon: float,
    out_dir: str | Path,
    *,
    radius_m: float = 350.0,
    max_apps: int = 5,
    max_photos: int = 8,
    session: Any = None,
) -> dict[str, Any]:
    """Harvest UK Listed Building Consent / appeal PDFs for both site photos and sightline cues."""
    validate_geo(lat, lon, radius_m)
    if max_apps <= 0 or max_photos <= 0:
        return {"views": [], "count": 0, "sightlines": [], "errors": {}}
    http = session or planning_photos._default_session()
    apps = planning_photos.search_planit_applications(
        lat, lon, radius_m=radius_m,
        keywords=("listed", "heritage", "appeal", "conservation", "rear"),
        max_apps=max_apps, session=http,
    )
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    views: list[dict[str, Any]] = []
    sightlines: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for a_idx, app in enumerate(apps):
        if len(views) >= max_photos:
            break
        try:
            docs = planning_photos.discover_document_links(app["url"], session=http)
        except (requests.RequestException, RuntimeError, OSError, ValueError) as exc:
            errors[app["uid"] or f"app_{a_idx}"] = f"{type(exc).__name__}: {exc}"
            continue
        for d_idx, doc in enumerate(docs[:2]):
            if len(views) >= max_photos:
                break
            v_add, sight = _harvest_pdf(
                http, app, doc, root, prefix=f"lbc_{a_idx}_{d_idx}", remaining=max_photos - len(views)
            )
            views.extend(v_add)
            if sight is not None:
                sightlines.append(sight)
    return {"views": views, "count": len(views), "sightlines": sightlines[:10], "errors": errors}
