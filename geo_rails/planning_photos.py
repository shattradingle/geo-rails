"""UK council planning-portal rear-elevation and courtyard site-photo harvester."""

from __future__ import annotations

import html
import logging
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse, urlsplit, urlunsplit

import numpy as np
import requests
from PIL import Image

from ._offstreet_safe import (
    decode_image_bytes,
    is_safe_public_url,
    safe_float,
    safe_output_path,
    safe_stem,
    validate_geo,
)
from ._street_errors import StreetApiError
from ._street_render import TIMEOUT, _save_ok
from .geo_math import distance_m

logger = logging.getLogger(__name__)
PLANIT_URL = "https://www.planit.org.uk/api/applics/json"
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-GB,en;q=0.9",
}
MAX_PDF_BYTES = 20 * 1024 * 1024

_APP_BOOST_RE = re.compile(
    r"\b(rear|courtyard|mews|elevation|extension|listed|heritage|facade|"
    r"conservation|roof|brick|alteration|external|yard|lightwell|dormer)\b",
    re.IGNORECASE,
)
_DOC_BOOST_RE = re.compile(
    r"(photo|existing|site.?view|design.?and.?access|heritage|context|"
    r"courtyard|rear|elevation|facade|external|street.?scene)",
    re.IGNORECASE,
)
_DOC_SKIP_RE = re.compile(
    r"(decision|delegated|application.?form|neighbour|consultation|"
    r"\back\b|acknowledg|certificate|cil\b|fee|committee|comment|objection|"
    r"observation|validation|checklist|notice|correspondence)",
    re.IGNORECASE,
)
_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_HREF_RE = re.compile(r'href\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


def _default_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HTTP_HEADERS)
    return session


def is_real_photograph(image: Image.Image, *, min_dim: int = 240) -> bool:
    """Distinguish real site photographs from CAD line drawings and scanned letters."""
    rgb = image.convert("RGB")
    if min(rgb.size) < min_dim:
        return False
    arr = np.asarray(rgb, dtype=np.float32)
    if float(np.mean(np.all(arr > 240.0, axis=-1))) > 0.65:
        return False
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    if float(np.mean((gray < 25.0) | (gray > 235.0))) > 0.72:
        return False
    sat = np.max(arr, axis=-1) - np.min(arr, axis=-1)
    if float(np.mean(sat)) < 8.0 and float(np.std(gray)) < 35.0:
        return False
    return float(np.std(gray)) >= 14.0


def _dhash(image: Image.Image) -> int:
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    bits = small[:, 1:] > small[:, :-1]
    val = 0
    for bit in bits.flat:
        val = (val << 1) | int(bit)
    return val


def _extract_coords(rec: dict[str, Any]) -> tuple[float, float] | None:
    loc = rec.get("location")
    if isinstance(loc, dict):
        coords = loc.get("coordinates")
        if isinstance(coords, list) and len(coords) >= 2:
            lon, lat = safe_float(coords[0]), safe_float(coords[1])
            if lat is not None and lon is not None and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                return lat, lon
    lat, lon = safe_float(rec.get("location_y")), safe_float(rec.get("location_x"))
    if lat is not None and lon is not None and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
        return lat, lon
    return None


def search_planit_applications(
    lat: float, lon: float, radius_m: float = 300.0, *,
    keywords: Sequence[str] = (), max_apps: int = 12,
    start_date: str = "2018-01-01", session: Any = None,
) -> list[dict[str, Any]]:
    """Query UK PlanIt API for nearby planning applications, ranked for photo richness."""
    validate_geo(lat, lon, radius_m)
    if max_apps <= 0:
        return []
    http = session or _default_session()
    krad = max(0.05, min(2.0, radius_m / 1000.0))
    params: dict[str, Any] = {
        "lat": f"{lat:.6f}", "lng": f"{lon:.6f}", "krad": f"{krad:.3f}",
        "pg_sz": max(20, min(80, max_apps * 4)),
    }
    if start_date:
        params["start_date"] = start_date
    if keywords:
        params["search"] = " OR ".join(k.strip() for k in keywords if k.strip())
    reply = http.get(PLANIT_URL, params=params, headers=HTTP_HEADERS, timeout=TIMEOUT)
    reply.raise_for_status()
    payload = reply.json()
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        return []
    ranked: list[tuple[tuple[int, int, int, float], dict[str, Any]]] = []
    for rec in records:
        if not isinstance(rec, dict) or not is_safe_public_url(url := str(rec.get("url") or "").strip()):
            continue
        rlat, rlon = _extract_coords(rec) or (lat, lon)
        dist = distance_m(lat, lon, rlat, rlon)
        if dist > radius_m * 1.25:
            continue
        uid, desc, addr = str(rec.get("uid") or ""), str(rec.get("description") or ""), str(rec.get("address") or "")
        hits = len(_APP_BOOST_RE.findall(f"{desc} {addr}"))
        is_idox = int("online-applications" in url)
        is_full = int(any(tag in uid.upper() for tag in ("/FULL", "/LBC", "/HOU")))
        ranked.append(((-is_idox, -is_full, -hits, dist), {
            "uid": uid, "area_name": str(rec.get("area_name") or ""), "address": addr,
            "description": desc[:260], "url": url, "lat": round(rlat, 6), "lon": round(rlon, 6),
            "distance_m": round(dist, 2), "photo_score": hits + (2 if is_idox else 0) + is_full,
        }))
    ranked.sort(key=lambda pair: pair[0])
    return [entry for _, entry in ranked[:max_apps]]


def _idox_docs_url(app_url: str) -> str:
    parts = urlsplit(app_url)
    query = parts.query
    if "activeTab=" in query:
        query = re.sub(r"activeTab=[A-Za-z]+", "activeTab=documents", query)
    else:
        query = f"{query}&activeTab=documents" if query else "activeTab=documents"
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


def _score_doc(title: str, href: str) -> int:
    combined = f"{title} {href}"
    low = combined.lower()
    if _DOC_SKIP_RE.search(combined) and "photo" not in low:
        return -10
    score = len(_DOC_BOOST_RE.findall(combined))
    if "photo" in low:
        score += 10
    if "existing" in low:
        score += 5
    if "design" in low and "access" in low:
        score += 6
    if "heritage" in low:
        score += 4
    if any(ext in href.lower() for ext in (".jpg", ".jpeg", ".png")):
        score += 8
    return score


def discover_document_links(app_url: str, *, session: Any = None) -> list[dict[str, Any]]:
    """Fetch a council planning application page and extract ranked photo/PDF doc links."""
    if not is_safe_public_url(app_url):
        raise ValueError(f"unsafe planning application URL: {app_url!r}")
    http = session or _default_session()
    if "online-applications" in app_url:
        try:
            http.get(app_url, headers=HTTP_HEADERS, timeout=TIMEOUT)
        except (requests.RequestException, RuntimeError, OSError) as exc:
            logger.debug("Idox summary pre-warm failed for %s: %s", app_url, exc)
        target_url = _idox_docs_url(app_url)
    else:
        target_url = app_url
    reply = http.get(target_url, headers=HTTP_HEADERS, timeout=TIMEOUT)
    reply.raise_for_status()
    docs: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for row_html in _ROW_RE.findall(reply.text):
        hrefs = _HREF_RE.findall(row_html)
        text = " ".join(_TAG_RE.sub(" ", html.unescape(row_html)).split())
        for raw_href in hrefs:
            clean_href = html.unescape(raw_href).strip()
            low_href = clean_href.lower()
            if not any(ext in low_href for ext in (".pdf", ".jpg", ".jpeg", ".png")):
                continue
            full_url = urljoin(target_url, clean_href)
            if not is_safe_public_url(full_url) or full_url in seen_urls:
                continue
            score = _score_doc(text, clean_href)
            if score < 0:
                continue
            seen_urls.add(full_url)
            title = re.sub(r"\b(View|Select this document)\b", "", text, flags=re.IGNORECASE)
            title = " ".join(title.split())[:120] or Path(urlparse(full_url).path).name
            docs.append({"url": full_url, "title": title, "score": score})
    docs.sort(key=lambda d: (-int(d["score"]), d["title"]))
    return docs


def _load_rgb_candidate(path: Path, min_dim: int) -> Image.Image | None:
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
    except (OSError, Image.DecompressionBombError, ValueError):
        return None
    return rgb if is_real_photograph(rgb, min_dim=min_dim) else None


def extract_pdf_photos(
    pdf_path: str | Path, out_dir: str | Path, *,
    max_images: int = 6, min_dim: int = 240, prefix: str = "plan",
) -> list[Path]:
    """Extract embedded real photographs from a planning PDF via poppler pdfimages."""
    pdf, pdfimages = Path(pdf_path), shutil.which("pdfimages")
    if max_images <= 0 or not pdfimages or not pdf.is_file():
        return []
    size = pdf.stat().st_size
    if size == 0 or size > MAX_PDF_BYTES:
        return []
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    safe_pre = safe_stem(prefix, 24, "plan")
    saved, seen_hashes = [], set()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run(
                [pdfimages, "-png", str(pdf), str(Path(tmp) / "img")],
                capture_output=True, timeout=20, check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return []
        if proc.returncode != 0:
            return []
        for idx, candidate in enumerate(sorted(Path(tmp).glob("img-*.png"))):
            if len(saved) >= max_images:
                break
            rgb = _load_rgb_candidate(candidate, min_dim)
            if rgb is None or (dh := _dhash(rgb)) in seen_hashes:
                continue
            seen_hashes.add(dh)
            target = safe_output_path(root, f"{safe_pre}_{idx:02d}.jpg")
            if _save_ok(target, rgb):
                saved.append(target)
    return saved


def _looks_like_image(url: str, headers: Any, raw: bytes) -> bool:
    ctype = str((headers or {}).get("Content-Type") or "").lower() if isinstance(headers, dict) else ""
    if ctype.startswith("image/"):
        return True
    if raw[:4] in (b"\x89PNG", b"RIFF") or raw[:2] == b"\xff\xd8":
        return True
    parsed = urlparse(url)
    return any(ext in f"{parsed.path} {parsed.query}".lower() for ext in (".jpg", ".jpeg", ".png"))


def _harvest_doc(
    http: Any, doc: dict[str, Any], out_dir: Path, prefix: str, limit: int
) -> list[Path]:
    url = str(doc.get("url") or "")
    if not is_safe_public_url(url):
        return []
    reply = http.get(url, headers=HTTP_HEADERS, timeout=TIMEOUT)
    reply.raise_for_status()
    headers = getattr(reply, "headers", None)
    if isinstance(headers, dict):
        clen = safe_float(headers.get("Content-Length"))
        if clen is not None and clen > MAX_PDF_BYTES:
            return []
    raw = reply.content
    if not raw or len(raw) > MAX_PDF_BYTES:
        return []
    safe_pre = safe_stem(prefix, 24, "plan")
    if _looks_like_image(url, headers, raw):
        try:
            img = decode_image_bytes(raw)
        except StreetApiError:
            return []
        target = safe_output_path(out_dir, f"{safe_pre}_00.jpg")
        return [target] if is_real_photograph(img) and _save_ok(target, img) else []
    with tempfile.TemporaryDirectory() as tmp:
        pdf_file = Path(tmp) / "doc.pdf"
        pdf_file.write_bytes(raw)
        return extract_pdf_photos(pdf_file, out_dir, max_images=limit, prefix=safe_pre)


def fetch_planning_photos(
    lat: float, lon: float, out_dir: str | Path, *,
    radius_m: float = 300.0, max_apps: int = 8, max_photos: int = 10,
    max_docs_per_app: int = 2, keywords: Sequence[str] = (), session: Any = None,
) -> dict[str, Any]:
    """Harvest geotagged rear/courtyard photographs from UK council planning PDFs."""
    validate_geo(lat, lon, radius_m)
    if max_apps <= 0 or max_photos <= 0:
        return {"views": [], "count": 0, "applications_checked": 0, "errors": {}}
    http = session or _default_session()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    apps = search_planit_applications(lat, lon, radius_m=radius_m, keywords=keywords, max_apps=max_apps, session=http)
    views: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for a_idx, app in enumerate(apps):
        if len(views) >= max_photos:
            break
        try:
            docs = discover_document_links(app["url"], session=http)
        except (requests.RequestException, RuntimeError, OSError, ValueError) as exc:
            errors[app["uid"] or f"app_{a_idx}"] = f"{type(exc).__name__}: {exc}"
            continue
        for d_idx, doc in enumerate(docs[:max_docs_per_app]):
            if len(views) >= max_photos:
                break
            prefix = f"plan_{a_idx:02d}_{d_idx:02d}"
            try:
                paths = _harvest_doc(http, doc, root, prefix, max_photos - len(views))
            except (requests.RequestException, RuntimeError, OSError, ValueError) as exc:
                errors[prefix] = f"{type(exc).__name__}: {exc}"
                continue
            for p in paths:
                views.append({
                    "source": "planning", "path": str(p), "lat": app["lat"], "lon": app["lon"],
                    "heading": 0.0, "panoid": app["uid"] or prefix, "date": None,
                    "distance_m": app["distance_m"], "address": app["address"],
                    "area_name": app["area_name"], "app_uid": app["uid"],
                    "doc_title": doc["title"], "app_url": app["url"], "status": "ok",
                })
    return {"views": views, "count": len(views), "applications_checked": len(apps), "errors": errors}
